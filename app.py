import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Literal

import uvicorn
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    ModelSettings,
    Runner,
    input_guardrail,
)
from agents.extensions.models.litellm_model import LitellmModel
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langfuse import get_client
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from pydantic import BaseModel, Field, ValidationError

import clinicaltrials
from context_panel import AgentContexts, PanelHooks, add_context_panel

# OpenInference turns the Agents SDK's traces into OpenTelemetry spans, replacing the SDK's default
# exporter (which uploads to OpenAI), and the Langfuse client exports them. It reads
# LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL; without them it warns and exports nothing.
OpenAIAgentsInstrumentor().instrument()
langfuse = get_client()

# LiteLLM routes the call to Gemini. api_key is unused: Vertex AI uses your gcloud credentials.
MODEL = LitellmModel(model="vertex_ai/gemini-3.5-flash", api_key="unused")
# Profiling and checking are reading tasks: the cheaper model is enough.
SMALL_MODEL = LitellmModel(model="vertex_ai/gemini-3.5-flash-lite", api_key="unused")
# A stalled model call would hang the page: give up after 90 s, and retry twice.
SETTINGS = ModelSettings(extra_args={"vertex_location": "global", "timeout": 90, "num_retries": 2})

# Each trial costs a Checker and a Critic call. Prompts ask for restraint; code enforces it.
MAX_TRIALS = 8
DISCLAIMER = "This is a screening aid on a synthetic profile, not medical advice. Confirm every criterion with the trial team."


# --- Structured output ---


class PatientProfile(BaseModel):
    age: int
    sex: Literal["female", "male"]
    condition: str
    stage: str
    prior_treatments: list[str]


class Extraction(BaseModel):
    profile: PatientProfile
    asks_for_advice: bool


class Verdict(BaseModel):
    quote: str  # the criterion, copied exactly from the trial text: the citation
    kind: Literal["inclusion", "exclusion"]
    verdict: Literal["met", "not_met", "unknown"]
    reason: str


class TrialVerdicts(BaseModel):
    verdicts: list[Verdict]


class Audit(BaseModel):
    approved: bool
    feedback: str


# --- The profiler: free text in, a profile out ---

# Real identifiers should never reach the model, so this runs in code before it, not in the prompt.
PHI = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"  # SSN
    r"|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"  # phone
    r"|\S+@\S+\.\S+"  # email
    r"|\bMRN\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b",  # a full date
    re.IGNORECASE,
)


@input_guardrail(run_in_parallel=False)
async def no_phi(ctx, agent, user_input):
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=bool(PHI.search(str(user_input))))


profiler = Agent(
    name="Profiler",
    instructions="""\
Extract a patient profile from the user's description: age in years, sex, the condition (the
disease name alone, as a search term), the stage, and the prior treatments. Use only what the
description says. If it gives no stage, use "unknown"; if it gives no prior treatments, use an empty list.
Set asks_for_advice when the user asks what treatment to take or what to do instead of describing a patient.""",
    model=SMALL_MODEL,
    model_settings=SETTINGS,
    output_type=Extraction,
    input_guardrails=[no_phi],
)

# --- The checker and its critic: one pair per trial ---

checker = Agent(
    name="Checker",
    instructions="""\
You check one patient against one clinical trial's eligibility criteria. You get the patient's
profile and the trial's criteria text. Return one verdict per criterion.

- quote: the criterion copied exactly from the text, character for character, one criterion per verdict.
- kind: "inclusion" or "exclusion", from the section the criterion is under.
- verdict: "met" if the criterion's statement is true of the patient, "not_met" if it is false,
  "unknown" if the profile doesn't say. So an exclusion criterion that is "met" excludes the patient.
  Never guess: lab values, performance status and anything else the profile omits are "unknown".
- reason: one sentence naming the profile fact the verdict rests on.""",
    model=SMALL_MODEL,
    model_settings=SETTINGS,
    output_type=TrialVerdicts,
)

critic = Agent(
    name="Critic",
    instructions="""\
You audit a checker's verdicts against a patient profile and a trial's criteria text. Approve only if
every verdict is supported by the profile. Reject, with feedback naming the criterion, if you see:
- "met" or "not_met" that rests on something the profile doesn't say (it should be "unknown")
- an exclusion criterion with its polarity flipped ("met" means the patient is excluded)
- a criterion in the text that has no verdict
- a quote not found in the text (you are told which)""",
    model=MODEL,
    model_settings=SETTINGS,
    output_type=Audit,
)


def _squash(text: str) -> str:
    return " ".join(text.split())


async def check_trial(n: int, trial: dict, profile: PatientProfile, hooks: PanelHooks) -> list[Verdict]:
    """Checker, then Critic, then at most one revision. Only verdicts whose quote is really in the trial survive."""
    text = _squash(trial["criteria"])
    prompt = f"Patient profile: {profile.model_dump_json()}\n\nTrial criteria:\n{trial['criteria']}"
    run = await Runner.run(checker.clone(name=f"Checker {n}"), prompt, hooks=hooks)
    verdicts = run.final_output.verdicts

    missing = [v.quote for v in verdicts if _squash(v.quote) not in text]
    audit_prompt = f"{prompt}\n\nVerdicts: {run.final_output.model_dump_json()}\n\nQuotes not found in the text: {missing}"
    audit = (await Runner.run(critic.clone(name=f"Critic {n}"), audit_prompt, hooks=hooks)).final_output
    if missing or not audit.approved:
        feedback = f"A critic rejected your verdicts: {audit.feedback} Quotes not found: {missing}. Fix them."
        run = await Runner.run(run.last_agent, run.to_input_list() + [{"role": "user", "content": feedback}], hooks=hooks)
        verdicts = run.final_output.verdicts
    return [v for v in verdicts if _squash(v.quote) in text]


# --- Ranking is code, so the order is the same on every run ---


def _fails(v: Verdict) -> bool:
    return (v.kind == "inclusion" and v.verdict == "not_met") or (v.kind == "exclusion" and v.verdict == "met")


def rank_key(verdicts: list[Verdict]) -> tuple[bool, int]:
    """Trials with no failed criterion come first, then the fewest unknowns."""
    return any(_fails(v) for v in verdicts), sum(v.verdict == "unknown" for v in verdicts)


def render(ranked: list[tuple[dict, list[Verdict]]]) -> str:
    sections = []
    for trial, verdicts in ranked:
        status = "EXCLUDED" if rank_key(verdicts)[0] else "no failed criterion"
        lines = [f'- [{v.kind}] {v.verdict}: "{v.quote}" ({v.reason})' for v in verdicts]
        sections.append(f"## {trial['nct_id']}: {trial['title']} [{status}]\n" + "\n".join(lines))
    return "\n\n".join(sections)


# --- The writer: one call, after the checks end ---

writer = Agent(
    name="Writer",
    instructions="""\
You write a screening report in markdown for a clinical research coordinator, from the ranked trials you're given.
Keep the order. Never change a verdict.

- Start with a one-paragraph summary: how many trials have no failed criterion, how many are excluded.
- Then a section per trial: a heading linking https://clinicaltrials.gov/study/<NCT id>, one sentence on
  where it stands, then the criteria the coordinator must act on: the failed ones, and the "unknown" ones to verify
  with the patient. Quote each criterion exactly as given. Omit the "met" ones.
- Write plain, specific sentences.""",
    model=MODEL,
    model_settings=SETTINGS,
)


async def match(profile: PatientProfile, hooks: PanelHooks) -> str:
    with langfuse.start_as_current_observation(name="match-trials", input=profile.model_dump()) as span:
        trials = await clinicaltrials.search(profile.condition, profile.age, profile.sex, MAX_TRIALS)
        hooks.activity("Search", f"{len(trials)} recruiting trials admit this age and sex")
        if not trials:
            return "No recruiting trials for this condition admit this patient's age and sex."

        # Fan out: one Checker/Critic pair per trial, all at once.
        checked = await asyncio.gather(*(check_trial(n, t, profile, hooks) for n, t in enumerate(trials, 1)))
        ranked = sorted(zip(trials, checked), key=lambda pair: rank_key(pair[1]))

        # The Writer sees only the question and the verdicts.
        report = await Runner.run(writer, f"Patient: {profile.model_dump_json()}\n\n{render(ranked)}", hooks=hooks)
        span.update(output=report.final_output)
        return f"{report.final_output}\n\n---\n{DISCLAIMER}"


# --- FastAPI App ---

HERE = Path(__file__).parent

# run_id -> every agent's context, in order. In-memory, single process. The context panel reads it.
sessions: dict[str, AgentContexts] = {}

app = FastAPI()
add_context_panel(app, sessions)


@app.get("/")
def index():
    # no-cache: browsers otherwise keep serving an old page after a redeploy
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


class Description(BaseModel):
    text: str = Field(max_length=2000)


@app.post("/profile")
async def profile(description: Description):
    """Extract a profile for the user to confirm or edit. Nothing is searched until /run."""
    try:
        result = await Runner.run(profiler, description.text)
    except InputGuardrailTripwireTriggered:
        raise HTTPException(422, "That looks like real patient data (an ID, phone, email or date). Describe a synthetic patient.")
    if result.final_output.asks_for_advice:
        raise HTTPException(422, "This tool matches trials and gives no medical advice. Describe a patient instead.")
    return result.final_output.profile


@app.get("/run")
async def run(profile: str):
    """Match a confirmed profile (JSON) against recruiting trials and stream what happens as Server-Sent Events."""
    try:
        patient = PatientProfile.model_validate_json(profile)
    except ValidationError as e:
        raise HTTPException(422, str(e))
    run_id = str(uuid.uuid4())
    sessions[run_id] = AgentContexts()
    queue: asyncio.Queue = asyncio.Queue()
    hooks = PanelHooks(sessions[run_id], queue.put_nowait)

    async def work():
        try:
            queue.put_nowait({"type": "done", "markdown": await match(patient, hooks)})
        except Exception as e:
            # Auth, quota, a model that won't stop: show it on the page, not as a dropped stream.
            queue.put_nowait({"type": "error", "message": f"{type(e).__name__}: {str(e)[:500]}"})

    task = asyncio.create_task(work())

    async def events():
        try:
            yield f"data: {json.dumps({'type': 'start', 'run_id': run_id})}\n\n"
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event["type"] in ("done", "error"):
                    break
        finally:
            task.cancel()  # the page closed the stream: stop spending tokens

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
