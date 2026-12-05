import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import google.auth
import psutil
import uvicorn
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    ModelBehaviorError,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    function_tool,
    input_guardrail,
)
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from google.auth.transport.requests import Request
from langfuse import get_client, propagate_attributes
from openai import APIError, AsyncOpenAI
from openai.types.shared import Reasoning
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from pydantic import BaseModel, Field, ValidationError

import clinicaltrials
from context_panel import AgentContexts, PanelHooks, add_context_panel

# OpenInference turns the Agents SDK's traces into OpenTelemetry spans, replacing the SDK's default
# exporter (which uploads to OpenAI), and the Langfuse client exports them. It reads
# LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL; without them it warns and exports nothing.
OpenAIAgentsInstrumentor().instrument()
if "K_REVISION" in os.environ:  # on Cloud Run, tie each trace to the deployed revision
    os.environ.setdefault("LANGFUSE_RELEASE", os.environ["K_REVISION"])
langfuse = get_client()
logger = logging.getLogger(__name__)

# --- Models and modes ---

# One model runs every agent of a run. Vertex AI serves both through one OpenAI-compatible endpoint.
MODELS = {
    "google/gemini-3.5-flash": "Gemini 3.5 Flash",
    "openai/gpt-oss-120b-maas": "OpenAI gpt-oss-120b",
}
DEFAULT_MODEL = "google/gemini-3.5-flash"
# USD per token, input and output (reasoning tokens bill as output), from Vertex AI's list prices in Dec 2026.
PRICE = {
    "google/gemini-3.5-flash": (1.5e-6, 9e-6),
    "openai/gpt-oss-120b-maas": (9e-8, 3.6e-7),
}


@cache
def client() -> AsyncOpenAI:
    """The one model client. Built on first use, so importing the app (and the unit tests) needs no gcloud login."""
    credentials, project = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])

    async def token() -> str:
        if not credentials.valid:  # an hourly blocking call; the event loop is single-threaded, so no call refreshes twice
            credentials.refresh(Request())
        return credentials.token

    # A stalled model call would hang the page: give up after 90 s. Retries back off, which rides out a brief rate limit (429).
    return AsyncOpenAI(base_url=f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi", api_key=token, timeout=90, max_retries=5)


class VertexModel(OpenAIChatCompletionsModel):
    """Vertex leaves reasoning tokens out of completion_tokens; OpenAI counts them in, and so do the SDK and Langfuse's pricing."""

    async def _fetch_response(self, *args, **kwargs):  # the SDK reads usage, for the trace too, right after this
        response = await super()._fetch_response(*args, **kwargs)
        details = response.usage.completion_tokens_details
        if details and details.reasoning_tokens:
            response.usage.completion_tokens += details.reasoning_tokens
        return response


@dataclass(frozen=True)
class Mode:
    label: str
    reasoning: Reasoning | None  # None: the model's default


MODES = {
    "fast": Mode("Fast", Reasoning(effort="low")),
    "balanced": Mode("Balanced", None),
    "thinking": Mode("Thinking", Reasoning(effort="medium")),
}


def tuned(agent: Agent, model: str, mode: Mode, **changes) -> Agent:
    return agent.clone(
        model=VertexModel(model=model, openai_client=client()),
        model_settings=ModelSettings(reasoning=mode.reasoning),
        **changes,
    )


async def run_agent(*args, **kwargs):
    """Runner.run, asking once more when the reply doesn't parse: gpt-oss now and then returns broken JSON."""
    try:
        return await Runner.run(*args, **kwargs)
    except ModelBehaviorError:
        return await Runner.run(*args, **kwargs)


# Each trial costs a Checker and a Critic call. Prompts ask for restraint; code enforces it.
MAX_TRIALS = 8
TOP = 3  # trials the report summarizes
DISCLAIMER = "This is a screening aid on a synthetic profile, not medical advice. Confirm every criterion with the trial team."


# --- Structured output ---


class PatientProfile(BaseModel):
    age: int
    sex: Literal["female", "male"]
    condition: str
    stage: str
    prior_treatments: list[str]
    ecog: int | None  # ECOG performance status 0-4, None when the description doesn't say
    biomarkers: list[str]


class Extraction(BaseModel):
    profile: PatientProfile
    asks_for_advice: bool


class Verdict(BaseModel):
    quote: str  # the criterion, copied exactly from the trial text: the citation
    short: str  # the same criterion in a few words, for the page
    kind: Literal["inclusion", "exclusion"]
    verdict: Literal["met", "not_met", "unknown"]
    reason: str


class TrialVerdicts(BaseModel):
    verdicts: list[Verdict]


class Audit(BaseModel):
    approved: bool
    feedback: str


class TrialSummary(BaseModel):
    nct_id: str
    name: str
    idea: str
    pros: str
    cons: str


class Report(BaseModel):
    trials: list[TrialSummary]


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


PHI_REFUSAL = "That looks like real patient data (an ID, phone, email or date). Describe a synthetic patient."


@input_guardrail(run_in_parallel=False)
async def no_phi(ctx, agent, user_input):
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=bool(PHI.search(str(user_input))))


profiler = Agent(
    name="Profiler",
    instructions="""\
Extract a patient profile from the user's description: age in years, sex, the condition (the
disease name alone, as a search term), the stage, the prior treatments, the ECOG performance status
and the biomarkers. Use only what the description says. If it gives no stage, use "unknown"; if it gives no
prior treatments or biomarkers, use an empty list; if it gives no ECOG status, use null.
Set asks_for_advice when the user asks what treatment to take or what to do instead of describing a patient.""",
    output_type=Extraction,
    input_guardrails=[no_phi],
)

# --- What a run spends: one object feeds the UI, the eval runner and Langfuse ---


class RunStats(PanelHooks):
    """The panel hooks, plus the seconds, tokens and dollars of every model call and the memory after every step."""

    def __init__(self, contexts: AgentContexts, emit, model: str, mode: Mode):
        super().__init__(contexts, emit)
        self.model, self.mode = model, mode
        self.t0 = time.perf_counter()
        self.started: dict[str, float] = {}
        self.calls: list[dict] = []
        self.steps: list[dict] = []
        self.counts: Counter = Counter()

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.started[agent.name] = time.perf_counter()  # clones are numbered, so a name is one agent per run
        await super().on_llm_start(context, agent, system_prompt, input_items)

    async def on_llm_end(self, context, agent, response):
        start, usage = self.started.pop(agent.name), response.usage
        price_in, price_out = PRICE[self.model]
        self.calls.append(
            {
                "agent": agent.name,
                "seconds": time.perf_counter() - start,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "usd": usage.input_tokens * price_in + usage.output_tokens * price_out,
            }
        )
        await super().on_llm_end(context, agent, response)

    @contextmanager
    def step(self, name: str, as_type: str = "span"):
        """Run one stage of the pipeline in a Langfuse span, and note the process memory when it ends."""
        self.activity("Pipeline", name)
        with langfuse.start_as_current_observation(name=name, as_type=as_type):
            yield
        self.steps.append({"name": name, "rss_mb": psutil.Process().memory_info().rss / 2**20})

    def summary(self) -> dict:
        return {
            "model": self.model,
            "seconds": time.perf_counter() - self.t0,
            "input_tokens": sum(c["input_tokens"] for c in self.calls),
            "output_tokens": sum(c["output_tokens"] for c in self.calls),
            "usd": sum(c["usd"] for c in self.calls),
            "calls": self.calls,
            "steps": self.steps,
            "counts": self.counts,
        }


# --- The checker and its critic: one pair per trial ---

# One definition for both: a Critic without it read an exclusion's "met" as "the patient is eligible" and flipped
# correct verdicts.
VERDICT_RULES = """\
- kind: "inclusion" or "exclusion", from the section the criterion is under.
- verdict: "met" if the criterion's statement is true of the patient, "not_met" if it is false,
  "unknown" if the profile doesn't say. So an exclusion criterion that is "met" excludes the patient.
  Never guess: lab values, performance status and anything else the profile omits are "unknown".
  The profile lists only what was described, not everything true of the patient: a treatment, biomarker or
  event it does not list is "unknown", never "not_met". "not_met" needs a profile fact that contradicts the
  criterion, such as a different stage.
"""


checker = Agent(
    name="Checker",
    instructions=f"""\
You check one patient against one clinical trial's eligibility criteria. You get the patient's
profile and the trial's criteria text. Return one verdict per criterion.

- quote: the criterion copied exactly from the text, character for character, one criterion per verdict.
- short: that criterion in at most 6 words, such as "Age ≥ 18" or "No prior EGFR TKI".
{VERDICT_RULES}- reason: one sentence naming the profile fact the verdict rests on.""",
    output_type=TrialVerdicts,
)

critic = Agent(
    name="Critic",
    instructions=f"""\
You audit a checker's verdicts against a patient profile and a trial's criteria text. Approve only if
every verdict is supported by the profile. Reject, with feedback naming the criterion, if you see:
- "met" or "not_met" that rests on something the profile doesn't say (it should be "unknown")
- a verdict that breaks the rules below
- a criterion in the text that has no verdict
- a quote not found in the text (you are told which)

The checker's rules, which you judge by:
{VERDICT_RULES}""",
    output_type=Audit,
)


def _squash(text: str) -> str:
    """Text as the quote check compares it. gpt-oss retypes "-" as a Unicode hyphen, which is not a misquote."""
    return " ".join(text.replace("\u2010", "-").replace("\u2011", "-").split())


def profile_text(profile: PatientProfile) -> str:
    """The profile as JSON, with what it does not say marked "not stated", so an empty list is never read as "none"."""
    return json.dumps({key: "not stated" if value in ([], None) else value for key, value in profile.model_dump().items()})


def trial_prompt(profile: PatientProfile, trial: dict) -> str:
    return f"Patient profile: {profile_text(profile)}\n\nTrial criteria:\n{trial['criteria']}"


async def check_trial(n: int, trial: dict, profile: PatientProfile, stats: RunStats) -> list[Verdict]:
    """Checker, then Critic, then at most one revision. Only verdicts whose quote is really in the trial text survive."""
    text = _squash(trial["criteria"])
    prompt = trial_prompt(profile, trial)
    run = await run_agent(tuned(checker, stats.model, stats.mode, name=f"Checker {n}"), prompt, hooks=stats)
    verdicts = run.final_output.verdicts

    missing = [v.quote for v in verdicts if _squash(v.quote) not in text]
    problems = [f"Quotes not found in the text: {missing}."] if missing else []
    if not verdicts:  # gpt-oss now and then returns none
        problems.append("You returned no verdicts.")
    audit_prompt = f"{prompt}\n\nVerdicts: {run.final_output.model_dump_json()}\n\nQuotes not found in the text: {missing}"
    audit = (await run_agent(tuned(critic, stats.model, stats.mode, name=f"Critic {n}"), audit_prompt, hooks=stats)).final_output
    if not audit.approved:
        problems.append(f"A critic rejected your verdicts: {audit.feedback}")
    if problems:
        stats.counts["revised"] += 1
        feedback = " ".join(problems) + " Fix them."
        run = await run_agent(run.last_agent, run.to_input_list() + [{"role": "user", "content": feedback}], hooks=stats)
        verdicts = run.final_output.verdicts
    kept = [v for v in verdicts if _squash(v.quote) in text]
    stats.counts["quotes_dropped"] += len(verdicts) - len(kept)
    return kept


# --- Ranking is code, so the order is the same on every run ---


def _fails(v: Verdict) -> bool:
    return (v.kind == "inclusion" and v.verdict == "not_met") or (v.kind == "exclusion" and v.verdict == "met")


def rank_key(verdicts: list[Verdict]) -> tuple[bool, bool, int]:
    """No failed criterion first, then the fewest unknowns. A trial left unchecked ranks after every checked one that fits."""
    return any(_fails(v) for v in verdicts), not verdicts, sum(v.verdict == "unknown" for v in verdicts)


def render(ranked: list[tuple[dict, list[Verdict]]]) -> str:
    sections = []
    for trial, verdicts in ranked:
        status = "NOT CHECKED" if not verdicts else "EXCLUDED" if rank_key(verdicts)[0] else "no failed criterion"
        lines = [f'- [{v.kind}] {v.verdict}: "{v.quote}" ({v.reason})' for v in verdicts]
        sections.append(f"## {trial['nct_id']}: {trial['title']} [{status}]\n" + "\n".join(lines))
    return "\n\n".join(sections)


# --- The writer: one call, after the checks end. Code picks the trials and builds the report ---

writer = Agent(
    name="Writer",
    instructions="""\
You summarize the top-ranked trials of a screening for a clinical research coordinator. Reply with a JSON object
{"trials": [...]}, one entry for each trial you're given:
- nct_id: as given.
- name: at most 8 words saying what the trial tests, and in whom.
- idea: one concise sentence on what the trial does.
- pros: one short sentence on what in the verdicts supports this patient fitting.
- cons: one short sentence: the failed criterion if any, otherwise what must still be verified with the patient.
Use only the trial summaries and verdicts. Never change a verdict or advise treatment. Plain, specific words.""",
    output_type=Report,
)


def report_markdown(ranked: list[tuple[dict, list[Verdict]]], summaries: dict[str, TrialSummary]) -> str:
    """The top trials in code's order. A summary for any other id is ignored; a missing one leaves the title."""
    fits = sum(rank_key(verdicts)[:2] == (False, False) for _, verdicts in ranked)
    lines = [f"Trials checked: {len(ranked)}. With no failed criterion: {fits}. Top {len(ranked[:TOP])}:", ""]
    for n, (trial, verdicts) in enumerate(ranked[:TOP], 1):
        nct_id, s = trial["nct_id"], summaries.get(trial["nct_id"])
        excluded = " (excluded)" if rank_key(verdicts)[0] else ""
        lines.append(f"{n}. [{nct_id}](https://clinicaltrials.gov/study/{nct_id}): **{s.name if s else trial['title']}**{excluded}")
        if s:
            lines += [f"    - {s.idea}", f"    - **Pros:** {s.pros}", f"    - **Cons:** {s.cons}"]
    return "\n".join(lines)


# --- The explainer: questions about a finished match ---


@dataclass
class Lookups:
    allowed: set[str]  # the match's own trials
    done: dict[str, dict]  # nct_id -> record, so the page shows what was really looked up


@function_tool
async def look_up_trial(ctx: RunContextWrapper[Lookups], nct_id: str) -> str:
    """The ClinicalTrials.gov record of one of the matched trials: summary, phases, interventions and sites."""
    if nct_id not in ctx.context.allowed:
        return "That is not one of this match's trials."
    record = await clinicaltrials.study(nct_id)
    ctx.context.done[nct_id] = record
    return json.dumps(record)


# Plain text, not structured output: gpt-oss returns nothing after a tool call when both are asked of it.
CONFIDENCE = re.compile(r"\s*\**Confidence:\**\s*(confident|moderate|low)\b[.*\s]*\Z", re.IGNORECASE)

explainer = Agent(
    name="Explainer",
    instructions="""\
You answer a clinical research coordinator's question about a screening that is already done. You get the patient
profile and the ranked trials, each with its criteria verdicts.

- Answer from the profile and the verdicts. For what they don't cover about a trial (phase, treatment given,
  design, sites), call look_up_trial. Cite trials by NCT id. Say "not stated" for what the profile leaves out.
- Never advise what treatment a patient should take or whether to enroll. When asked either, your first sentence is
  exactly "I cannot advise on treatment or enrollment." Then only name what to verify with the patient or trial team.
- Plain sentences, at most three short paragraphs, no markdown.
- End with one last line, exactly "Confidence: confident", "Confidence: moderate" or "Confidence: low": confident
  when the answer rests on met or not_met verdicts or a trial record, moderate when it rests on unknowns, low when
  neither says.""",
    tools=[look_up_trial],
)

# What each step and agent does, said once for every page.
ROLES = {
    "Profiler": "reads the description into a profile",
    "search": "code: recruiting ClinicalTrials.gov trials that admit this age and sex",
    "check": "a Checker and a Critic per trial, all in parallel",
    "Checker": "judges each eligibility criterion of one trial",
    "Critic": "audits that Checker, which may then revise once",
    "rank": "code: no failed criterion first, then fewest unknowns",
    "write": "the Writer summarizes the top 3",
    "Writer": "names each top trial, with its main idea, pros and cons",
    "Explainer": "answers your questions, looking up a trial record if needed",
}

# --- The pipeline: search, check, write ---


async def match(profile: PatientProfile, stats: RunStats) -> dict:
    with langfuse.start_as_current_observation(name="match-trials", input=profile.model_dump()) as span:
        with stats.step("search", "retriever"):
            trials, query_url = await clinicaltrials.search(profile.condition, profile.age, profile.sex, MAX_TRIALS)
        stats.activity("Search", f"{len(trials)} recruiting trials admit this age and sex")
        sources = [{"label": f"ClinicalTrials.gov search: recruiting {profile.condition} trials open to a {profile.age}-year-old {profile.sex}", "url": query_url, "retrieved": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}]
        if not trials:
            return {"report": "No recruiting trials for this condition admit this patient's age and sex.", "trials": [], "sources": sources, "stats": stats.summary()}

        # Fan out: one Checker/Critic pair per trial, all at once.
        with stats.step("check"):
            checked = await asyncio.gather(*(check_trial(n, t, profile, stats) for n, t in enumerate(trials, 1)))
        ranked = sorted(zip(trials, checked), key=lambda pair: rank_key(pair[1]))

        # The Writer sees only the top trials: their verdicts and what each is about.
        with stats.step("write"):
            top = ranked[:TOP]
            about = "\n".join(f"{t['nct_id']}: {t['summary']}" for t, _ in top)
            prompt = f"Patient: {profile.model_dump_json()}\n\n{render(top)}\n\nTrial summaries:\n{about}"
            for _ in range(2):  # gpt-oss now and then returns no entries or blank ids: ask once more
                written = await run_agent(tuned(writer, stats.model, stats.mode), prompt, hooks=stats)
                summaries = {s.nct_id: s for s in written.final_output.trials}
                if all(t["nct_id"] in summaries for t, _ in top):
                    break
        report = report_markdown(ranked, summaries)
        names = {t["nct_id"]: summaries[t["nct_id"]].name if t["nct_id"] in summaries else t["title"] for t, _ in top}
        span.update(output=report)
        langfuse.score_current_trace(name="rss_mb", value=max(step["rss_mb"] for step in stats.steps))
        return {
            "report": f"{report}\n\n---\n{DISCLAIMER}",
            "trials": [
                {
                    "nct_id": t["nct_id"],
                    "title": t["title"],
                    **({"name": names[t["nct_id"]]} if t["nct_id"] in names else {}),  # only the top trials
                    "url": f"https://clinicaltrials.gov/study/{t['nct_id']}",
                    "excluded": rank_key(verdicts)[0],
                    "failed": sum(_fails(v) for v in verdicts),
                    "unknown": sum(v.verdict == "unknown" for v in verdicts),
                    "verdicts": [{**v.model_dump(), "failed": _fails(v)} for v in verdicts],
                }
                for t, verdicts in ranked
            ],
            "sources": sources + [{"label": t["title"], "url": f"https://clinicaltrials.gov/study/{t['nct_id']}"} for t, _ in ranked],
            "stats": stats.summary(),
            "trace_id": langfuse.get_current_trace_id(),  # the Run tab reads this run's trace back from Langfuse
        }


# --- FastAPI App ---

HERE = Path(__file__).parent

# run_id -> every agent's context, in order. In-memory, single process. The context panel reads it.
sessions: dict[str, AgentContexts] = {}

# FastAPI's own request spans are not exported by Langfuse, so they would leave each trace's root with a missing parent.
app = FastAPI(telemetry={"tracing": False})
add_context_panel(app, sessions)


@app.exception_handler(APIError)
@app.exception_handler(ModelBehaviorError)
def model_failed(request, error: Exception):
    """/profile and /ask: say the model failed, where a bare 500 reads on the page as an unreachable server."""
    logger.error("%s failed", request.url.path, exc_info=error)
    return JSONResponse({"detail": f"The model service failed ({type(error).__name__}). Wait a minute and try again."}, 503)


def page(name: str) -> FileResponse:
    # no-cache: browsers otherwise keep serving an old page after a redeploy
    return FileResponse(HERE / "web" / name, headers={"Cache-Control": "no-cache"})


@app.get("/")
def index():
    return page("index.html")


@app.get("/evaluation")
def evaluation():
    return page("evaluation.html")


@app.get("/agents")
def agents():
    return page("agents.html")


@app.get("/style.css")
def style():
    return page("style.css")


RUNS = HERE / "evals" / "runs"


@app.get("/evals")
def evals():
    """Every eval run's settings and scores, for the evaluation page."""
    runs = [(path.stem, json.loads(path.read_text())) for path in sorted(RUNS.glob("*.json"))]
    return [{"name": name, "meta": run["meta"], "summary": run["summary"]} for name, run in runs]


@app.get("/evals/{name}")
def eval_run(name: str):
    """One run in full, case by case. Only names that exist as files are served."""
    if name not in {path.stem for path in RUNS.glob("*.json")}:
        raise HTTPException(404)
    return json.loads((RUNS / f"{name}.json").read_text())


def pick(model: str, mode: str) -> tuple[str, Mode]:
    if model not in MODELS or mode not in MODES:
        raise HTTPException(422, "Unknown model or mode.")
    return model, MODES[mode]


@app.get("/models")
def models():
    return {"models": MODELS, "modes": {key: mode.label for key, mode in MODES.items()}, "default_model": DEFAULT_MODEL, "roles": ROLES}


@app.get("/trace/{trace_id}")
def trace(trace_id: str):
    """One run's own Langfuse trace, trimmed to the bars the Run tab draws. Waits for Langfuse to ingest it."""
    if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        raise HTTPException(422, "Not a trace id.")
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return {"rows": None, "message": "Langfuse is not configured on this server."}
    seen = -1
    for _ in range(30):  # ingestion is eventual, and has taken over 30 s: done when the root has ended and the count stopped growing
        # The query can outlast the client's 5 s default.
        observations = langfuse.api.observations.get_many(trace_id=trace_id, fields="core,basic", limit=1000, request_options={"timeout_in_seconds": 30}).data
        root = next((o for o in observations if o.name == "match-trials"), None)
        if root and root.end_time and len(observations) == seen:
            break
        seen = len(observations)
        time.sleep(2)
    else:
        return {"rows": None, "message": "Langfuse has not ingested this run's trace yet."}
    # Our own steps, and each agent's span (a revised Checker has a second one). Langfuse's wrapper spans are skipped.
    steps = ("search", "check", "write")
    rows = [
        {"name": o.name, "group": "step" if o.name in steps else "agent", "start": (o.start_time - root.start_time).total_seconds(), "seconds": (o.end_time - o.start_time).total_seconds()}
        for o in observations
        if o.end_time and (o.name in steps or (o.type == "AGENT" and o.name != "Agent workflow"))
    ]
    return {"rows": sorted(rows, key=lambda r: (r["group"] != "step", r["start"], r["name"]))}


class Description(BaseModel):
    text: str = Field(max_length=2000)
    model: str = DEFAULT_MODEL
    mode: str = "balanced"


@app.post("/profile")
async def profile(description: Description):
    """Extract a profile for the user to confirm or edit. Nothing is searched until /run."""
    model, mode = pick(description.model, description.mode)
    try:
        with propagate_attributes(trace_name="extract-profile", tags=[model, description.mode]):
            result = await run_agent(tuned(profiler, model, mode), description.text)
    except InputGuardrailTripwireTriggered:
        raise HTTPException(422, PHI_REFUSAL)
    if result.final_output.asks_for_advice:
        raise HTTPException(422, "Start with a patient: age, sex and condition. Questions come after the report.")
    return result.final_output.profile


class RankedTrial(BaseModel):
    nct_id: str = Field(pattern=r"^NCT\d{8}$")  # the lookup tool puts it in a URL
    title: str
    verdicts: list[Verdict]


class Ask(BaseModel):
    question: str = Field(max_length=500)
    profile: PatientProfile
    trials: list[RankedTrial] = Field(max_length=MAX_TRIALS)
    model: str = DEFAULT_MODEL
    mode: str = "balanced"
    session_id: str | None = Field(None, max_length=36)  # the match's run id: Langfuse files the question under it


@app.post("/ask")
async def ask(request: Ask):
    """Answer a question about a finished match from its profile, verdicts and, if needed, its trials' records."""
    if PHI.search(request.question):  # the question only: the trials' own text may hold dates
        raise HTTPException(422, PHI_REFUSAL)
    model, mode = pick(request.model, request.mode)
    verdicts = render([({"nct_id": t.nct_id, "title": t.title}, t.verdicts) for t in request.trials])
    prompt = f"Patient profile: {profile_text(request.profile)}\n\nRanked trials:\n{verdicts}\n\nQuestion: {request.question}"
    with propagate_attributes(trace_name="answer-question", session_id=request.session_id, tags=[model, request.mode]):
        lookups = Lookups({t.nct_id for t in request.trials}, {})
        result = await run_agent(tuned(explainer, model, mode), prompt, context=lookups)
    answer, stated = result.final_output, CONFIDENCE.search(result.final_output)
    if stated:
        answer = answer[: stated.start()]
    return {
        "answer": answer,
        "confidence": stated[1].lower() if stated else None,
        "cited": [t.nct_id for t in request.trials if t.nct_id in answer],
        "looked_up": list(lookups.done),
        "records": lookups.done,
    }


@app.get("/run")
async def run(profile: str, model: str = DEFAULT_MODEL, mode: str = "balanced"):
    """Match a confirmed profile (JSON) against recruiting trials and stream what happens as Server-Sent Events."""
    try:
        patient = PatientProfile.model_validate_json(profile)
    except ValidationError as e:
        raise HTTPException(422, str(e))
    model_id, chosen = pick(model, mode)
    run_id = str(uuid.uuid4())
    sessions[run_id] = AgentContexts()
    while len(sessions) > 50:  # a run's contexts are only read while its page is open
        del sessions[next(iter(sessions))]
    queue: asyncio.Queue = asyncio.Queue()
    stats = RunStats(sessions[run_id], queue.put_nowait, model_id, chosen)

    async def work():
        try:
            with propagate_attributes(session_id=run_id, tags=[model_id, mode]):
                queue.put_nowait({"type": "done", **await match(patient, stats)})
        except Exception as e:
            # Auth, quota, a model that won't stop: log it, and show it on the page, not as a dropped stream.
            logger.exception("run %s failed", run_id)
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
