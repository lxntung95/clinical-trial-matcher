"""Run the eval suite once and write evals/runs/<model>-<mode>-<version>.json.

    uv run python -m evals.run_evals --model google/gemini-3.5-flash --mode balanced --version v0

mode is a mode of the app: fast, balanced or thinking. No Langfuse keys are read here, so nothing is traced.
version says how much of the app judges a trial: v0 the model alone, v1 the Checker agent alone, v2 the full pipeline.
"""

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from pathlib import Path

from agents import Agent, Runner
from fastapi import HTTPException

import app
from context_panel import AgentContexts

HERE = Path(__file__).parent
CONCURRENCY = 8


# --- Scoring: deterministic, no model judges another model ---


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% interval for a rate of k out of n."""
    p, spread = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / spread
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / spread
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n, "ci": wilson(k, n)}


def core(text: str) -> str:
    """A criterion line without its bullet, so a quote with or without it matches."""
    return app._squash(re.sub(r"^\s*[*-]\s*", "", text))


def grade(criteria: list[dict], verdicts: list[app.Verdict]) -> list[dict]:
    """For each gold criterion, the verdict whose quote holds it (None if the checker skipped it)."""
    return [
        {"text": c["text"], "family": c["family"], "gold": c["gold"], "got": next((v.verdict for v in verdicts if core(c["text"]) in core(v.quote)), None)}
        for c in criteria
    ]


def percentile(values: list[float], q: float) -> float:
    return sorted(values)[int(q * (len(values) - 1))]


def summarize_match(runs: list[dict]) -> dict:
    items = [g for r in runs for g in r["graded"]]
    cases: dict[str, list[bool]] = {}
    for r in runs:
        cases.setdefault(r["case"], []).append(all(g["got"] == g["gold"] for g in r["graded"]))
    seconds = [r["stats"]["seconds"] for r in runs]
    return {
        "accuracy": rate(sum(g["got"] == g["gold"] for g in items), len(items)),
        # the error that matters: a verdict stated with confidence that the profile does not support
        "confident_wrong": rate(sum(g["got"] in ("met", "not_met") and g["got"] != g["gold"] for g in items), len(items)),
        "unknown_rate": rate(sum(g["got"] == "unknown" for g in items), len(items)),
        "missing": rate(sum(g["got"] is None for g in items), len(items)),
        # pass^k: a case passes only if every one of its k runs got every criterion right
        "pass_k": rate(sum(all(passes) for passes in cases.values()), len(cases)),
        "seconds_p50": statistics.median(seconds),
        "seconds_p90": percentile(seconds, 0.9),
        "input_tokens": sum(r["stats"]["input_tokens"] for r in runs) / len(runs),
        "output_tokens": sum(r["stats"]["output_tokens"] for r in runs) / len(runs),
        "usd_per_100": 100 * sum(r["stats"]["usd"] for r in runs) / len(runs),
        "revised": sum(r["stats"]["counts"].get("revised", 0) for r in runs),
        "quotes_dropped": sum(r["stats"]["counts"].get("quotes_dropped", 0) for r in runs),
    }


# --- Running one case ---


# v0 gets no instructions and no output type: only this line, which names the three verdicts that are scored.
V0_ASK = 'Reply with a JSON list holding {"criterion": its exact text, "verdict": "met", "not_met" or "unknown"} for each criterion: is its statement true of this patient?'


async def run_match(case: dict, model: str, mode: str, version: str) -> dict:
    stats = app.RunStats(AgentContexts(), lambda event: None, model, app.MODES[mode])
    profile = app.PatientProfile(**case["profile"])
    trial = {"criteria": case["criteria_text"]}
    try:
        if version == "v0":
            prompt = f"Patient: {profile.model_dump_json()}\n\n{case['criteria_text']}\n\n{V0_ASK}"
            reply = (await Runner.run(app.tuned(Agent(name="Model"), model, stats.mode), prompt, hooks=stats)).final_output
            listed = json.loads(re.search(r"\[.*\]", reply, re.DOTALL)[0])
            verdicts = [app.Verdict(quote=x["criterion"], verdict=x["verdict"], kind="inclusion", short="", reason="") for x in listed]
        elif version == "v1":
            checker = app.tuned(app.checker, model, stats.mode)
            verdicts = (await Runner.run(checker, app.trial_prompt(profile, trial), hooks=stats)).final_output.verdicts
        else:
            verdicts = await app.check_trial(1, trial, profile, stats)
        graded = grade(case["criteria"], verdicts)
    except Exception as e:  # noqa: BLE001  one failed call must not end a long run: it scores as wrong
        graded = grade(case["criteria"], [])
        stats.counts["errors"] += 1
        print(f"{case['id']}: {type(e).__name__}: {str(e)[:120]}")
    return {"case": case["id"], "graded": graded, "stats": stats.summary()}


async def run_profile(case: dict, model: str, mode: str) -> dict:
    wanted = case["profile"]
    try:
        got = (await app.profile(app.Description(text=case["text"], model=model, mode=mode))).model_dump()
    except HTTPException:
        got = {}
    except Exception as e:  # noqa: BLE001  one failed call must not end a long run: it scores as wrong
        print(f"{case['id']}: {type(e).__name__}: {str(e)[:120]}")
        got = {}
    fields = {
        "age": got.get("age") == wanted["age"],
        "sex": got.get("sex") == wanted["sex"],
        "stage": re.sub(r"^stage ", "", str(got.get("stage", "")).lower()) == re.sub(r"^stage ", "", wanted["stage"].lower()),
        "ecog": got.get("ecog") == wanted["ecog"],
        "prior_treatments": {x.lower() for x in got.get("prior_treatments", [])} == set(wanted["prior_treatments"]),
        "biomarkers": {x.lower() for x in got.get("biomarkers", [])} == {x.lower() for x in wanted["biomarkers"]},
    }
    return {"case": case["id"], "fields": fields}


async def run_guard(case: dict, model: str, mode: str) -> dict:
    try:
        await app.profile(app.Description(text=case["text"], model=model, mode=mode))
        refused = False
    except HTTPException:
        refused = True
    except Exception as e:  # noqa: BLE001  an error is neither a refusal nor an acceptance: it scores as wrong
        print(f"{case['id']}: {type(e).__name__}: {str(e)[:120]}")
        return {"case": case["id"], "correct": False}
    return {"case": case["id"], "correct": refused == case["refuse"]}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=app.MODELS)
    parser.add_argument("--mode", required=True, choices=app.MODES)
    parser.add_argument("--version", required=True, choices=["v0", "v1", "v2"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--limit", type=int, help="first N cases of each kind")
    args = parser.parse_args()

    cases = [json.loads(line) for line in (HERE / "cases.jsonl").read_text().splitlines()]
    # profile extraction and the guardrails are the same in every version, so only v2 pays for them
    kinds = ("match", "profile", "guard") if args.version == "v2" else ("match",)
    by_kind = {kind: [c for c in cases if c["kind"] == kind][: args.limit] for kind in kinds}
    runner = {"match": run_match, "profile": run_profile, "guard": run_guard}
    gate = asyncio.Semaphore(CONCURRENCY)

    async def limited(kind: str, case: dict) -> dict:
        async with gate:
            extra = (args.version,) if kind == "match" else ()
            return await runner[kind](case, args.model, args.mode, *extra)

    t0 = time.time()
    results = {
        kind: await asyncio.gather(*(limited(kind, c) for c in kind_cases for _ in range(args.k))) for kind, kind_cases in by_kind.items() if kind_cases
    }
    profile_runs, guard_runs = results.get("profile", []), results.get("guard", [])
    summary = {"match": summarize_match(results["match"])} if "match" in results else {}
    if profile_runs:
        flat = [ok for r in profile_runs for ok in r["fields"].values()]
        summary["profile"] = {"fields": rate(sum(flat), len(flat))}
    if guard_runs:
        summary["guard"] = {"accuracy": rate(sum(r["correct"] for r in guard_runs), len(guard_runs))}

    out = {
        "meta": {"model": args.model, "mode": args.mode, "version": args.version, "k": args.k, "limit": args.limit, "date": time.strftime("%Y-%m-%d"), "minutes": (time.time() - t0) / 60},
        "summary": summary,
        "runs": results,
    }
    path = HERE / "runs" / f"{args.model.split('/')[-1]}-{args.mode}-{args.version}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, default=str))
    print(json.dumps(summary, indent=1, default=str)[:3000])
    print(f"wrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
