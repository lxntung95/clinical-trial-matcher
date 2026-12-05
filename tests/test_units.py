"""Offline tests for the deterministic parts: no model and no network."""

import asyncio
import json
import random
import re
from pathlib import Path

import httpx
import pytest
from agents import Agent, Runner
from fastapi import HTTPException
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

import app
import clinicaltrials
from evals import make_cases, run_evals

WEB = Path(__file__).parent.parent / "web"


def verdict(kind, result, quote="q"):
    return app.Verdict(quote=quote, short=quote, kind=kind, verdict=result, reason="")


# --- clinicaltrials: the age/sex filter and the unit conversion ---


@pytest.mark.parametrize(
    ("eligibility", "fits"),
    [
        ({"sex": "ALL", "minimumAge": "18 Years", "maximumAge": "65 Years"}, True),
        ({"sex": "FEMALE", "minimumAge": "18 Years"}, True),
        ({"sex": "MALE"}, False),
        ({"minimumAge": "70 Years"}, False),
        ({"maximumAge": "40 Years"}, False),
        ({"minimumAge": "6 Months"}, True),
    ],
)
def test_fits_age_and_sex(eligibility, fits):
    assert clinicaltrials._fits(eligibility, 58, "female") is fits


# --- ranking and the quote check ---


def test_rank_key_failed_first_then_fewest_unknowns():
    clean = [verdict("inclusion", "met")]
    unsure = [verdict("inclusion", "unknown"), verdict("exclusion", "unknown")]
    excluded_by_inclusion = [verdict("inclusion", "not_met")]
    excluded_by_exclusion = [verdict("exclusion", "met")]
    ranked = sorted([excluded_by_exclusion, unsure, excluded_by_inclusion, clean], key=app.rank_key)
    assert ranked[:2] == [clean, unsure]
    assert app._fails(excluded_by_inclusion[0]) and app._fails(excluded_by_exclusion[0])
    assert not app._fails(verdict("exclusion", "not_met"))


def test_an_unchecked_trial_never_outranks_a_checked_one_that_fits():
    unsure, failed = [verdict("inclusion", "unknown")] * 9, [verdict("inclusion", "not_met")]
    assert sorted([failed, [], unsure], key=app.rank_key) == [unsure, [], failed]


def test_profile_text_marks_what_the_profile_does_not_say():
    profile = app.PatientProfile(age=58, sex="female", condition="lung cancer", stage="IV", prior_treatments=[], ecog=None, biomarkers=["EGFR"])
    said = json.loads(app.profile_text(profile))
    assert said["prior_treatments"] == said["ecog"] == "not stated"
    assert said["biomarkers"] == ["EGFR"]
    assert json.loads(app.profile_text(profile.model_copy(update={"ecog": 0})))["ecog"] == 0  # a stated zero is not silence


def test_squash_ignores_whitespace_and_hyphen_glyphs_only():
    assert app._squash("a\n  b\t c") == "a b c"
    assert app._squash("PD\u2011L1 non\u2010small") == "PD-L1 non-small"
    assert app._squash("18\u201365 years") != "18-65 years"  # a dash is punctuation the trial chose


@pytest.mark.parametrize("text", ["SSN 123-45-6789", "call 212-555-0143", "a@b.com", "MRN 123", "born 04/12/1961"])
def test_phi_regex_catches_identifiers(text):
    assert app.PHI.search(text)


@pytest.mark.parametrize("text", ["58 year old woman, stage IV, ECOG 1", "PD-L1 50% or higher", "treated in 2021"])
def test_phi_regex_ignores_clinical_text(text):
    assert not app.PHI.search(text)


def test_pick_validates_model_and_mode():
    assert app.pick(app.DEFAULT_MODEL, "fast")[1] is app.MODES["fast"]
    for model, mode in [("nope", "fast"), (app.DEFAULT_MODEL, "nope")]:
        with pytest.raises(HTTPException):
            app.pick(model, mode)


def test_report_lists_the_top_trials_in_code_order():
    ranked = [({"nct_id": f"NCT0000000{n}", "title": f"title {n}"}, [verdict("inclusion", "met" if n < 4 else "not_met")]) for n in (2, 1, 3, 4)]
    summaries = {i: app.TrialSummary(nct_id=i, name=f"name of {i}", idea="idea", pros="pro", cons="con") for i in ("NCT00000001", "NCT00000004", "NCT00000009")}
    report = app.report_markdown(ranked, summaries)
    assert report.startswith("Trials checked: 4. With no failed criterion: 3. Top 3:")
    assert re.findall(r"^\d\. \[(NCT\d+)\]", report, re.MULTILINE) == ["NCT00000002", "NCT00000001", "NCT00000003"]
    assert "**name of NCT00000001**" in report and "**title 2**" in report  # no summary: the title stands in
    assert "NCT00000004" not in report and "NCT00000009" not in report


# --- the evals: scoring and gold labels ---


def test_reasoning_tokens_count_as_output(model):
    result = asyncio.run(Runner.run(Agent(name="a", model=app.VertexModel(model="m", openai_client=app.client())), "hi"))
    assert result.context_wrapper.usage.output_tokens == 12


# --- the endpoints, with a canned model and a canned search ---

PATIENT = {"age": 58, "sex": "female", "condition": "lung cancer", "stage": "IV", "prior_treatments": [], "ecog": 1, "biomarkers": []}
TRIAL = {"nct_id": "NCT00000001", "title": "A trial", "summary": "Tests a drug.", "criteria": "Inclusion Criteria:\n\n* Age 18 years or older"}
TRIALS = [{**TRIAL, "nct_id": f"NCT0000000{n}"} for n in range(1, 5)]
VERDICT = {"quote": "Age 18 years or older", "short": "Age ≥ 18", "kind": "inclusion", "verdict": "met", "reason": "58"}
web = TestClient(app.app)


@pytest.fixture
def model(monkeypatch):
    """No network: replies depend on which agent asks, and stage "boom" fails. Returns the requests the model got."""
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        asked = str(calls[-1]["messages"][:2][-1]["content"])  # the first user message
        system, user = (str(m["content"]) for m in (calls[-1]["messages"][0], calls[-1]["messages"][-1]))
        if "boom" in user:
            return httpx.Response(400, json={"error": {"message": "forced failure"}})
        if "Extract a patient profile" in system:
            text = json.dumps({"profile": PATIENT, "asks_for_advice": False})
        elif "You check one patient" in system:
            text = json.dumps({"verdicts": [VERDICT]})
        elif "You audit" in system:
            text = json.dumps({"approved": True, "feedback": ""})
        elif "You summarize the top-ranked" in system:
            text = json.dumps({"trials": [{"nct_id": "NCT00000001", "name": "Drug in lung cancer", "idea": "i", "pros": "p", "cons": "c"}]})
        elif "look up" in asked and calls[-1]["messages"][-1]["role"] != "tool":  # the Explainer asks for its tool
            lookups = [{"id": f"c{n}", "type": "function", "function": {"name": "look_up_trial", "arguments": json.dumps({"nct_id": i})}} for n, i in enumerate(re.findall(r"NCT\d+", asked.split("Question:")[1]))]
            text = None
        else:
            text = "NCT00000001 is closest.\n\nConfidence: moderate"
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 22, "completion_tokens_details": {"reasoning_tokens": 7}}  # as Vertex sends it
        message = {"role": "assistant", "content": text} if text else {"role": "assistant", "content": None, "tool_calls": lookups}
        choice = {"index": 0, "finish_reason": "stop" if text else "tool_calls", "message": message}
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice], "usage": usage})

    async def search(condition, age, sex, limit):
        return ([] if condition == "none" else TRIALS), "https://clinicaltrials.gov/search"

    fake = AsyncOpenAI(api_key="x", base_url="http://fake/v1", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    monkeypatch.setattr(app, "client", lambda: fake)
    async def study(nct_id):
        return {"title": nct_id, "phases": ["PHASE2"]}

    monkeypatch.setattr(clinicaltrials, "search", search)
    monkeypatch.setattr(clinicaltrials, "study", study)
    return calls


def run_events(**changes):
    body = web.get("/run", params={"profile": json.dumps({**PATIENT, **changes})}).text
    return [json.loads(line.removeprefix("data: ")) for line in body.splitlines() if line]


def test_profile_returns_a_profile_and_refuses_phi_before_the_model(model):
    assert web.post("/profile", json={"text": "SSN 123-45-6789, lung cancer"}).status_code == 422
    assert model == []
    assert web.post("/profile", json={"text": "A 58 year old woman with lung cancer"}).json() == PATIENT


def test_run_streams_ranked_trials(model):
    events = run_events()
    assert [events[0]["type"], events[1]["type"], events[-1]["type"]] == ["start", "activity", "done"]
    assert sum("You summarize" in c["messages"][0]["content"] for c in model) == 2  # the canned Writer skips two trials: one retry
    trials = events[-1]["trials"]
    assert [(t["nct_id"], t.get("name"), t["verdicts"][0]["short"]) for t in trials] == [
        ("NCT00000001", "Drug in lung cancer", "Age ≥ 18"),
        ("NCT00000002", "A trial", "Age ≥ 18"),
        ("NCT00000003", "A trial", "Age ≥ 18"),
        ("NCT00000004", None, "Age ≥ 18"),
    ]


def test_run_with_no_trials_says_so_without_a_model_call(model):
    assert "No recruiting trials" in run_events(condition="none")[-1]["report"]
    assert model == []


def test_run_failure_reaches_the_page_and_the_log(model, caplog):
    last = run_events(stage="boom")[-1]
    assert last["type"] == "error" and "forced failure" in last["message"]
    assert "failed" in caplog.text and "Traceback" in caplog.text


def test_ask_answers_and_refuses_phi(model):
    request = {"question": "Which is closest?", "profile": PATIENT, "trials": [{**TRIAL, "verdicts": [VERDICT]}], "session_id": "s"}
    assert web.post("/ask", json=request).json() == {"answer": "NCT00000001 is closest.", "confidence": "moderate", "cited": ["NCT00000001"], "looked_up": [], "records": {}}
    assert web.post("/ask", json={**request, "question": "Call 212-555-0143"}).status_code == 422
    assert web.post("/ask", json={**request, "trials": [{**request["trials"][0], "nct_id": "../x"}]}).status_code == 422
    assert len(model) == 1


def test_a_model_failure_on_a_question_says_so(model):
    request = {"question": "boom?", "profile": PATIENT, "trials": [{**TRIAL, "verdicts": [VERDICT]}]}
    response = web.post("/ask", json=request)
    assert response.status_code == 503 and "model service failed" in response.json()["detail"]


@pytest.mark.parametrize("failures, status", [(1, 200), (2, 503)])
def test_a_reply_that_does_not_parse_is_asked_once_more(model, monkeypatch, failures, status):
    run, calls = app.Runner.run, []

    async def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) <= failures:
            raise app.ModelBehaviorError("Invalid JSON")
        return await run(*args, **kwargs)

    monkeypatch.setattr(app.Runner, "run", flaky)
    assert web.post("/profile", json={"text": "58 year old woman with lung cancer"}).status_code == status and len(calls) == 2


def test_ask_reports_real_lookups_and_refuses_other_trials(model):
    request = {"question": "look up NCT00000001 and NCT00000009", "profile": PATIENT, "trials": [{**TRIAL, "verdicts": [VERDICT]}]}
    body = web.post("/ask", json=request).json()
    assert body["looked_up"] == ["NCT00000001"] and body["records"]["NCT00000001"]["phases"] == ["PHASE2"]
    replies = [m["content"] for m in model[-1]["messages"] if m["role"] == "tool"]
    assert "PHASE2" in replies[0] and "not one of this match" in replies[1]


def test_wilson_interval():
    low, high = run_evals.wilson(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    assert run_evals.wilson(0, 10)[0] == 0 and run_evals.wilson(10, 10)[1] == pytest.approx(1)


def test_grade_matches_quote_with_or_without_bullet():
    criteria = [{"text": "ECOG PS 0-1", "family": "ecog", "gold": "met"}, {"text": "Stage IV disease", "family": "stage", "gold": "met"}]
    verdicts = [verdict("inclusion", "met", "* ECOG PS 0-1")]
    assert [g["got"] for g in run_evals.grade(criteria, verdicts)] == ["met", None]


def test_summary_counts_confident_wrong_and_pass_k():
    def run(case, got):
        return {"case": case, "graded": [{"gold": "unknown", "got": got}], "stats": {"seconds": 1, "input_tokens": 1, "output_tokens": 1, "usd": 0, "counts": {}}}

    summary = run_evals.summarize_match([run("a", "unknown"), run("a", "unknown"), run("b", "unknown"), run("b", "met")])
    assert summary["accuracy"]["k"] == 3 and summary["confident_wrong"]["k"] == 1
    assert summary["pass_k"]["k"] == 1 and summary["pass_k"]["n"] == 2  # case b failed once, so it fails pass^k


def test_gold_follows_the_profile_contract():
    p = {"age": 58, "stage": "stage IV", "ecog": None, "prior_treatments": ["carboplatin"], "biomarkers": []}
    facts = make_cases.profile_facts(p)
    assert facts["age"](18, 65) == "met" and facts["age"](60, 80) == "not_met"
    assert facts["stage"](["IV"]) == "met" and facts["stage"](["I", "II"]) == "not_met"
    assert facts["ecog"](1) == "unknown"  # the profile is silent
    assert facts["drug"](["carboplatin"]) == "met" and facts["drug"](["osimertinib"]) == "unknown"  # absence is not "no"
    assert make_cases.kleene_and("met", "unknown") == "unknown" and make_cases.kleene_and("unknown", "not_met") == "not_met"


@pytest.mark.parametrize(
    "family, profile, gold",
    [
        ("conditional_ecog", {"ecog": 2, "age": 69}, "met"),
        ("conditional_ecog", {"ecog": 2, "age": 70}, "not_met"),
        ("conditional_ecog", {"ecog": None, "age": 50}, "unknown"),
        ("stage_words", {"stage": "stage III"}, "met"),
        ("stage_words", {"stage": "stage II"}, "not_met"),
        ("biomarker_group", {"biomarkers": ["EGFR exon 19 deletion"]}, "met"),
        ("biomarker_group", {"biomarkers": []}, "unknown"),
        ("drug_count", {"prior_treatments": ["carboplatin", "docetaxel", "pemetrexed"]}, "met"),
        ("drug_count", {"prior_treatments": []}, "unknown"),
    ],
)
def test_gold_of_the_harder_families(family, profile, gold):
    full = {"age": 50, "stage": "unknown", "ecog": None, "prior_treatments": [], "biomarkers": [], **profile}
    assert make_cases.make_criterion(random.Random(0), family, full, 1)[1] == gold


def test_cases_are_deterministic_and_have_two_wordings():
    first, second = (make_cases.make_match_case(random.Random(1), 1, w=0) for _ in range(2))
    assert first == second
    text0, _ = make_cases.make_criterion(random.Random(2), "ecog", {"ecog": 1}, 0)
    text1, _ = make_cases.make_criterion(random.Random(2), "ecog", {"ecog": 1}, 1)
    assert text0 != text1


# --- the pages: untrusted text must never be assigned as HTML, and CDN scripts are pinned ---


@pytest.mark.parametrize("page", ["index.html", "evaluation.html"])
def test_pages_never_assign_html(page):
    source = (WEB / page).read_text()
    assert not re.search(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write", source)
    for url in re.findall(r'src="(https://cdn[^"]+)"', source):
        assert re.search(r"@\d+\.\d+\.\d+", url), f"unpinned CDN script: {url}"
