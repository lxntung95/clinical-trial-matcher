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
from openai import AsyncOpenAI

import app
import clinicaltrials
from evals import make_cases, run_evals

WEB = Path(__file__).parent.parent / "web"


def verdict(kind, result, quote="q"):
    return app.Verdict(quote=quote, kind=kind, verdict=result, reason="")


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


# --- the evals: scoring and gold labels ---


def test_reasoning_tokens_count_as_output():
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 22, "completion_tokens_details": {"reasoning_tokens": 7}}  # as Vertex sends it
    choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
    reply = httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice], "usage": usage})
    fake = AsyncOpenAI(api_key="x", base_url="http://fake/v1", http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request: reply)))
    result = asyncio.run(Runner.run(Agent(name="a", model=app.VertexModel(model="m", openai_client=fake)), "hi"))
    assert result.context_wrapper.usage.output_tokens == 12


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


def test_cases_are_deterministic_and_split_by_wording():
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
