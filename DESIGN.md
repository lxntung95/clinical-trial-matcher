# Clinical Trial Matcher

## User story

As a clinical research coordinator screening a **synthetic** patient, I want recruiting trials from ClinicalTrials.gov with every eligibility criterion marked met / not met / unknown and the exact criterion text quoted, so that I can shortlist in minutes and know which facts to verify with the patient. It gives no medical advice, and real patient data is refused.

## Design

Built on the course's `wikipedia-deep-research` demo; kept the `MAX_TRIALS` = 8 cap, SSE streaming, the context panel, and Vertex AI, now called directly (LiteLLM took 280 MB of 512). `wikipedia.py` became `clinicaltrials.py` (public v2 API, no key).

```
POST /profile -> Profiler (PatientProfile) <- PHI regex guardrail
   <- editable profile: user confirms or edits (human-in-the-loop)
GET /run?profile&model&mode (SSE)
   CT.gov search -> age/sex filter -> first 8
   gather: Checker -> quote check -> Critic (if mode) -> one revision
   rank in code -> Writer (verdicts only) -> report, trials, steps, stats
```

- **Profiler** extracts age, sex, condition, stage, ECOG, biomarkers and prior treatments. Advice requests are refused.
- **Search** is code, not an LLM: the candidate list is already structured.
- **Checker**, one per trial in parallel, returns met / not_met / unknown with the criterion quote and a reason. Its prompt says the profile lists only what was described, so an unlisted treatment is *unknown*.
- **Quote check** is code: a quote must be a verbatim substring of the trial text, or the verdict is dropped. **Critic** (LLM) then audits the verdicts, with at most one revision.
- **Ranking** is code: a failed inclusion or an applying exclusion drops the trial; the rest sort by fewest unknowns. The **Writer** sees only ranked verdicts.
- **Model and mode** are chosen by the user. One model runs every agent of a run: Gemini 3.5 Flash, 3.1 Pro, or OpenAI gpt-oss-120b (only Flash is evaluated). Modes: *fast* (low reasoning, no LLM Critic), *balanced*, *thinking* (medium reasoning). Claude is not enabled on this Vertex project.
- **Explainer** answers a coordinator's follow-up questions from the profile and verdicts only, cites NCT ids, and refuses treatment advice.
- **Observability**: Langfuse traces, with spans per step and an `rss_mb` score; after each run the Run tab reads that run's trace back from Langfuse and draws its waterfalls, beside the in-app tokens, dollars and memory.
- **Deploy**: Cloud Run from GitHub, behind IAP.

Concepts: structured output, human-in-the-loop, guardrails, parallel fan-out, generator/critic, offline eval with pass^k, hill-climbing, tracing. The README maps each to a file.

## Evaluation

No human labels exist, so `evals/make_cases.py` builds 98 cases from criterion templates (negation, drug classes, substages, strict ages, exceptions, "or") and synthetic profiles, and **code computes the gold label** from the template. Gold follows an open-world rule: *met* or *not met* only when the profile decides it, *unknown* when it is silent. Dev cases use one wording of each criterion and held-out cases another.

`evals/run_evals.py` scores each criterion, repeats every case k=3 times (**pass^3**: all three repeats fully right), and compares the three modes. It also checks profile extraction and the guardrails. Intervals are 95% Wilson.

**Hill-climbing** (`evals/HILLCLIMB.md`): one change per version, tune on dev, judge on held-out once. An easier first suite saturated at 99-100%, so I replaced it with this harder one and re-measured every version. Balanced dev accuracy: v0 79%, v1 94%, v2 97%; confident-wrong 19%, 5%, 0.1%; pass^3 25%, 70%, 85%. v1: an unlisted treatment is *unknown*. v2: show "not stated", not an empty list. v3 (a drug satisfies its class) was **discarded**: confident-wrong rose. Held-out for v2, once: 99% accuracy, 1% confident-wrong, pass^3 90%.

**The Critic did not earn its cost.** On held-out, fast (no Critic) scored 99.2%, balanced (with Critic) 99.0%, thinking 99.0%.

## Token cost

Gemini 3.5 Flash at list price, held-out cases, measured before dropping LiteLLM:

| Mode | $ per 100 cases | p50 / p90 s | Tokens in / out per case |
|---|---|---|---|
| Fast | 1.01 | 6 / 8 | 619 / 1,018 |
| Balanced | 3.33 | 13 / 19 | 1,378 / 3,471 |
| Thinking | 3.37 | 18 / 41 | 1,375 / 3,511 |

A full task (8 real trials, Profiler, Checkers, Critics, Writer) cost **$0.48 to $0.75, 52 to 63 s** in balanced mode (two patients). Reasoning tokens dominate: output is about 1.4x input. My first estimate, $0.01 to $0.03, was 15x too low. Evals cost $1 to $5 per configuration.

## Metrics

On every run, the Run tab and Langfuse show seconds, tokens and dollars per step and per agent, plus process memory. At scale I would watch confident-wrong rate (the error a coordinator cannot see), unknown rate, Critic revision rate, quote-drop rate, cost and p90 latency per task, guardrail refusal rate, and the share of runs with zero matches. IAP authenticates before the app runs, so authentication time cannot be measured in-app.

## Risks

- **Gold labels are ours; the suite is synthetic.** They come from templates, so they are cleaner than real eligibility text and encode the open-world rule. The profile cannot tell "no prior treatment" from "not described" (both `[]`), so both are *unknown*; splitting them needs a schema change. Scores overstate real accuracy.
- **Too many unknowns.** About 81% of verdicts on a real NSCLC run are *unknown*: a profile has few fields and trials ask for labs. Most trials show "no failed criterion", and ranking barely separates them. The fix is a richer profile, not a looser Checker.
- **Messy text.** CT.gov markdown backslashes broke the verbatim quote check; unescaping once at the source removed those failures.
- **Critic and reasoning.** Neither measurably helps here, and they roughly triple cost and double latency. The suite cannot show gains on messy real text, so they stay as options.
- **Preview models.** Gemini 3.1 Pro is a preview, and only Flash is evaluated.
- **Search recall.** `query.cond` alone can miss or mis-return trials.
- **The PHI regex** misses names and addresses; synthetic-only is a policy, not a guarantee.
