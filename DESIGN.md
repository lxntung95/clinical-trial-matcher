# Clinical Trial Matcher

## User story

As a clinical research coordinator screening a **synthetic** patient, I want recruiting trials from ClinicalTrials.gov with every eligibility criterion marked met / not met / unknown and the exact criterion text quoted, so that I can shortlist in minutes and know which facts to verify with the patient. It gives no medical advice, and real patient data is refused.

## Design

Built on the course's `wikipedia-deep-research` demo. Kept: the `MAX_TRIALS` = 8 cap, SSE streaming, the per-agent context panel, and LiteLLM on Vertex. `wikipedia.py` became `clinicaltrials.py` (public v2 API, no key).

```
POST /profile -> Profiler (PatientProfile) <- PHI regex guardrail
   <- editable profile: user confirms or edits (human-in-the-loop)
GET /run?profile&model&mode (SSE)
   CT.gov search -> age/sex filter -> first 8
   gather: Checker -> quote check -> Critic (if mode) -> one revision
   rank in code -> Writer (verdicts only) -> report, trials, steps, stats
```

- **Profiler** extracts age, sex, condition, stage, ECOG, biomarkers and prior treatments. ECOG and biomarkers were added because trials ask for them. Advice requests are refused.
- **Search** is code, not an LLM: the candidate list is already structured.
- **Checker**, one per trial in parallel, returns met / not_met / unknown with the criterion quote and a reason. Its prompt says the profile lists only what was described, so an unlisted treatment is *unknown*.
- **Quote check** is code: a quote must be a verbatim substring of the trial text, or the verdict is dropped. **Critic** (LLM) then audits the verdicts, with at most one revision.
- **Ranking** is code: a failed inclusion or an applying exclusion drops the trial; the rest sort by fewest unknowns. The **Writer** sees only ranked verdicts.
- **Model and mode** are chosen by the user. One model runs every agent of a run: Gemini 3.5 Flash-Lite, 3.5 Flash, 3.1 Pro, or OpenAI gpt-oss-120b. Modes: *fast* (low reasoning, no LLM Critic), *balanced*, *thinking* (medium reasoning). Claude is not enabled on this Vertex project.
- **Observability**: Langfuse traces, with spans per step and an `rss_mb` score; after each run the Run tab reads that run's trace back from Langfuse and draws its waterfalls, beside the in-app tokens, dollars and memory.
- **Deploy**: Cloud Run from GitHub, behind IAP.

Concepts: structured output, human-in-the-loop, guardrails, parallel fan-out, generator/critic, offline eval with pass^k, hill-climbing, tracing. The README maps each to a file.

## Evaluation

No human labels exist, so `evals/make_cases.py` builds 98 cases from criterion templates and synthetic profiles, and **code computes the gold label** from the template. Gold follows an open-world rule: *met* or *not met* only when the profile decides it, *unknown* when it is silent. Dev cases use one wording of each criterion and held-out cases another.

`evals/run_evals.py` scores each criterion, repeats every case k=3 times (**pass^3**: all three repeats fully right), and compares four layers: a bare Checker, then the three modes. It also checks profile extraction and the guardrails. Intervals are 95% Wilson.

**Hill-climbing** (`evals/HILLCLIMB.md`): one change per version, same suite, tune on dev, judge on held-out once, never edit a case. v0 made 93% of its errors by grading *unknown* as *not met*. v1 changed one prompt sentence: balanced accuracy rose from 76% to 94% on dev (92% on held-out, run for v1 only), and confident-wrong fell from 22% to 6% (8% held-out).

**The Critic did not earn its cost.** On held-out, the bare Checker scored 95%, balanced (with Critic) 92%, thinking 93%, and fast 94%.

## Token cost

Measured, Gemini 3.5 Flash through Vertex pricing (LiteLLM rates), held-out cases:

| Layer | $ per 100 cases | p50 / p90 s | Tokens in / out per case |
|---|---|---|---|
| Bare Checker | 1.64 | 6 / 11 | 575 / 1,721 |
| Fast | 0.82 | 5 / 9 | 575 / 814 |
| Balanced | 3.01 | 13 / 36 | 1,248 / 3,138 |
| Thinking | 3.18 | 17 / 22 | 1,245 / 3,323 |

A full task (8 real trials, Profiler, Checkers, Critics, Writer) cost **$0.48 and 52 s** in balanced mode (33k in, 47k out). Reasoning tokens dominate: output is about 1.4x input. The first estimate in this file, $0.01 to $0.03, was more than 15x too low. Evals cost $1 to $5 per configuration, paid from course credits.

## Metrics

On every run, the Run tab and Langfuse show seconds, tokens and dollars per step and per agent, plus process memory. At scale I would watch confident-wrong rate (the error a coordinator cannot see), unknown rate, Critic revision rate, quote-drop rate, cost and p90 latency per task, guardrail refusal rate, and the share of runs with zero matches. IAP authenticates before the app runs, so authentication time cannot be measured in-app.

## Risks

- **The gold labels are ours.** They come from templates, so they are cleaner than real eligibility text and encode the open-world rule: a reader could argue an empty treatment list means "none". Most remaining errors sit there (prior-treatment criteria, empty lists). Scores overstate real accuracy.
- **Too many unknowns.** About 81% of verdicts on a real NSCLC run are *unknown*: a profile has few fields and trials ask for labs. Most trials show "no failed criterion", and ranking barely separates them. The fix is a richer profile, not a looser Checker.
- **Messy text.** CT.gov markdown backslashes broke the verbatim quote check; unescaping once at the source removed those failures.
- **Critic and reasoning.** Neither measurably helps on this suite, and they double cost and latency. The suite cannot show gains on messy real text, so they stay as options, not defaults of conviction.
- **Preview models and flakiness.** Gemini 3.1 Pro is a preview. Guardrail accuracy dipped to 89% in thinking mode on held-out, with repeats too few to tell noise from cause.
- **Search recall.** `query.cond` alone can miss or mis-return trials.
- **The PHI regex** misses names and addresses; synthetic-only is a policy, not a guarantee.
