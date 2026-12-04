# Clinical Trial Matcher

## User story

As a clinical research coordinator screening a **synthetic** patient, I want recruiting trials from ClinicalTrials.gov with every eligibility criterion marked met / not met / unknown and the exact criterion text quoted, so that I can shortlist in minutes and know which facts to verify with the patient. It gives no medical advice, and real patient data is refused.

## Design

From the course's `wikipedia-deep-research` demo I kept the `MAX_TRIALS` = 8 cap, SSE streaming, the context panel, and Vertex AI, now called directly (LiteLLM took 280 MB of 512). `wikipedia.py` became `clinicaltrials.py`.

```
POST /profile -> Profiler (PatientProfile) <- PHI regex guardrail
   <- editable profile: user confirms or edits (human-in-the-loop)
GET /run?profile&model&mode (SSE)
   CT.gov search -> age/sex filter -> first 8
   gather: Checker -> quote check -> Critic (if mode) -> one revision
   rank in code -> Writer (top 3) -> report, trials, steps, stats
```

- **Profiler** extracts age, sex, condition, stage, ECOG, biomarkers and prior treatments. Advice requests are refused.
- **Search** is code, not an LLM: the candidate list is already structured.
- **Checker**, one per trial in parallel, returns met / not_met / unknown with the criterion quote and a reason. Its prompt says the profile lists only what was described, so an unlisted treatment is *unknown*.
- **Quote check** is code: a quote must be a verbatim substring of the trial text, or the verdict is dropped. **Critic** (LLM) audits the verdicts, with at most one revision.
- **Ranking** is code: a failed inclusion or an applying exclusion drops the trial; the rest sort by fewest unknowns. The **Writer** summarizes only the top 3; code builds the report.
- **Model and mode** are chosen by the user. One model runs every agent of a run: Gemini 3.5 Flash or OpenAI gpt-oss-120b (both evaluated). Modes: *fast* (low reasoning, no LLM Critic), *balanced*, *thinking* (medium reasoning).
- **Explainer** answers follow-ups from the verdicts, with one tool (a matched trial's record), states its confidence, and refuses treatment advice.
- **Observability**: Langfuse traces with spans per step and an `rss_mb` score; the Run tab draws them beside tokens, dollars and memory.
- **Deploy**: Cloud Run from GitHub, behind IAP.

Concepts: structured output, human-in-the-loop, guardrails, parallel fan-out, generator/critic, offline eval with pass^k, hill-climbing, tracing. The README maps each to a file.

## Evaluation

No human labels exist, so `evals/make_cases.py` builds cases from criterion templates (negation, drug classes, substages, strict ages, exceptions, "or") and synthetic profiles, and **code computes the gold label**. Gold follows an open-world rule: *met* or *not met* only when the profile decides it, *unknown* when it is silent.

`evals/run_evals.py` ran 32 cases (256 criteria) k=3 times for both models, three modes and three versions (`evals/HILLCLIMB.md`): v0 the model alone, v1 the Checker agent, v2 the full pipeline. **pass^3**: all three repeats fully right. Cost: about $20.

Accuracy / confident-wrong, %:

| Model, mode | v0 | v1 | v2 |
|---|---|---|---|
| Flash fast | 82 / 17 | 98 / 1.2 | 99 / 0.9 |
| Flash balanced | 81 / 18 | 99 / 0.0 | 98 / 1.2 |
| Flash thinking | 81 / 18 | 99 / 0.1 | 98 / 1.2 |
| gpt-oss fast | 86 / 14 | 97 / 1.7 | 98 / 2.2 |
| gpt-oss balanced | 85 / 15 | 99 / 0.5 | 96 / 2.9 |
| gpt-oss thinking | 85 / 15 | 99 / 0.9 | 97 / 2.0 |

pass^3 rose from 19-28% (v0) to 69-94% (v1). Profile extraction scored 99.7-100%, guardrails 98-100%.

**v1 overstates itself.** The Checker's instructions were tuned earlier on these templates, and nothing is held out.

**The Critic did not earn its cost.** v2 matched v1 in fast and lost in balanced and thinking, mostly in cases the Critic sent back for revision.

## Token cost

Gemini 3.5 Flash at list price, v2 on the eval cases:

| Mode | $ per 100 cases | p50 / p90 s | Tokens in / out per case |
|---|---|---|---|
| Fast | 1.22 | 9 / 46 | 668 / 1,242 |
| Balanced | 3.75 | 17 / 41 | 1,560 / 3,906 |
| Thinking | 3.68 | 18 / 52 | 1,560 / 3,826 |

gpt-oss: under $0.10 per 100 cases. A full task (8 real trials) on Flash cost **$0.57, 40 s** balanced and $0.16 fast. Reasoning tokens dominate.

## Metrics

On every run, the Run tab and Langfuse show seconds, tokens and dollars per step and per agent, plus process memory. At scale I would watch confident-wrong rate (the error a coordinator cannot see), unknown rate, Critic revision rate, quote-drop rate, cost and p90 latency per task, guardrail refusal rate, and the share of runs with zero matches. IAP authenticates before the app runs, so the app cannot time it.

## Risks

- **Gold labels are ours; the suite is synthetic.** They come from templates, so they are cleaner than real eligibility text and encode the open-world rule. The profile cannot tell "no prior treatment" from "not described" (both `[]`), so both are *unknown*; splitting them needs a schema change. Scores overstate real accuracy; a held-out set of unseen criterion families would fix the tuning bias.
- **Too many unknowns.** About 81% of verdicts on a real NSCLC run are *unknown*: a profile has few fields and trials ask for labs. Most trials show "no failed criterion", and ranking barely separates them. The fix is a richer profile, not a looser Checker.
- **Messy text.** CT.gov markdown backslashes broke the verbatim quote check; unescaping once at the source removed those failures.
- **Critic and reasoning.** Neither helps here, and the Critic adds about 70% to cost. They stay as options: this suite cannot test messy real text.
- **Search recall.** `query.cond` alone can miss or mis-return trials.
- **The PHI regex** misses names and addresses; synthetic-only is a policy, not a guarantee.
