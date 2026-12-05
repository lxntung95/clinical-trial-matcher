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
   gather: Checker -> quote check -> Critic -> one revision
   rank in code -> Writer (top 3) -> report, trials, steps, stats
```

- **Profiler** extracts age, sex, condition, stage, ECOG, biomarkers and prior treatments. Advice requests are refused.
- **Search** is code, not an LLM: the candidate list is already structured.
- **Checker**, one per trial in parallel, returns met / not_met / unknown with the criterion quote and a reason. Its prompt says the profile lists only what was described, so an unlisted treatment is *unknown*.
- **Quote check** is code: a quote must be a verbatim substring of the trial text, or the verdict is dropped. **Critic** (LLM) audits the verdicts, with at most one revision.
- **Ranking** is code: a failed inclusion or an applying exclusion drops the trial; the rest sort by fewest unknowns. The **Writer** summarizes only the top 3; code builds the report.
- **Model and mode** are chosen by the user. One model runs every agent of a run: Gemini 3.5 Flash or OpenAI gpt-oss-120b (both evaluated). Modes: *fast* (low reasoning), *balanced*, *thinking* (medium reasoning).
- **Explainer** answers follow-ups from the verdicts, with one tool (a matched trial's record), states its confidence, and refuses treatment advice.
- **Observability**: Langfuse traces with spans per step and an `rss_mb` score; the Run tab draws them beside tokens, dollars and memory.
- **Deploy**: Cloud Run from GitHub, behind IAP.

Concepts: structured output, human-in-the-loop, guardrails, parallel fan-out, generator/critic, offline eval with pass^k, hill-climbing, tracing. The README maps each to a file.

## Evaluation

With no human labels, `evals/make_cases.py` builds cases from criterion templates (negation, drug classes, substages, strict ages, exceptions, "or") and synthetic profiles, and **code computes the gold label**. Gold follows an open-world rule: *met* or *not met* only when the profile decides it, *unknown* when it is silent.

`evals/run_evals.py` ran 25 cases (200 criteria) k=3 times for both models, three modes and three versions (`evals/HILLCLIMB.md`): v0 the model alone, v1 the Checker agent, v2 the full pipeline. **pass^3**: all three repeats fully right. Cost: about $16.

Accuracy / confident-wrong, %:

| Model, mode | v0 | v1 | v2 |
|---|---|---|---|
| Flash fast | 73.0 / 27.0 | 97.0 / 3.0 | 99.3 / 0.7 |
| Flash balanced | 71.2 / 28.8 | 98.7 / 1.3 | 99.5 / 0.5 |
| Flash thinking | 70.7 / 29.3 | 98.2 / 1.8 | 99.7 / 0.3 |
| gpt-oss fast | 75.0 / 24.2 | 96.3 / 3.7 | 96.7 / 3.3 |
| gpt-oss balanced | 74.7 / 25.2 | 97.2 / 2.8 | 97.7 / 2.3 |
| gpt-oss thinking | 74.2 / 25.8 | 96.8 / 3.2 | 98.2 / 1.8 |

All six rows improve at each step; pass^3 went from 4-12% (v0) to 68-84% (v1) to 76-96% (v2). Profile extraction scored 99-100%, guardrails 100%.

**The second step is small**: 95 confident-wrong verdicts at v1, 54 at v2, of 3,600 each. **The first is optimistic**: the Checker was tuned earlier on most of these templates.

**The Critic first made things worse**: lacking the Checker's verdict definitions, it flipped correct verdicts. With them shared, one run on new cases gave this table.

## Token cost

Gemini 3.5 Flash at list price, v2 on the eval cases:

| Mode | $ per 100 cases | p50 / p90 s | Tokens in / out per case |
|---|---|---|---|
| Fast | 1.72 | 14 / 60 | 1,794 / 1,607 |
| Balanced | 3.46 | 14 / 20 | 1,698 / 3,562 |
| Thinking | 3.55 | 24 / 95 | 1,737 / 3,653 |

gpt-oss: under $0.10 per 100 cases. A full task (8 real trials) on Flash cost **$0.57, 40 s** balanced and $0.27, 22 s fast. Reasoning tokens dominate.

## Metrics

On every run, the Run tab and Langfuse show seconds, tokens and dollars per step and per agent, plus process memory. At scale I would watch confident-wrong rate (the error a coordinator cannot see), unknown rate, Critic revision rate, quote-drop rate, cost and p90 latency per task, guardrail refusal rate, and the share of runs with zero matches. The app cannot time IAP sign-in.

## Risks

- **Gold labels are ours; the suite is synthetic.** Templates are cleaner than real eligibility text and encode the open-world rule. The profile cannot tell "no prior treatment" from "not described" (both `[]`), so both are *unknown*; splitting them needs a schema change. Scores overstate real accuracy; a fully held-out set would fix the tuning bias.
- **Too many unknowns.** About 81% of verdicts on a real NSCLC run are *unknown*: a profile has few fields and trials ask for labs. Ranking barely separates trials. The fix is a richer profile, not a looser Checker.
- **Messy text.** CT.gov markdown backslashes broke the verbatim quote check; unescaping once at the source removed those failures.
- **Critic and reasoning.** The Critic adds about 50% to Flash cost for a small gain, and can overturn right answers. Thinking showed no clear gain.
- **Search recall.** `query.cond` alone can miss or mis-return trials.
- **The PHI regex** misses names and addresses; synthetic-only is a policy, not a guarantee.
