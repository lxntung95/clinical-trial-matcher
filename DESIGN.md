# Clinical Trial Matcher

## User story

As a clinical research coordinator (TBD: or a patient advocate) screening a **synthetic** patient, I want recruiting trials from ClinicalTrials.gov with every eligibility criterion marked met / not met / unknown and the exact criterion text quoted, so that I can shortlist in minutes and know which facts to verify with the patient. It gives no medical advice, and real patient data is discouraged.

## Design

Built on the course's `wikipedia-deep-research` demo. Kept: a code-enforced cap (`MAX_TRIALS` = 8), SSE streaming, the per-agent context panel, and the LiteLLM → Gemini on Vertex settings. Changed: `wikipedia.py` becomes `clinicaltrials.py` (public v2 API, no key); python-dotenv and the Wikimedia credentials go.

```
POST /profile -> Profiler (PatientProfile, structured) <- PHI regex guardrail
   <- editable profile: user confirms or edits (human-in-the-loop)
GET /run?profile=... (SSE)
   clinicaltrials.py: CT.gov search (READ) -> age/sex filter -> first MAX_TRIALS
   asyncio.gather: Checker 1 <-> Critic | ... | Checker N <-> Critic
   rank in code -> Writer (verdicts only) -> report + context panel
```

- **Profiler** turns free text into a `PatientProfile` (age, sex, condition, stage, prior treatments). A regex input guardrail rejects PHI-like text (SSN, phone, email, MRN, full dates). Advice requests are refused in the instructions, and code appends a fixed disclaimer.
- **Search** is code, not an LLM: the planning call adds cost and the candidate list is already structured. Age and sex are filtered from the trial's structured fields.
- **Checker** (flash-lite), one per trial in parallel, reads the raw criteria text and returns `TrialVerdicts`: criterion quote, inclusion or exclusion, met / not_met / unknown, reason.
- **Critic** (flash, a stronger model than the Checker) runs after it, as in `wikipedia-deck-critic`. Code first checks each quote is a verbatim substring of the trial text; the Critic then audits every verdict. At most one revision; quotes still not found are dropped.
- **Ranking** is code: any inclusion not met, or exclusion that applies, drops the trial; the rest are ordered by fewest unknowns. The **Writer** sees only the ranked verdicts and writes the summary.
- **Environment**: READ only. Nothing is stored beyond the in-memory run.
- **Observability**: Langfuse via `OpenAIAgentsInstrumentor` (free tier).
- **Deploy**: Cloud Run with continuous deployment from GitHub, behind IAP.

## Evaluation

`evals.py`, modelled on the NYC 311 demo's Langfuse experiment, runs a silver dataset: synthetic patients built to clearly meet, fail or omit specific criteria of real trials. Labels are known by construction and a sample is hand-checked (size TBD).

- Deterministic checks: schema validity, verbatim quotes, age/sex agree with the structured fields, guardrail cases (advice, PHI) refuse.
- Metrics: per-criterion accuracy, unknown rate, confident-wrong rate (the worst error).
- **pass^k, k=3**: an item passes only if all three runs pass, since a coordinator needs stable answers.
- Ablation: with versus without the Critic, to show whether it earns its cost.

## Token cost

Per task at 8 trials (estimates, to be replaced by Langfuse measurements):

| Step | Calls | Tokens each (in / out) |
|---|---|---|
| Profiler | 1 | 1k / 0.3k |
| Checker | 8 | 2k / 0.8k |
| Critic | 8 | 3k / 0.4k |
| Writer | 1 | 8k / 0.8k |

About 50k in and 11k out (Critic and Writer on the pricier flash), so roughly $0.01–0.03 on Gemini Flash-class pricing (exact Vertex rates TBD), paid from course credits. An eval run costs items × k tasks.

## Metrics

At scale: Critic revision rate and quote-check failure rate (Checker quality), unknown rate, share of profiles edited at approval (Profiler quality), cost and p95 latency per task, CT.gov and Vertex error rates against the 5-minute budget, guardrail trigger rate, and the share of runs with zero matches.

## Risks

Outcomes from the first run (8 trials, one synthetic NSCLC patient; the full eval is TBD).

- **Eligibility text is messy free text.** A median of about 290 words and 12 bullets, but some trials have almost no structure, with nested and compound criteria ("or", "unless", "within 6 months"). **Outcome:** CT.gov text is markdown (`\>`, `\[`), and models dropped the backslashes: 0–25% of quotes failed the verbatim check and some were lost after revision. Fixed at the source by unescaping once; 0 failures across 8 trials afterwards.
- **No ground truth.** No public per-criterion labels exist for trials, so silver labels are written by us or a model and share the Checker's blind spots.
- **"Unknown" is ambiguous.** Too many unknowns makes the tool useless, too few means guessing (for example, "adequate organ function" with no labs). **Outcome:** about 85% of verdicts are unknown, since a profile has five fields and trials ask for labs and performance status, so most trials show "no failed criterion" and the ranking barely separates them. Exclusion polarity is also easy to flip: "met" on an exclusion criterion means the patient is excluded.
- **The Critic may rubber-stamp** or flip correct verdicts, since it is the same model family. Not yet measured: the ablation is TBD.
- **Search recall.** `query.cond` alone may miss trials or return irrelevant ones.
- **The PHI regex** will miss names and addresses; synthetic-only is a policy, not a guarantee.
