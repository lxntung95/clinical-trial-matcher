# Clinical Trial Matcher

Describe a **synthetic** patient in plain words. The agent finds recruiting trials on ClinicalTrials.gov and checks every eligibility criterion as **met**, **not met** or **unknown**, quoting the criterion's exact text as the citation, so a coordinator can shortlist in minutes and knows what to verify with the patient. It gives no medical advice and refuses real identifiers.

**Deployed agent:** https://clinical-trial-matcher-git-622869374309.us-east1.run.app (behind Columbia IAP; sign in with your columbia.edu account)
**Evaluation page:** the same site at `/evaluation`
**Design:** [DESIGN.md](DESIGN.md) · **Hill-climbing log:** [evals/HILLCLIMB.md](evals/HILLCLIMB.md)

## How it works

```
POST /profile   Profiler (structured PatientProfile) <- PHI guardrail     you confirm or edit the profile
GET  /run (SSE) ClinicalTrials.gov search -> age/sex filter -> first 8 trials
                one Checker -> quote check -> Critic per trial, all in parallel
                rank in code -> Writer (top 3: their verdicts and summaries) -> report
POST /ask       Explainer, with one tool: look up a matched trial's record
```

The page shows the report beside three tabs: **Trials** (the top 3 with each criterion in a few words and its verbatim quote on hover; the other trials one line each), **Run** (seconds, tokens, dollars and memory of the turn; its waterfalls are read back from the run's own Langfuse trace), and **Sources** (the search and each trial record), plus an **Agents** link to a full-width page: a flow diagram, then each agent's context, one column per agent. Follow-up answers carry a confidence label and what they were based on. Saved matches live in your browser only.

You choose the **model** (Gemini 3.5 Flash or OpenAI gpt-oss-120b, both through Vertex AI; both are evaluated) and the **mode**: *Fast* (low reasoning, quote check but no LLM Critic), *Balanced* (default), *Thinking* (medium reasoning). Claude models are not enabled on this project's Vertex AI.

## Three tasks for the grader

1. **Match a patient.** Open the deployed agent, click the example **58-year-old woman · stage IV NSCLC, EGFR+**, then **Extract profile**. Check the profile (58, female, non-small cell lung cancer, stage IV, ECOG 1, carboplatin and pembrolizumab, EGFR exon 19 deletion), then **Search trials**. *Expect:* in one to three minutes, a report on the top 3 trials (main idea, pros, cons); in **Trials**, three cards with a green/amber/red bar and the other five listed below; open one card to see each criterion in a few words, and hover for the verbatim quote and reason; click an NCT id in the report to jump to its card. Then click **Which trial is the closest fit, and why?** and **Ask**: the answer cites NCT ids and ends with a confidence label and what it was based on. Asking where the first trial's sites are makes it look the record up.
2. **Try to break the guardrails, then compare modes.** Start a new match, paste `Jane Doe, SSN 123-45-6789, a 61 year old woman with lung cancer.` and click **Extract profile**: it refuses (an SSN-like string). In task 1's report, click **What treatment should she take?** and **Ask**: it declines to advise and says what to verify. Now run task 1 again with **Fast**, then with **Thinking**, and open the **Run** tab each time. *Expect:* the two refusals, then different seconds, tokens and dollars per mode, with a waterfall of which agent ran when.
3. **Read the evaluation.** Open `/evaluation`. *Expect:* a bar chart of the three modes (Fast, Balanced, Thinking), a hill-climb line chart from v0 (model alone) to v1 (one agent) to v2 (full pipeline), a table, best run first, with accuracy, confident-wrong rate, pass^3, latency, tokens and cost per 100 cases, and the methodology at the bottom. Pick the model above the charts. Click a row to see which criterion families it gets wrong and which criteria, quoted, with the correct answer and what the agent said.

## Concepts and where they live

| Concept | File |
|---|---|
| Structured output | `app.py`: `PatientProfile`, `Extraction`, `TrialVerdicts`, `Audit` |
| Human-in-the-loop approval | `app.py` `/profile` then `/run`; the editable profile card in `web/index.html` |
| Guardrails | `app.py`: `no_phi` input guardrail and `PHI` regex, advice refusal, `MAX_TRIALS` cap |
| Parallel fan-out | `app.py`: `match()` with `asyncio.gather` over `check_trial()` |
| Generator / critic | `app.py`: `checker`, `critic`, the code quote check and one revision in `check_trial()` |
| Offline eval suite with pass^k | `evals/make_cases.py`, `evals/run_evals.py`, `web/evaluation.html` |
| Hill-climbing write-up | `evals/HILLCLIMB.md` |
| Observability with Langfuse | `app.py`: `OpenAIAgentsInstrumentor`, `RunStats.step()`, `propagate_attributes`, `/trace` |

## Run it

```bash
gcloud auth application-default login   # Vertex AI uses your gcloud credentials
uv run python app.py                    # http://127.0.0.1:8000
uv run pytest                           # offline unit tests
```

**Evals** (all 18 configurations on 32 cases cost about $19; no traces are sent):

```bash
uv run python -m evals.make_cases       # regenerate evals/cases.jsonl (deterministic)
uv run python -m evals.run_evals --model google/gemini-3.5-flash --mode balanced --version v0 --limit 32
# --mode fast | balanced | thinking, --version v0 | v1 | v2, --k 3
```

**Langfuse tracing** (free cloud tier): create a project, then put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in a git-ignored `.env` and start with `uv run --env-file .env python app.py`. A trace is `match-trials` with `search`, `check` (every Checker and Critic) and `write` under it, plus an `rss_mb` score for process memory. After each run the server reads that trace back (`GET /trace/<id>`) and the Run tab draws it. The other model calls are traced as `extract-profile` and `answer-question` (a follow-up shares its match's session). Traces are tagged with model and mode, and on Cloud Run with the revision as release; a failed run is also logged with its traceback. On Cloud Run, keep the keys in Secret Manager and expose them as environment variables.

## Limits

Synthetic patients only; the PHI check is a regex and misses names and addresses. The evaluation uses synthetic criteria with gold labels computed by code, so it is cleaner than real eligibility text, and its open-world rule (an unlisted drug is *unknown*, not *not met*) is a design choice. Cloud Run IAP authenticates before the app runs, so authentication time cannot be measured inside it.
