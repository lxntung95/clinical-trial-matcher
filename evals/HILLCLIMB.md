# Hill-climbing: v0 → v1 → v2

Each version adds more of the app around the same model, on the same cases (`evals/cases.jsonl`, from `uv run python -m evals.make_cases`). Scores live in `evals/runs/<model>-<mode>-<version>.json` and are drawn on `/evaluation`, with the method at the bottom of that page.

| Version | What judges a trial | What it adds |
|---|---|---|
| v0 | The model alone: the profile, the criteria and a request for a JSON list | baseline |
| v1 | The Checker agent alone | instructions (an unlisted treatment is *unknown*), an output schema, "not stated" for what the profile omits |
| v2 | The full pipeline | a quote check in code, an LLM Critic (not in Fast), at most one revision |

## Rules

1. **A step is worth keeping if** accuracy and pass^3 rise and confident-wrong does not. Confident-wrong is a met or not-met verdict that the profile does not support: the error a coordinator cannot see.
2. **Cases are fixed before any run** and never edited to change a score.
3. **Every configuration runs once.** Numbers are reported as they come out.

## Outcome

v1 passes rule 1 in every model and mode. **v2 does not pass it** on these cases: it raises accuracy only in Fast, and lowers it in Balanced and Thinking. The app still runs v2, because its quote check guards the citations on real trial text, which this synthetic suite does not test. The suite was also used to tune the Checker earlier and has no held-out part, so v1's margin is optimistic.

An earlier history, with one prompt change per version and a held-out split, is in git at `e375499`.
