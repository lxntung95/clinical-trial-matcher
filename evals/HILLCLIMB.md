# Hill-climbing: v0 → v1 → v2

Each version adds more of the app around the same model, on the same cases (`evals/cases.jsonl`, from `uv run python -m evals.make_cases`). Scores live in `evals/runs/<model>-<mode>-<version>.json` and are drawn on `/evaluation`, with the method at the bottom of that page.

| Version | What judges a trial | What it adds |
|---|---|---|
| v0 | The model alone: the profile, the criteria and a request for a JSON list | baseline |
| v1 | The Checker agent alone | instructions (an unlisted treatment is *unknown*), an output schema, "not stated" for what the profile omits |
| v2 | The full pipeline | a quote check in code, an LLM Critic, at most one revision |

## Rules

1. **A step is worth keeping if** accuracy and pass^3 rise and confident-wrong does not. Confident-wrong is a met or not-met verdict that the profile does not support: the error a coordinator cannot see.
2. **Cases are fixed before any run** and never edited to change a score.
3. **Every configuration runs once.** Numbers are reported as they come out. Only a call that got no reply is run again.

## Outcome

v1 and v2 both pass rule 1 in every model and mode: accuracy and pass^3 rise and confident-wrong falls from v0 to v1 to v2. The first step is large. The second is small (confident-wrong over all six configurations: 95 at v1, 54 at v2, out of 3,600), and most of what is left is "at least N prior drugs" and the adjuvant-setting exception.

A first run had v2 below v1 in Balanced and Thinking. The cause was the Critic, which judged without the Checker's verdict definitions and flipped correct exclusion verdicts. Both agents now share them, and the Critic runs in Fast too. The fix was checked on development cases (another seed), then measured once on new cases. Most criterion templates had been used to tune the Checker earlier, so v1's margin is optimistic.

An earlier history, with one prompt change per version and a held-out split, is in git at `e375499`.
