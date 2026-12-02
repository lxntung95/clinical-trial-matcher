# Hill-climbing log

The loop that improves the Checker and Critic, in the style of the FOMC project: measure, change one thing, measure again, keep the change only if the numbers say so. Scores live in `evals/runs/*.json` and are drawn on `/evaluation`; this file records what was changed and why, not the numbers.

## Rules

1. **One change per version.** A version is a commit; its runs are named `<model>-<mode>-<version>-<split>.json`.
2. **Same suite every time.** `evals/cases.jsonl` is generated once by `uv run python -m evals.make_cases` and never edited to make a score look better.
3. **Tune on dev, judge on held-out.** Dev cases use wording A of every criterion; held-out cases use wording B. Held-out is run once per kept version at the end, so a gain that only memorizes dev wording shows up as a gap.
4. **Keep a change only if** accuracy rises *and* confident-wrong does not. Confident-wrong is a met or not-met verdict that the profile does not support: the error a coordinator cannot see.
5. **Move checks into code before tuning prompts.** The quote check is code for this reason: it removed a failure that prompt wording had not.
6. **Log every attempt**, including the discarded ones.

## Versions

| Version | The one change | Kept? | Why |
|---|---|---|---|
| v0 | Shipped pipeline plus ECOG and biomarker fields on the profile; Checker with a "never guess" line, Critic on the same model | baseline | Starting point for every later comparison |
| v1 | Checker prompt: a treatment, biomarker or event the profile does not list is "unknown", never "not_met"; "not_met" needs a contradicting profile fact | kept | v0 errors were 93% `unknown` graded `not_met` (drug 15% and platinum 36% accurate). On dev, balanced went from 76% to 94% accuracy and from 22% to 6% confident-wrong, at the same cost and latency. A real-trial run stayed at about the same unknown rate. Held-out (wording B), run once: balanced 92%, fast 94%, thinking 93%, within 2 points of dev, so no sign of tuning to dev wording (v0 was not run on held-out) |
| v2 | `trial_prompt` shows the Checker "not stated" instead of `[]` for what the profile does not say (`profile_text`) | kept | Hypothesis: v1's remaining errors were all `unknown` graded `not_met` on an empty treatment list. Dev: balanced 94% to 100% accuracy and 5.6% to 0% confident-wrong, fast 83% to 99.9%, thinking 100%. Held-out, run once: fast 100%, balanced 99.4%, thinking 99.7%, confident-wrong 0 to 0.6% (v1: 6 to 8%). No v3: dev left almost no errors to attack, and nothing was discarded |
