# Pre-registration: the clean model (written 2026-11-24, before any clean model was built)

Why: the organisers ruled that Test.csv may not be used to tune the simulator, even as a
diagnostic (#35368, 2026-10-20), and that scales/weights must be set on our own validation
data (#36407, 2026-11-24). v5a/v5b break both: edge-only missing minutes and the fast small
craft were shaped after viewing test windows, and the >= 398 Hz feature restriction followed
leaderboard probe correlations. The clean model replaces v5a as the report model.

## What the clean model may use
- The organisers' documentation (Info, Evaluation, Data pages; release README / DATA_DICTIONARY).
- The South African release and VTUAD-rebuilt v1.3.2 (declared in #35439).
- Physics stated before the run.
- Our own simulated held-out validation, by the rule below.
- Nothing from Test.csv (except the final, fixed per-window inference) and nothing from the leaderboard.

## Fixed a priori (not selected)
| Choice | Value | Source |
|---|---|---|
| Absolute-level features | dropped (`drop_abs`) | docs: "Absolute pressure calibration has not been independently verified"; release EDA: up to 20 dB between recorders at one site |
| VTUAD clips labelled background | dropped (`drop_bg_label`) | VTUAD registry |
| Missing minutes | as they occur in the release windows (`edge_only=False`), at most 3 missing, plus the v1 edge drop (p 0.15) | v1 design of 2026-10-18, before any test/simulation comparison |
| Mixing prior | v1 prior: P(no addition) 0.30, log10 r ~ U(-2.5, 0.5), P(two) 0.15 | set a priori; only checked against the organisers' published constant benchmark |
| Site weighting | each site equally likely | v1 design |
| LightGBM parameters | `src/params.py`, unchanged | a priori |

## Candidates (2 simulators x 2 feature sets)
- Simulator A (`c1a`): the above, no small-craft passages.
- Simulator B (`c1b`): A plus small-craft passages with probability 0.5 (`short_hf` mode, 1-4 min,
  high-pass 200-800 Hz, +4..+12 dB/decade). Source: the Data page says "The test includes references
  from smaller craft and larger ships", and VTUAD is mostly large vessels. Disclosed: these
  parameter values were first written after test windows had been viewed; here they are only
  used if the validation rule below selects them.
- Features: all bands (`all`) or bands >= 398 Hz (`hf`).
- Candidates: c1a, c1a_hf, c1b, c1b_hf.

## Selection rule
- Folds: the existing 10 folds (one held-out background site and one hull group per fold).
- Each candidate is trained on its own simulator's training rows and evaluated on the held-out
  rows of BOTH simulators A and B (cross-simulator validation).
- Score = the worse (higher) pooled RMSE of the two validation simulators.
- Choose the candidate with the lowest score. If the 95% bootstrap CIs (over folds) of the
  best two overlap, choose the one with fewer assumptions, in this order: c1a, c1a_hf, c1b, c1b_hf.
- The rule is applied once. No candidate is changed after seeing the result.

## Afterwards (reporting only, not selection)
- Final model trained on all rows of its simulator; one Test.csv prediction file written
  (whether to upload it is the user's decision; it does not feed back into any choice).
- Real-data evidence re-run with the clean model: map, held-out stability (seed, Richards Bay,
  recorder 7005, 2023+ period), activity rhythms, examples, ablations, SHAP.
