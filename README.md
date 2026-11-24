# Underwater Vessel Noise Challenge: simulator + gradient boosting (Phase 1)

Goal: predict `share_added_vessel` for each 15-minute × 25-band window in Test.csv. The target is the fraction of window energy contributed by an added vessel-passage reference. The repo also predicts `score_added_vessel`, an evidence score.

## Approach
1. **Backgrounds** (`src/background.py`): 15-minute spans of real, unlabelled South African measurements from the 10 released sites. Row screening: `55 <= dur <= 65` s and all 25 bands finite and inside [20, 165] dB. At most 3 minutes may be missing, and real gaps are kept.
2. **Passage references** (`src/wav_to_bands.py`): 509 VTUAD-rebuilt v1.3.2 strict-interval vessel clips (ONC hydrophone, 32 kHz, 2 to 23 min, median 3 min). Each clip is converted with the organisers' reference recipe (`minute_band_power` in the starter notebook: 2 s Hann periodogram, band sums for `low <= f < high` with deci-decade edges `fc·10^±0.05`, linear units), but we keep 2 s resolution.
3. **Simulator** (`src/simulate.py`):
   - Time-stretch each reference by a factor in [0.5, 2] (log-uniform).
   - Change the relative acoustic channel: a random tilt of ±4 dB/decade, a smooth ±3 dB ripple, and high-frequency absorption of 0–12 dB at 8 kHz.
   - With probability 0.5, apply an extra approach/depart envelope.
   - Place the reference at a random offset with at least one overlapping minute, then average 30 × 2 s segments into each minute.
   - Mix in **linear energy** at a known ratio r over the observed cells.
   - Round to 0.1 dB and add a random ±6 dB global offset.
   - Labels: `share = r/(1+r)` (exactly the organisers' definition) and `flag = share > 0`.
   - The prior is fixed a priori: P(no addition) = 0.30, log10 r ~ U(-2.5, 0.5), P(two passages) = 0.15. With this prior a constant 0 scores RMSE 0.26 and a constant 0.1 scores 0.22, which brackets the organisers' published constant baseline of 0.246.
4. **Features** (`src/features.py`): 225 fixed per-window statistics: per-band level, spread, IQR and std over minutes; sorted minute totals; "excess over floor" energy estimators; low/high band co-modulation; spectral slope dynamics; rank-1 share; missing-minute counts.
5. **Models**: LightGBM cross-entropy regression for share, and a LightGBM binary classifier for score. Hyper-parameters are fixed (`src/params.py`) and were not tuned on any fold.

## Report model: `c1a` (clean)
The write-up's report model is `c1a`. It was chosen by a rule written and committed before any result (`reports/clean_prereg.md`): four candidates (with or without synthetic small craft, all bands or bands >= 398 Hz), cross-simulator validation with one site and one hull group held out per fold, lowest worst-case RMSE wins, ties go to fewer assumptions (`src/report/cv_cross.py`, result `reports/cv_cross_clean.json`). It uses nothing from Test.csv except fixed per-window inference and nothing from the leaderboard, following the organisers' rulings in discussions #35368 and #36407.

```bash
cd src && ../.venv/Scripts/python -I exp.py build c1a && ../.venv/Scripts/python -I exp.py build c1b
../.venv/Scripts/python -I report/cv_cross.py        # selection
cd .. && bash run_clean.sh c1a                        # model, map, held-out stability, rhythms, evidence, SHAP, baselines, ablations
.venv/Scripts/python -I src/report/site_map.py c1a    # Figure 1
```

## Earlier models (v1-v9a) and rules compliance
The models below were our leaderboard entries. They are kept for comparison only (write-up Appendix A). In short:
- Model predictions (v1–v9a): Test.csv only passes through fixed per-window transformations (`src/exp.py predict`).
- Diagnostics: Test.csv marginals and a few plotted test windows informed two simulator choices, edge-only missing minutes and the fast small craft. The small craft were added after we had seen test windows and the leaderboard's over-prediction. No numeric parameter was fitted to Test.csv statistics.
- Rank probes p1–p10 (`src/diag/feature_probes*.py`) rank all test windows. They are diagnostics, not part of the method, are used for aggregate correlations only (`src/report/lb_probes.py`), and are never selected for the private leaderboard.
- v6b was chosen by distance to five leaderboard aggregates. It scored worse and was abandoned.
- v9a (`bg_weight="volume"`) uses South African release data only. It was registered as a single variant before its test predictions were made.
- No AutoML, no paid services, open-source packages only (`requirements.lock`).
- External data: VTUAD-rebuilt v1.3.2, https://doi.org/10.5281/zenodo.23037895, CC BY 4.0. We used `vtuad_strict_wav_vessel.zip` (parts 01–03, restored SHA-256 `96564721…cf8ac6`) and `vtuad_strict_wav_background.zip` (SHA-256 `a64aefd2…41761`). Every WAV is verified against `strict_interval_wav_SHA256SUMS.txt` (`src/safe_extract.py`). Upstream: Ocean Networks Canada, Oceans 3.0.
- South African data is not in this repo (challenge-only licence). Paths are set in `src/common.py`.

## Results
- Report model c1a, leave-one-site-out on simulated windows with hull-grouped clips (`src/report/eval_loso.py`, `reports/report_loso_c1a.json`): RMSE 0.095 (95% CI 0.069–0.128); 2.5 kHz modulation baseline 0.169, received energy 0.216, constant 0.217.
- c1a was not uploaded to the leaderboard. Its test predictions (`reports/sub_c1a.csv`, not in the repo) are only used for a correlation check with v1.
- Earlier leaderboard entries: v5a public 0.7715 (constant baseline 0.7539); private-leaderboard selection v5a and v5b. v5a LOSO RMSE 0.151 (95% CI 0.136–0.164).
- Real-data evidence without labels:
  - map stability with held-out stations, recorders and periods (`src/report/holdout_map.py`);
  - activity rhythms (`src/report/rhythm.py`);
  - background adaptation check (`src/report/bg_adapt.py`);
  - declared windows and sample sizes (`src/report/window_index.py`).
- Phase 1 (v1): see `reports/cv_sim_train.json`.

## Reproduce the final candidates
```bash
cd src
PY=../venv/Scripts/python
for pair in "v3b v5a" "v2a v5b" "v9a v9a"; do set -- $pair
  $PY -I exp.py build $1 && $PY -I exp.py final $2 && $PY -I exp.py predict $2 submission_$2.csv
done
```
Run `build_sa_cache.py` and `wav_to_bands.py` first (see `REPRODUCE.md`). The expected SHA-256 values are in `REPRODUCE.md`.

Run: see `REPRODUCE.md`.

## Licence
Code: MIT (`LICENSE`). The licence covers the code only. The challenge data (South African measurements, Test.csv) is not included and stays under the challenge licence; VTUAD-rebuilt is CC BY 4.0.
