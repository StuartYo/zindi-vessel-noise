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

## Rules compliance
- Model predictions: Test.csv only passes through fixed per-window transformations (`src/exp.py predict`).
- Diagnostics (disclosed in the write-up, Section 1): Test.csv marginals and a few plotted test windows informed two simulator choices (edge-only missing minutes; fast high-frequency small craft). No numeric parameter was fitted to Test.csv statistics.
- Leaderboard: only aggregate public scores were used (`src/report/lb_probes.py`). The rank-based probe files (`src/diag/feature_probes*.py`) rank all test windows, so they are diagnostics and are not selected for the private leaderboard.
- No AutoML, no paid services, open-source packages only (`requirements.lock`).
- External data: VTUAD-rebuilt v1.3.2, https://doi.org/10.5281/zenodo.23037895, CC BY 4.0. We used `vtuad_strict_wav_vessel.zip` (parts 01–03, restored SHA-256 `96564721…cf8ac6`) and `vtuad_strict_wav_background.zip` (SHA-256 `a64aefd2…41761`). Every WAV is verified against `strict_interval_wav_SHA256SUMS.txt` (`src/safe_extract.py`). Upstream: Ocean Networks Canada, Oceans 3.0.
- South African data is not in this repo (challenge-only licence). Paths are set in `src/common.py`.

## Results (Phase 1)
See `reports/cv_sim_train.json` and the contest folder notes. Leave-one-site-out RMSE on simulated windows: model 0.100 (95% block-bootstrap CI 0.072–0.134), constant 0.216, received-energy baseline 0.216, calibrated excess-over-floor 0.205.

Run: see `REPRODUCE.md`.
