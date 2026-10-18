# EDA summary (South African backgrounds and Test.csv)

Raw numbers: `reports/eda_raw.txt`, `reports/eda_compare.txt` (regenerate with `src/eda.py`, `src/eda_compare.py`).

## South African release (unlabelled)
- 1,715,779 rows, 10 sites, 17 site-recorder combinations. 97.9 % of rows have `dur == 60` s, 99.0 % have `dur >= 55` s.
- The 25 common bands (31.6 Hz to 7943.3 Hz) are finite in 100 % of rows for every recorder. Bands outside that range differ between recorders and are not used.
- Values range from -156.5 to 174.2 dB, which includes sentinel or out-of-range export values. Our background sampler keeps rows with all 25 bands inside [20, 165] dB.
- Absolute levels differ strongly between recorders. Median window total ranges from 80.8 dB (site 13, ST300) to 111.7 dB (site 4, 6509), and Richards Bay jumps about 20 dB between recorder 201383949 and recorders 5708/7005. We treat absolute level as uncalibrated: the simulator adds a random global offset of up to ±6 dB per window, and the target is invariant to it.
- Spectral shapes differ too. Sites 3, 4 and 6 rise at high frequency (above 2 kHz), probably from the recorder noise floor or snapping shrimp. Sites 1, 10 and 13 fall monotonically.
- Duty cycles: sites 3 and 6 record about 13 of every 61 minutes; site 7 (SM2M) is mostly 6-minute runs with 16-minute gaps; the Fish Hoek recorder ST300_201650217 records about 5 of every 11 minutes. A 15-minute window is accepted only if no more than 3 minutes are missing, so that Fish Hoek recorder drops out completely and site 7 contributes 13,485 candidate windows.
- Timestamps are export clocks (timezone unverified). Steps are 60 s in 95.7 % of rows; the other steps are 2–60 s jitter and duty-cycle gaps.

## Test.csv (marginals only, used as a diagnostic, never as labels or for fitting)
- 1,500 windows × 15 minutes × 25 bands. 3.26 % of cells are missing.
- Missing values always cover a whole minute (all 25 bands). There are no isolated missing cells and no band is missing for a whole window.
- Missing minute by position: minute 1 is missing in 41.6 % of windows, minute 15 in 6.7 %, every other position in ≤ 0.3 %. 48.3 % of windows have at least one missing minute, and none has more than 3.
- All values are multiples of 0.1 dB. The range is 29.3 to 152.9 dB.
- Within-window range of minute totals: p10/p50/p90 = 4.8 / 12.5 / 21.5 dB. For simulated-free SA background windows it is 1.9 / 7.6 / 29.2 dB. Test windows are more time-variable at the median, which fits added passages, but the SA tail is heavier: windows that span gaps and duty-cycled sites have level jumps.
- Low/high-band correlation and rank-1 share are higher in Test (medians 0.75 vs 0.44 and 0.86 vs 0.75). That fits broadband co-varying additions.

## Rule-driven decisions
- We did not tune any simulator parameter to these Test marginals. The comparison is reported so a reviewer can judge simulator fidelity.
- The missing-minute pattern in training comes from real SA gaps, plus a generic augmentation that drops one edge minute with probability 0.15. It does not copy the Test position frequencies.
