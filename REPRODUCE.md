# REPRODUCE

## Hardware and OS used
- Laptop, Intel Core i7-13620H (10 cores / 16 threads), 31.6 GB RAM, Windows 11 Enterprise. CPU only: the RTX 4050 is not used.
- Python 3.12.10 in a fresh venv. Exact packages are in `requirements.lock` (numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, scipy 1.18.1, lightgbm 4.7.0, scikit-learn 1.9.1, soundfile 0.14.0, matplotlib 3.11.2).

## Inputs (not in git)
| Input | Where | Integrity |
|---|---|---|
| `South_African_Real_Acoustics.zip` (Zindi, challenge-only licence) | unzip to `E:/data/zindi_noise/sa/` | archive's own `SHA256SUMS.txt` |
| `Test.csv`, `sample_submission.csv` (Zindi) | `E:/contests/_batch/2026-10-18_zindi-noise/data/` | — |
| VTUAD-rebuilt v1.3.2, `vtuad_strict_wav_vessel.zip.part01-03` + `vtuad_strict_wav_background.zip` (Zenodo 10.5281/zenodo.23037895, CC BY 4.0) | `E:/data/vtuad_zenodo/` | part and archive hashes in the record's `SHA256SUMS.txt`; restored vessel zip SHA-256 `96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6` |

Restore the vessel archive by concatenating the parts in order, then extract with `python -I src/safe_extract.py <zip> E:/data/vtuad_zenodo/extracted <strict_interval_wav_SHA256SUMS.txt>`. The script rejects path traversal, writes only `.wav` members and verifies every clip hash (509 vessel + 16 background clips verified, 0 failures). Paths are set in `src/common.py`. Intermediate files go to `ZVN_CACHE` (default `E:/data/zindi_noise/cache`).

## Run
```bash
python -m venv venv && venv/Scripts/python -m pip install -r requirements.lock
bash run_all.sh venv/Scripts/python submission.csv          # add SKIP_CV=1 to skip the CV report
```
Steps: `build_sa_cache.py` → `wav_to_bands.py` → `make_dataset.py 200000 20261018 sim_train` → (`train_cv.py`) → `train_final.py` → `predict.py`.

## Seeds and determinism
- Global seed `20261018` (`src/common.py`). The simulator uses `numpy.random.default_rng(20261018)` and LightGBM uses `seed=20261018, deterministic=True, force_row_wise=True, num_threads=12`.
- Verified on 2026-10-18: the full pipeline was re-run in a new venv built from `requirements.lock`, writing to a separate cache folder. Both model files were byte-identical and the CSV SHA-256 was identical (`aa542d914c1aea3a2aa57262b8bb66e4424f99c4ab6b21b78d83e90f7d3510e6`).
- Nondeterminism: not observed. A different `num_threads` value or LightGBM version may change floating-point results.

## Cost (measured on the machine above)
| Step | Wall time |
|---|---|
| SA cache (1.7 M rows) | ~1 min |
| WAV → 2 s bands (525 clips, 3.7 GB) | ~2 min |
| Simulate 200k windows + features | ~1.5 min |
| Leave-one-site-out CV (10 folds + baselines) | ~6 min |
| Final training: share model / score model | 31 s / 17 s |
| Inference on 1,500 test windows | 0.3 s (peak Python-traced memory 27 MiB) |
| Full pipeline without CV | 454 s |

- Model size: `models/share_lgbm.txt` 5.4 MB, `models/score_lgbm.txt` 2.7 MB (LightGBM text format, 800 and 400 trees).
- Training peak memory was not instrumented. The arrays held are about 0.5 GB (200k × 225 features plus 200k × 375 raw cells, float32).

## Final candidates (checked 2026-11-24)
A fresh `git clone` of commit `a3378e2`, the venv built from `requirements.lock` (`pip freeze` identical to the lock), and a new empty cache folder (`ZVN_CACHE`). The full chain was run from the raw downloads: `build_sa_cache.py` → `wav_to_bands.py` → `exp.py build/final/predict`.

| Candidate | Simulated data | Expected submission SHA-256 | Model files |
|---|---|---|---|
| v5a | `exp.py build v3b` | `16c07077000cbde5bb25d4db75b22c55768a8f0b1c7a65cea9f85a6d2204c7a0` | byte-identical |
| v5b | `exp.py build v2a` | `e9fe541a135fd10c06aecfb0b6066cd384d4114b37f66665814f263f496ab394` | byte-identical |
| v9a | `exp.py build v9a` | `cfad820d633f3e8de12eacf6b5a5c4a95b07bf3769097c02d379cd677b2edb57` | byte-identical |

All three submission files and all six model files matched. Total time for the chain on the laptop: 707 s (v5a done at 471 s, including the two cache steps).
