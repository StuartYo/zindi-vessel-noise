"""Shared constants and paths for the Zindi underwater vessel noise pipeline."""
import os
from pathlib import Path
import numpy as np

DATA_ROOT = Path("E:/data/zindi_noise")
SA_DIR = DATA_ROOT / "sa" / "acoustics"
CACHE = Path(os.environ.get("ZVN_CACHE", str(DATA_ROOT / "cache")))
CONTEST = Path("E:/contests/_batch/2026-10-18_zindi-noise")
TEST_CSV = CONTEST / "data" / "Test.csv"
SAMPLE_CSV = CONTEST / "data" / "sample_submission.csv"
VTUAD_DIR = Path("E:/data/vtuad_zenodo/extracted")

# 25 deci-decade (base-10 third-octave) band centres, 31.6 Hz .. 7943.3 Hz
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
BAND_LABELS = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5",
               "199.5", "251.2", "316.2", "398.1", "501.2", "631", "794.3", "1000",
               "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1",
               "5011.9", "6309.6", "7943.3"]
SA_COLS = [f"TOL_{b}" for b in BAND_LABELS]
TEST_COLS = [f"m{m:02d}_TOL_{b}" for m in range(1, 16) for b in BAND_LABELS]
N_MIN, N_BAND = 15, 25
SEED = 20261018


def db_to_lin(x):
    return np.power(10.0, np.asarray(x, dtype=np.float64) / 10.0)


def lin_to_db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def load_test():
    import pandas as pd
    test = pd.read_csv(TEST_CSV, dtype={"ID": str})
    assert test.columns[1:].tolist() == TEST_COLS
    X = test[TEST_COLS].to_numpy(np.float32).reshape(-1, N_MIN, N_BAND)
    return test["ID"].to_numpy(), X
