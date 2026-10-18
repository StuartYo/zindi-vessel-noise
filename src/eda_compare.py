import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Diagnostic only: marginal statistics of real SA 15-minute background windows vs Test.
Not used to set simulator parameters (rule: no calibration on test inputs)."""
import numpy as np
from common import load_test
from background import BackgroundBank
from features import features

bank = BackgroundBank()
rng = np.random.default_rng(0)
Xb, sid = bank.sample(5000, rng)
_, Xt = load_test()
fb, names = features(Xb); ft, _ = features(Xt)
for k in ["T_range", "T_max_med", "exc_tot_min", "exc_band_min", "T_med", "slope_med", "lo_hi_corr", "svd1_share"]:
    i = names.index(k)
    print(f"{k:14s} SA bg p10/50/90 = {np.nanpercentile(fb[:, i], [10, 50, 90]).round(3)}   Test = {np.nanpercentile(ft[:, i], [10, 50, 90]).round(3)}")
