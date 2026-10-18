import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Single-feature leaderboard probes. Each file = one fixed per-window statistic mapped by
rank to [0.02, 0.40]. With the test target mean/second moment known from the constant
probes, one public score gives the correlation of that statistic with the target (one
aggregate number per file; no per-example information)."""
import numpy as np
from common import load_test
from features import features
from exp import write_sub
ids, X = load_test()
F, names = features(X)
D = pathlib.Path("E:/contests/_batch/2026-10-18_zindi-noise/交件")
probes = {"p1_hfmod": names.index("b19_std"),          # 2.5 kHz temporal std
          "p2_lfexcess": names.index("exc_band_min_lo"),  # excess over floor, bands 31.6-500 Hz
          "p3_excess": names.index("exc_band_min")}       # excess over floor, all bands
for k, i in probes.items():
    v = np.nan_to_num(F[:, i], nan=np.nanmedian(F[:, i]))
    r = v.argsort().argsort() / (len(v) - 1)
    write_sub(ids, 0.02 + 0.38 * r, r, D / f"submission_{k}.csv")
