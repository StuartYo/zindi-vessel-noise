import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Third set of rank probes (same mapping as feature_probes.py): the two 'simple acoustic
baselines' the write-up criteria name, measured on the scored target:
  p9_received  - received total energy (median minute total over all bands, dB)
  p10_lowband  - low-band energy level (mean 31.6-500 Hz energy, dB)"""
import numpy as np
from common import load_test
from features import features
from exp import write_sub
ids, X = load_test()
F, names = features(X)
L = np.power(10.0, X.astype(np.float64) / 10)
lf = 10 * np.log10(np.nanmean(np.nansum(L[:, :, :13], 2), 1))
D = pathlib.Path("E:/contests/_batch/2026-10-18_zindi-noise/交件")
for k, v in {"p9_received": F[:, names.index("T_med")], "p10_lowband": lf}.items():
    v = np.nan_to_num(v, nan=np.nanmedian(v)); r = v.argsort().argsort() / (len(v) - 1)
    write_sub(ids, 0.02 + 0.38 * r, r, D / f"submission_{k}.csv")
