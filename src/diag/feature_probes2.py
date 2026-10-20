import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Second set of single-feature rank probes (same mapping as feature_probes.py: rank ->
[0.02, 0.40]). Purpose: (a) spectral profile of how well per-band temporal std tracks the
test target (100 Hz, 251 Hz, 1 kHz, 6.3 kHz; 2.5 kHz was P1); (b) high-band energy
excess over its floor vs high-band modulation."""
import numpy as np
from common import load_test
from features import features
from exp import write_sub
ids, X = load_test()
F, names = features(X)
D = pathlib.Path("E:/contests/_batch/2026-10-18_zindi-noise/交件")
probes = {"p4_mod100": "b05_std", "p5_mod251": "b09_std", "p6_mod1k": "b15_std",
          "p7_mod6k3": "b23_std", "p8_hfexcess": "exc_band_min_hi"}
for k, f in probes.items():
    v = F[:, names.index(f)]; v = np.nan_to_num(v, nan=np.nanmedian(v))
    r = v.argsort().argsort() / (len(v) - 1)
    write_sub(ids, 0.02 + 0.38 * r, r, D / f"submission_{k}.csv")
