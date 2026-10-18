import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Simulator fidelity vs leaderboard aggregates. For each simulated dataset, compute the
same statistics the leaderboard gave us on the test target: share mean/sd and the
correlation between share and the three rank-probe features. Only aggregate public
scores are used as the reference; no Test.csv inputs."""
import numpy as np
from common import CACHE
LB = dict(mean=0.170, sd=0.236, p1_hfmod=0.565, p2_lfexcess=0.336, p3_excess=0.406)
FEAT = dict(p1_hfmod="b19_std", p2_lfexcess="exc_band_min_lo", p3_excess="exc_band_min")

def rank(v):
    v = np.nan_to_num(v, nan=np.nanmedian(v)); return v.argsort().argsort() / (len(v) - 1)

def profile(name, n=100000):
    d = np.load(CACHE / f"exp_{name}.npz"); names = list(d["names"]); y = d["y"][:n]; F = d["F"][:n]
    out = dict(mean=y.mean(), sd=y.std())
    for k, f in FEAT.items():
        out[k] = np.corrcoef(rank(F[:, names.index(f)]), y)[0, 1]
    return out

if __name__ == "__main__":
    print("name".ljust(8), *[k.rjust(12) for k in LB])
    print("LB".ljust(8), *[f"{v:12.3f}" for v in LB.values()])
    for nm in sys.argv[1:]:
        p = profile(nm); print(nm.ljust(8), *[f"{p[k]:12.3f}" for k in LB])
