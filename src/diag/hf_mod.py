import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Diagnostic only: per-band temporal std; test vs sim by share bin."""
import numpy as np, warnings
from common import load_test, CACHE
warnings.simplefilter("ignore")
ids, Xt = load_test()
d = np.load(CACHE / "sim_train.npz")
Xs = d["X"].reshape(-1, 15, 25)[:60000]; y = d["y"][:60000]
def bstd(X): return np.nanstd(X, 1)
St, Ss = bstd(Xt), bstd(Xs)
print("frac test b19_std <0.5/<1/<2:", [(St[:, 19] < t).mean().round(3) for t in (0.5, 1, 2)])
print("frac sim  b19_std <0.5/<1/<2:", [(Ss[:, 19] < t).mean().round(3) for t in (0.5, 1, 2)])
print("hist test b19_std:", np.histogram(St[:, 19], bins=[0, .5, 1, 2, 3, 4, 6, 8, 10, 15, 30])[0])
bins = [0, 1e-9, .01, .05, .1, .2, .4, .6, .8, 1.01]
print("band  test-p50  | sim p50 by share bin", bins)
for b in [0, 5, 10, 15, 19, 22, 24]:
    row = [np.round(np.median(Ss[(y >= lo) & (y < hi), b]), 1) for lo, hi in zip(bins[:-1], bins[1:])]
    print(b, np.round(np.median(St[:, b]), 1), row)
# minimum over bands of std: test vs sim zeros (is there ANY quiet band?)
print("min-over-bands std test p10/50/90", np.percentile(St.min(1), [10, 50, 90]).round(2))
print("min-over-bands std sim0 p10/50/90", np.percentile(Ss[y == 0].min(1), [10, 50, 90]).round(2))
# which band has the largest std per window (test vs sim nonzero)
print("argmax-band hist test", np.bincount(St.argmax(1), minlength=25))
print("argmax-band hist sim>0.1", np.bincount(Ss[y > .1].argmax(1), minlength=25))
print("argmax-band hist sim0", np.bincount(Ss[y == 0].argmax(1), minlength=25))
