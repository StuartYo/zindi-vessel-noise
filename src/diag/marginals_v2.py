import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Diagnostic only: compare simple per-window statistics of real SA background windows
(per site, no addition) with Test.csv marginals. Nothing here feeds a model or simulator
parameter; it is used to locate which simulator assumption is most unlike the test."""
import numpy as np, warnings
from common import load_test, N_MIN
from background import BackgroundBank
warnings.simplefilter("ignore")

def stats(X):
    L = 10 ** (X / 10); obs = np.isfinite(X).all(2)
    T = np.where(obs, 10*np.log10(np.nansum(L, 2)), np.nan)
    out = {}
    out["T_med"] = np.nanmedian(T, 1)
    out["T_range"] = np.nanmax(T, 1) - np.nanmin(T, 1)
    out["absdiff"] = np.nanmean(np.abs(np.diff(T, axis=1)), 1)
    bstd = np.nanstd(X, 1)
    out["bstd_med"] = np.median(bstd, 1)
    out["b19_std"] = bstd[:, 19]
    out["b5_std"] = bstd[:, 5]
    bmed = np.nanmedian(X, 1)
    out["lo_minus_hi"] = bmed[:, :8].mean(1) - bmed[:, 17:].mean(1)
    out["hf_rise"] = bmed[:, 24] - bmed[:, 15]
    out["n_miss"] = (~obs).sum(1).astype(float)
    return out

q = [10, 50, 90]
ids, Xt = load_test()
st = stats(Xt)
bank = BackgroundBank()
rng = np.random.default_rng(1)
rows = []
print("stat".ljust(12), "TEST".ljust(22), *[f"site{s}".ljust(22) for s in bank.sites])
per = {}
for s in bank.sites:
    B, _ = bank.sample(4000, rng, sites=[s]); per[s] = stats(B)
for k in st:
    line = [k.ljust(12), str(np.round(np.nanpercentile(st[k], q), 1)).ljust(22)]
    for s in bank.sites:
        line.append(str(np.round(np.nanpercentile(per[s][k], q), 1)).ljust(22))
    print(*line)
