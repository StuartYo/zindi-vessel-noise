import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Diagnostic only: deviation-from-band-median heatmaps, random Test windows vs simulated
windows with share 0.10-0.25 (v3a). Output: reports/diag_heatmaps.png"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import load_test, CACHE
ids, Xt = load_test()
d = np.load(CACHE / "exp_v3a.npz"); Xs = d["X"].reshape(-1, 15, 25); y = d["y"]
rng = np.random.default_rng(3)
ti = rng.choice(len(Xt), 8, replace=False)
si = rng.choice(np.where((y > .10) & (y < .25))[0], 4, replace=False)
zi = rng.choice(np.where(y == 0)[0], 4, replace=False)
fig, ax = plt.subplots(2, 8, figsize=(20, 6))
def show(a, X, title):
    Z = X - np.nanmedian(X, 0, keepdims=True)
    a.imshow(Z.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
    a.set_title(title, fontsize=8); a.set_xticks([]); a.set_yticks([0, 12, 24]); a.set_yticklabels(["32", "500", "8k"], fontsize=7)
for k, i in enumerate(ti): show(ax[0, k], Xt[i], f"TEST {ids[i]}")
for k, i in enumerate(si): show(ax[1, k], Xs[i], f"SIM share={y[i]:.2f}")
for k, i in enumerate(zi): show(ax[1, 4 + k], Xs[i], "SIM share=0")
fig.suptitle("dB minus per-band window median (x: minute, y: band)")
plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parents[2] / "reports" / "diag_heatmaps.png", dpi=80)
