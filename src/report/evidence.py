import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 4: acoustic evidence that predictions line up with observed band signals.

1. Aggregate (all real SA windows): group windows by predicted-share quintile; for each
   window take the loudest minute and its per-band excess over the window's band median
   ("event spectrum"); average per group. Same on simulated windows grouped by TRUE
   share, for comparison. Also the per-band temporal std by group.
2. Examples (for the private write-up only; challenge data is not published): per site the
   top-2, a median and the lowest predicted window, plus 'loud but low prediction' windows
   (largest level range among the bottom half of predictions) as interference / failure
   candidates. Heatmaps of dB minus per-band window median.
Outputs: reports/report_evidence_<cfg>.json, reports/fig_event_spectrum_<cfg>.png,
         reports/private_examples_<cfg>.png (do not publish).
Usage: python -I src/report/evidence.py v5a"""
import json, numpy as np, pandas as pd, matplotlib, warnings
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import CACHE, BAND_LABELS
from exp import cfg_of, ROOT
warnings.simplefilter("ignore")
name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
cfg = cfg_of(name)
M = pd.read_parquet(CACHE / f"sa_windows_{name}.parquet"); X = np.load(CACHE / "sa_windows_X.npy")
from report.restart import restart_flags
keep = ~restart_flags(M)                      # restart windows excluded (Section 8 rule)
M = M[keep].reset_index(drop=True); X = X[keep]
d = np.load(CACHE / f"exp_{cfg.get('data', name)}.npz"); Xs = d["X"].reshape(-1, 15, 25)[:60000]; ys = d["y"][:60000]


def event_spectrum(X, bands=slice(0, 25)):
    """Per-band excess over the window band median at the loudest minute, where
    'loudest' is judged on the given bands (all bands by default)."""
    L = np.power(10.0, X / 10); T = np.nansum(L[:, :, bands], 2); T[~np.isfinite(X).all(2)] = -1
    pk = T.argmax(1)
    return X[np.arange(len(X)), pk] - np.nanmedian(X, 1)


ES, ESs = event_spectrum(X), event_spectrum(Xs)
ESh, EShs = event_spectrum(X, slice(11, 25)), event_spectrum(Xs, slice(11, 25))
STD, STDs = np.nanstd(X, 1), np.nanstd(Xs, 1)
q = pd.qcut(M.pred_share.rank(method="first"), 5, labels=False).to_numpy()
sbins = np.digitize(ys, [1e-9, 0.02, 0.1, 0.3])
res = {"n_real_windows": int(len(M)), "restart_excluded": True, "real_by_pred_quintile": {}, "sim_by_true_share": {}}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for k in range(5):
    m = q == k
    res["real_by_pred_quintile"][k] = dict(pred_range=[float(M.pred_share[m].min()), float(M.pred_share[m].max())], n=int(m.sum()),
                                           event_spectrum=np.nanmean(ES[m], 0).round(2).tolist(),
                                           event_spectrum_hfpeak=np.nanmean(ESh[m], 0).round(2).tolist(),
                                           band_std=np.nanmean(STD[m], 0).round(2).tolist())
    ax[0].plot(np.nanmean(ES[m], 0), label=f"Q{k+1}: pred {M.pred_share[m].min():.3f}-{M.pred_share[m].max():.3f}")
labs = ["0", "0-0.02", "0.02-0.1", "0.1-0.3", ">0.3"]
for k in range(5):
    m = sbins == k
    res["sim_by_true_share"][labs[k]] = dict(n=int(m.sum()), event_spectrum=np.nanmean(ESs[m], 0).round(2).tolist(),
                                           event_spectrum_hfpeak=np.nanmean(EShs[m], 0).round(2).tolist(),
                                           band_std=np.nanmean(STDs[m], 0).round(2).tolist())
    ax[1].plot(np.nanmean(ESs[m], 0), label=f"true share {labs[k]}")
for a, t in zip(ax, ["Real SA windows, by predicted share (quintiles)", "Simulated windows, by true share"]):
    a.set_xticks(range(0, 25, 3)); a.set_xticklabels(BAND_LABELS[::3], fontsize=7); a.set_xlabel("band centre (Hz)")
    a.set_title(t, fontsize=9); a.legend(fontsize=7); a.axhline(0, color="k", lw=.5)
ax[0].set_ylabel("loudest minute minus band median (dB)")
plt.tight_layout(); plt.savefig(ROOT / "reports" / f"fig_event_spectrum_{name}.png", dpi=110); plt.close()

# examples (private)
picks = []
for s, g in M.groupby("site"):
    o = g.sort_values("pred_share")
    picks += [("top", o.index[-1]), ("top", o.index[-2]), ("median", o.index[len(o) // 2]), ("lowest", o.index[0])]
lowhalf = M[M.pred_share < M.pred_share.median()]
rngT = np.nanmax(np.log10(np.nansum(10 ** (X / 10), 2) + 1e-30), 1) - np.nanmin(np.log10(np.nansum(10 ** (X / 10), 2) + 1e-30), 1)
cand = lowhalf.assign(rng=rngT[lowhalf.index]).sort_values("rng").index[-8:]
picks += [("loud-low", i) for i in cand]
n = len(picks); cols = 8; rows = int(np.ceil(n / cols))
fig, ax = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.2))
for a, (tag, i) in zip(ax.ravel(), picks):
    Z = X[i] - np.nanmedian(X[i], 0, keepdims=True)
    a.imshow(Z.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
    a.set_title(f"{tag} s{M.site[i]} p={M.pred_share[i]:.3f}", fontsize=7); a.set_xticks([]); a.set_yticks([])
for a in ax.ravel()[n:]:
    a.axis("off")
plt.tight_layout(); plt.savefig(ROOT / "reports" / f"private_examples_{name}.png", dpi=90); plt.close()
res["examples"] = [dict(tag=t, site=int(M.site[i]), t0=str(M.t0[i]), pred=float(M.pred_share[i])) for t, i in picks]
(ROOT / "reports" / f"report_evidence_{name}.json").write_text(json.dumps(res, indent=1))
print("ok", len(picks), "examples")
