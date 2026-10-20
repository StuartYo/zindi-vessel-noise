import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Run the report model over the REAL South African release (unlabelled).

Windows: per recorder, non-overlapping 15-minute windows on the 1-minute slot grid, same
row screening and edge-only gap rule as the simulator's background bank (<= 3 missing
minutes, only at the window edges). Each window keeps site, recorder and start time.
Outputs (cache, not git: derived from challenge-only data):
  CACHE/sa_windows_<cfg>.parquet  one row per window: site, recorder, t0, n_obs,
      pred_share, pred_score, and simple acoustic baselines.
  CACHE/sa_windows_X.npy          the (n,15,25) dB windows (for heatmaps).
Usage: python -I src/report/sa_infer.py v5a"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
from common import CACHE, SA_COLS, N_MIN
from features import features
from exp import cfg_of, keep_feature, ROOT
warnings.simplefilter("ignore")
cfg_name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
cfg = cfg_of(cfg_name)

df = pd.read_parquet(CACHE / "sa25.parquet")
Xs, meta = [], []
for (sid, rec), d in df.groupby(["site_id", "recorder"], sort=True):
    d = d.sort_values("t")
    X = d[SA_COLS].to_numpy(np.float32)
    ok = ((d.dur >= 55) & (d.dur <= 65)).to_numpy() & np.isfinite(X).all(1) & (X >= 20).all(1) & (X <= 165).all(1)
    d = d[ok]; X = X[ok]
    if len(d) < 12:
        continue
    t = d.t.to_numpy()
    slot = np.round((d.t - d.t.iloc[0]).dt.total_seconds().to_numpy() / 60).astype(np.int64)
    keep = np.r_[True, np.diff(slot) > 0]; slot, X, t = slot[keep], X[keep], t[keep]
    end = np.searchsorted(slot, slot + N_MIN); cnt = end - np.arange(len(slot))
    contig = (slot[np.maximum(end - 1, 0)] - slot) == (cnt - 1)
    i, last_end_slot = 0, -10**9
    while i < len(slot):
        if slot[i] >= last_end_slot and cnt[i] >= N_MIN - 3 and contig[i]:
            W = np.full((N_MIN, 25), np.nan, np.float32)
            W[slot[i:end[i]] - slot[i]] = X[i:end[i]]
            Xs.append(W); meta.append((int(sid), rec, t[i], int(cnt[i])))
            last_end_slot = slot[i] + N_MIN; i = end[i]
        else:
            i += 1
X = np.stack(Xs)
M = pd.DataFrame(meta, columns=["site", "recorder", "t0", "n_obs"])
F, names = features(X)
cols = [j for j, k in enumerate(names) if keep_feature(cfg, k)]
mdir = ROOT / "models" / cfg_name
reg = lgb.Booster(model_file=str(mdir / "share_lgbm.txt")); clf = lgb.Booster(model_file=str(mdir / "score_lgbm.txt"))
M["pred_share"] = np.clip(reg.predict(F[:, cols]), 0, 1)
M["pred_score"] = np.clip(clf.predict(F[:, cols]), 0, 1)
ix = {k: names.index(k) for k in ["T_med", "b19_std", "exc_band_min", "exc_band_min_lo"]}
L = np.power(10.0, X / 10.0)
M["total_db"] = F[:, ix["T_med"]]                                         # received total energy
M["lf_db"] = 10 * np.log10(np.nanmean(np.nansum(L[:, :, :13], 2), 1))     # 31.6-500 Hz energy
M["hf_mod"] = F[:, ix["b19_std"]]
M["excess"] = F[:, ix["exc_band_min"]]
M.to_parquet(CACHE / f"sa_windows_{cfg_name}.parquet")
np.save(CACHE / "sa_windows_X.npy", X)
print(len(M), "windows")
print(M.groupby("site").agg(n=("pred_share", "size"), share_med=("pred_share", "median"),
                            share_p90=("pred_share", lambda s: s.quantile(.9))).round(3).to_string())
