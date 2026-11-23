import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Background adaptation check for v9a (report section 5.5). South African release only.

Question: do the simulator's no-addition windows look like the real release at high
frequency? v1-v8 draw one site in ten with equal probability, while 64% of the release's
candidate windows are Richards Bay, the busiest and most high-band-modulated site. v9a
draws sites in proportion to the release's own volume.
Compares, for real windows (sa_infer.py, all 103,145) and the no-addition windows of the
v3b (v5a's data) and v9a simulated sets:
  - 2.5 kHz temporal std (dB), and the mean temporal std over bands >= 398 Hz;
  - site composition.
Then compares v5a and v9a predictions on the same real windows (no labels: only how
far the outputs move). Nothing here reads Test.csv or any leaderboard number.
Output: reports/report_bg_adapt.json
Usage: python -I src/report/bg_adapt.py"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from common import CACHE
from features import features
from exp import cfg_of, keep_feature, ROOT
from report.restart import restart_flags

Xr = np.load(CACHE / "sa_windows_X.npy"); M = pd.read_parquet(CACHE / "sa_windows_v5a.parquet")
Fr, names = features(Xr)
hf_std_cols = [names.index(f"b{b:02d}_std") for b in range(11, 25)]
i19 = names.index("b19_std")


def desc(v):
    v = v[np.isfinite(v)]
    return dict(n=int(len(v)), p10=float(np.percentile(v, 10)), median=float(np.median(v)),
                p90=float(np.percentile(v, 90)), frac_below_1db=float((v < 1).mean()))


out = {"real": {"b19_std": desc(Fr[:, i19]), "hf_mean_std": desc(Fr[:, hf_std_cols].mean(1)),
                "site_share": {int(k): round(float(v), 4) for k, v in M.site.value_counts(normalize=True).sort_index().items()}}}
for data in ["v3b", "v9a"]:
    d = np.load(CACHE / f"exp_{data}.npz"); nm = list(d["names"]); F = d["F"]; z = d["y"] == 0
    out[f"sim_{data}_no_addition"] = {
        "b19_std": desc(F[z, nm.index("b19_std")]),
        "hf_mean_std": desc(F[z][:, [nm.index(f"b{b:02d}_std") for b in range(11, 25)]].mean(1)),
        "site_share": {int(k): round(float(v), 4) for k, v in pd.Series(d["site"][z]).value_counts(normalize=True).sort_index().items()},
        "share_mean_all": float(d["y"].mean()), "share_zero_frac": float(z.mean())}

preds = {}
for cfg_name in ["v5a", "v9a"]:
    cfg = cfg_of(cfg_name); cols = [j for j, k in enumerate(names) if keep_feature(cfg, k)]
    reg = lgb.Booster(model_file=str(ROOT / "models" / cfg_name / "share_lgbm.txt"))
    preds[cfg_name] = np.clip(reg.predict(Fr[:, cols]), 0, 1)
keep = ~restart_flags(M)
cmp = {}
for k, p in preds.items():
    cmp[k] = dict(mean=float(p[keep].mean()), frac_active=float((p[keep] > 0.05).mean()),
                  by_site_frac_active={int(s): round(float((p[keep & (M.site.to_numpy() == s)] > 0.05).mean()), 4) for s in sorted(M.site.unique())})
from scipy.stats import spearmanr, pearsonr
cmp["pearson_v5a_v9a"] = float(pearsonr(preds["v5a"][keep], preds["v9a"][keep]).statistic)
cmp["spearman_v5a_v9a"] = float(spearmanr(preds["v5a"][keep], preds["v9a"][keep]).statistic)
out["real_window_predictions"] = cmp
(ROOT / "reports" / "report_bg_adapt.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
