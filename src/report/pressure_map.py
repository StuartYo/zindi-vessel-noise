import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 6: relative acoustic activity map on the REAL South African release.

Input: CACHE/sa_windows_<cfg>.parquet (sa_infer.py). The value mapped is the model's
predicted share of window energy from a vessel-passage-like component. Without
calibration this is RELATIVE acoustic activity, not pressure and not vessel counts.
Time axis: export clock (timezone not verified), so hours are "export-clock hours".
Uncertainty: 95% bootstrap over calendar days (windows on the same day are correlated).
Also reports how far the map simply follows loudness (Spearman with received energy,
low-band energy, 2.5 kHz modulation) per site, and recorder effects within a site.
Outputs: reports/report_pressure_<cfg>.json, reports/fig_pressure_hour_<cfg>.png,
reports/fig_pressure_month_<cfg>.png (aggregates only, no raw data).
Usage: python -I src/report/pressure_map.py v5a"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import CACHE
from exp import ROOT

name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
M = pd.read_parquet(CACHE / f"sa_windows_{name}.parquet")
M["t0"] = pd.to_datetime(M["t0"]); M["hour"] = M.t0.dt.hour; M["month"] = M.t0.dt.month
M["day"] = M.t0.dt.floor("D"); M["active"] = (M.pred_share > 0.05).astype(float)
# Restart windows: start within 15 min after a recording gap of >= 60 min on the same
# recorder (recorder/file restart transients; Section 6 failure case). Rule fixed a priori,
# applied to every site; the map is reported with them excluded.
raw = pd.read_parquet(CACHE / "sa25.parquet", columns=["recorder", "t"])
restart = {}
for rec, g in raw.groupby("recorder"):
    t = g.t.sort_values()
    restart[rec] = t[t.diff() >= pd.Timedelta(minutes=60)].to_numpy()
def _is_restart(r):
    st = restart.get(r.recorder)
    if st is None or not len(st):
        return False
    j = np.searchsorted(st, np.datetime64(r.t0), side="right") - 1
    return j >= 0 and (np.datetime64(r.t0) - st[j]) < np.timedelta64(15, "m")
M["restart"] = [_is_restart(r) for r in M[["recorder", "t0"]].itertuples(index=False)]
print("restart windows", int(M.restart.sum()), "active rate restart / other",
      round(M.active[M.restart].mean(), 3), round(M.active[~M.restart].mean(), 3))
ALL = M; M = M[~M.restart].copy()
rng = np.random.default_rng(0)
NAMES = {1: "Richards Bay", 2: "Durban", 3: "Cape Recife", 4: "Bird Island", 5: "St Croix Island",
         6: "Riy Banks", 7: "St Francis", 9: "Fish Hoek", 10: "Sea Point", 13: "Saldanha Bay"}


def day_boot(df, col, stat=np.median, B=300):
    """Point estimate + 95% CI, resampling calendar days."""
    days = df.groupby("day")[col].apply(np.asarray)
    if len(days) < 3:
        return float(stat(df[col])), None, None
    arrs = days.to_list(); est = float(stat(df[col]))
    bs = [stat(np.concatenate([arrs[i] for i in rng.integers(len(arrs), size=len(arrs))])) for _ in range(B)]
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


out = {"cfg": name, "n_windows": int(len(ALL)), "n_restart_excluded": int(ALL.restart.sum()),
       "active_rate_restart": float(ALL.active[ALL.restart].mean()), "active_rate_other": float(M.active.mean()), "sites": {}}
for s, g in M.groupby("site"):
    e, lo, hi = day_boot(g, "pred_share")
    a, alo, ahi = day_boot(g, "active", np.mean)
    rec = g.groupby("recorder").pred_share.agg(["size", "median", lambda v: v.quantile(.9)]).round(4)
    rec.columns = ["n", "median", "p90"]
    out["sites"][int(s)] = dict(
        name=NAMES.get(int(s), str(s)), n=int(len(g)), n_days=int(g.day.nunique()),
        first=str(g.t0.min())[:10], last=str(g.t0.max())[:10],
        median_share=[e, lo, hi], frac_active_gt005=[a, alo, ahi],
        spearman_with={k: float(spearmanr(g.pred_share, g[k]).statistic) for k in ["total_db", "lf_db", "hf_mod"]},
        recorders=rec.reset_index().to_dict(orient="records"))
    print(s, NAMES.get(int(s)), len(g), "median", round(e, 4), (lo, hi), "active", round(a, 3),
          {k: round(v, 2) for k, v in out["sites"][int(s)]["spearman_with"].items()}, flush=True)

for key, col, lab in [("hour", "hour", "export-clock hour"), ("month", "month", "month")]:
    tab = M.groupby(["site", col]).active.mean().unstack(col)
    cnt = M.groupby(["site", col]).size().unstack(col)
    tab = tab.where(cnt >= 30)                       # hide cells with < 30 windows
    out[f"by_{key}"] = {int(s): {int(c): (None if np.isnan(v) else round(float(v), 4)) for c, v in r.items()} for s, r in tab.iterrows()}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(tab.to_numpy(), aspect="auto", cmap="viridis", vmin=0)
    ax.set_yticks(range(len(tab.index))); ax.set_yticklabels([NAMES.get(int(s), s) for s in tab.index], fontsize=8)
    ax.set_xticks(range(len(tab.columns))); ax.set_xticklabels(tab.columns, fontsize=7); ax.set_xlabel(lab)
    fig.colorbar(im, label="fraction of windows with predicted share > 0.05")
    ax.set_title(f"Relative acoustic activity ({name}); blank = fewer than 30 windows")
    plt.tight_layout(); plt.savefig(ROOT / "reports" / f"fig_pressure_{key}_{name}.png", dpi=110); plt.close()
(ROOT / "reports" / f"report_pressure_{name}.json").write_text(json.dumps(out, indent=1, default=str))
