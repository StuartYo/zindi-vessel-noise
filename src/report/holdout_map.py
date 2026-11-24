import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 8a: is the real-data activity map stable when South African stations,
recorders or periods are held out of the simulator? South African release only.

Each held-out model is v5a in every respect except that some backgrounds never enter
the simulator (exp.py configs ho_*). It is then run over ALL real windows (sa_infer.py
windows; restart windows removed as in the map). Comparisons with v5a:
  - per-window Spearman correlation (all windows, and the held-out windows alone);
  - map cells: site x export-clock hour and site x month, fraction of windows with
    predicted share > 0.05, cells with >= 30 windows; Pearson correlation of cells;
  - site ranking: Spearman correlation of the 10 site-level active fractions;
  - the held-out windows' active fraction under v5a and under the held-out model.
ho_seed changes only the simulation seed: it is the noise floor for all of the above.
95% CIs: bootstrap over (site, calendar day) clusters, 300 draws.
Output: reports/report_holdout_map.json
Usage: python -I src/report/holdout_map.py [BASE]   (BASE default v5a; held-out models are
ho_* for v5a and BASE_ho_* otherwise; output report_holdout_map[_BASE].json)"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from common import CACHE
from features import features
from exp import cfg_of, keep_feature, ROOT
from report.restart import restart_flags

M = pd.read_parquet(CACHE / "sa_windows_v5a.parquet"); X = np.load(CACHE / "sa_windows_X.npy")
keep = ~restart_flags(M); M = M[keep].reset_index(drop=True); X = X[keep]
M["t0"] = pd.to_datetime(M.t0)
F, names = features(X)
BASE = sys.argv[1] if len(sys.argv) > 1 else "v5a"
PRE = "ho_" if BASE == "v5a" else f"{BASE}_ho_"
HELD = {PRE + "seed": np.zeros(len(M), bool), PRE + "site1": (M.site == 1).to_numpy(),
        PRE + "rec7005": (M.recorder == "7005_Richards_Bay_7005.1.24000").to_numpy(),
        PRE + "2023": (M.t0 >= pd.Timestamp("2023-01-01")).to_numpy()}
P = {}
for name in [BASE, *HELD]:
    cfg = cfg_of(name); cols = [j for j, k in enumerate(names) if keep_feature(cfg, k)]
    P[name] = np.clip(lgb.Booster(model_file=str(ROOT / "models" / name / "share_lgbm.txt")).predict(F[:, cols]), 0, 1)
    print(name, "mean", round(float(P[name].mean()), 4), "active", round(float((P[name] > 0.05).mean()), 4), flush=True)

clu = M.groupby([M.site, M.t0.dt.floor("D")]).ngroup().to_numpy(); nclu = clu.max() + 1
site_codes = np.array(sorted(M.site.unique())); site_ix = np.searchsorted(site_codes, M.site.to_numpy())
cell = {"hour": site_ix * 24 + M.t0.dt.hour.to_numpy(), "month": site_ix * 12 + (M.t0.dt.month.to_numpy() - 1)}
rng = np.random.default_rng(0)
W = rng.multinomial(nclu, np.full(nclu, 1 / nclu), size=300)          # cluster weights per draw
W = np.vstack([np.ones(nclu, int), W])                                  # row 0 = point estimate


def cell_frac(act, c, w, ncell):
    ww = w[clu]
    num = np.bincount(c, weights=ww * act, minlength=ncell); den = np.bincount(c, weights=ww, minlength=ncell)
    return num, den


def corr_cells(a, b, c, ncell, keep=None):
    if keep is not None:                                # windows outside `keep` go to a dropped cell
        c = np.where(keep, c, ncell)
    vals = []
    for w in W:
        na, d = cell_frac(a, c, w, ncell + 1); nb, _ = cell_frac(b, c, w, ncell + 1)
        na, nb, d = na[:ncell], nb[:ncell], d[:ncell]
        ok = d >= 30
        vals.append(np.corrcoef(na[ok] / d[ok], nb[ok] / d[ok])[0, 1])
    return vals


def summary(vals):
    return dict(est=float(vals[0]), ci95=[float(np.nanpercentile(vals[1:], 2.5)), float(np.nanpercentile(vals[1:], 97.5))])


def spearman_boot(a, b, mask, B=100):
    idx_all = np.where(mask)[0]
    if len(idx_all) < 30:
        return None
    est = spearmanr(a[idx_all], b[idx_all]).statistic
    cl = clu[idx_all]; uc = np.unique(cl); by = {u: idx_all[cl == u] for u in uc}; bs = []
    for _ in range(B):
        ix = np.concatenate([by[u] for u in rng.choice(uc, len(uc))])
        bs.append(spearmanr(a[ix], b[ix]).statistic)
    return dict(est=float(est), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(idx_all)))


out = {"n_windows": int(len(M)), "n_clusters_site_day": int(nclu), "models": {}}
A0 = (P[BASE] > 0.05).astype(float)
for name, held in HELD.items():
    A1 = (P[name] > 0.05).astype(float)
    site_rank = []
    for w in W:
        na, d = cell_frac(A0, site_ix, w, len(site_codes)); nb, _ = cell_frac(A1, site_ix, w, len(site_codes))
        site_rank.append(spearmanr(na / np.maximum(d, 1), nb / np.maximum(d, 1)).statistic)
    r = dict(held_out_windows=int(held.sum()),
             spearman_window_all=spearman_boot(P[BASE], P[name], np.ones(len(M), bool)),
             spearman_window_held=spearman_boot(P[BASE], P[name], held),
             map_site_hour_pearson=summary(corr_cells(A0, A1, cell["hour"], len(site_codes) * 24)),
             map_site_month_pearson=summary(corr_cells(A0, A1, cell["month"], len(site_codes) * 12)),
             site_rank_spearman=summary(site_rank),
             site_frac_active={int(s): [round(float(A0[site_ix == i].mean()), 4), round(float(A1[site_ix == i].mean()), 4)] for i, s in enumerate(site_codes)})
    # sites never seen as background (every window held out): repeat the map metrics without them
    unseen = [int(s) for i, s in enumerate(site_codes) if held[site_ix == i].all()]
    r["unseen_sites"] = unseen
    if unseen:
        kp = ~np.isin(M.site.to_numpy(), unseen); seen_ix = [i for i, s in enumerate(site_codes) if int(s) not in unseen]
        sr = []
        for w in W:
            na, d = cell_frac(A0, site_ix, w, len(site_codes)); nb, _ = cell_frac(A1, site_ix, w, len(site_codes))
            sr.append(spearmanr((na / np.maximum(d, 1))[seen_ix], (nb / np.maximum(d, 1))[seen_ix]).statistic)
        r["without_unseen_sites"] = dict(
            map_site_hour_pearson=summary(corr_cells(A0, A1, cell["hour"], len(site_codes) * 24, kp)),
            map_site_month_pearson=summary(corr_cells(A0, A1, cell["month"], len(site_codes) * 12, kp)),
            site_rank_spearman=summary(sr) if len(seen_ix) > 2 else None)
    if held.any():
        bs = []
        for w in W:
            ww = w[clu][held]
            bs.append(((ww * A0[held]).sum() / ww.sum(), (ww * A1[held]).sum() / ww.sum()))
        bs = np.array(bs)
        r["held_frac_active_v5a_vs_ho"] = dict(v5a=float(bs[0, 0]), ho=float(bs[0, 1]),
                                               diff_ci95=[float(np.percentile(bs[1:, 1] - bs[1:, 0], 2.5)), float(np.percentile(bs[1:, 1] - bs[1:, 0], 97.5))])
        top = site_codes[np.argmax([A1[site_ix == i].mean() for i in range(len(site_codes))])]
        r["top_site_under_ho"] = int(top)
    out["models"][name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "site_frac_active"}), flush=True)
(ROOT / "reports" / ("report_holdout_map.json" if BASE == "v5a" else f"report_holdout_map_{BASE}.json")).write_text(json.dumps(out, indent=1))
