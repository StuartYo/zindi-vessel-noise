import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Cross-simulator validation and selection of the clean model (reports/clean_prereg.md).

Each candidate is trained on its own simulator's training rows of a fold (one held-out
background site and one hull group) and evaluated on the held-out rows of BOTH clean
simulators (c1a, c1b). Score = worse pooled RMSE of the two. Selection rule as pre-registered.
No Test.csv input and no leaderboard number is read here.

Usage: python -I src/report/cv_cross.py"""
import json
import numpy as np, lightgbm as lgb
from exp import load, cfg_of, keep_feature, rmse, N_GROUPS, ROOT, CACHE
from params import PARAMS, ROUNDS

CANDS = ["c1a", "c1a_hf", "c1b", "c1b_hf"]      # also the pre-registered tie-break order
VALS = ["c1a", "c1b"]
B = 300

val = {}
for v in VALS:
    d = np.load(CACHE / f"exp_{v}.npz")
    val[v] = dict(F=d["F"], y=d["y"], site=d["site"], grp=d["grp"], names=list(d["names"]))
sites = sorted(set(val["c1a"]["site"].tolist()))
assert sites == sorted(set(val["c1b"]["site"].tolist()))

res = {}
for c in CANDS:
    d, F, names, _ = load(c)
    y, site, grp = d["y"], d["site"], d["grp"]
    cfg = cfg_of(c)
    P = {v: [] for v in VALS}; Y = {v: [] for v in VALS}; FO = {v: [] for v in VALS}; folds = []
    for fi, s in enumerate(sites):
        g = fi % N_GROUPS
        tr = (site != s) & (grp != g)
        m = lgb.train(PARAMS, lgb.Dataset(F[tr], y[tr]), ROUNDS)
        row = dict(site=int(s), group=g)
        for v in VALS:
            V = val[v]
            cols = [i for i, k in enumerate(V["names"]) if keep_feature(cfg, k)]
            assert [V["names"][i] for i in cols] == names
            va = (V["site"] == s) & (V["grp"] == g)
            p = np.clip(m.predict(V["F"][va][:, cols]), 0, 1)
            P[v].append(p); Y[v].append(V["y"][va]); FO[v].append(np.full(va.sum(), fi))
            row[f"rmse_{v}"] = rmse(p, V["y"][va]); row[f"n_{v}"] = int(va.sum())
        folds.append(row); print(c, row, flush=True)
    P, Y, FO = ({v: np.concatenate(z[v]) for v in VALS} for z in (P, Y, FO))
    pooled = {v: rmse(P[v], Y[v]) for v in VALS}
    rng = np.random.default_rng(0); bs = []
    nf = len(sites)
    idx_by = {v: [np.where(FO[v] == f)[0] for f in range(nf)] for v in VALS}
    for _ in range(B):
        fs = rng.choice(nf, nf)
        r = []
        for v in VALS:
            idx = np.concatenate([rng.choice(idx_by[v][f], len(idx_by[v][f])) for f in fs])
            r.append(rmse(P[v][idx], Y[v][idx]))
        bs.append(r)
    bs = np.array(bs)
    worst = np.max(bs, axis=1)
    res[c] = dict(folds=folds, pooled=pooled, worst=max(pooled.values()),
                  ci95={v: [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]
                        for i, v in enumerate(VALS)},
                  worst_ci95=[float(np.percentile(worst, 2.5)), float(np.percentile(worst, 97.5))],
                  rmse_const={v: rmse(Y[v].mean(), Y[v]) for v in VALS})
    print(c, json.dumps({k: res[c][k] for k in ["pooled", "worst", "worst_ci95"]}), flush=True)

# pre-registered selection
order = sorted(CANDS, key=lambda c: res[c]["worst"])
best, second = order[0], order[1]
overlap = res[second]["worst_ci95"][0] <= res[best]["worst_ci95"][1]
tied = [best, second] if overlap else [best]
chosen = min(tied, key=CANDS.index)
out = dict(candidates=res, ranking=order, best_two_ci_overlap=bool(overlap), chosen=chosen,
           rule="lowest worst-case pooled RMSE over validation simulators c1a and c1b; if the 95% CIs "
                "of the best two overlap, the one earlier in the order c1a, c1a_hf, c1b, c1b_hf")
(ROOT / "reports" / "cv_cross_clean.json").write_text(json.dumps(out, indent=1))
print("CHOSEN", chosen, "ranking", order, "tied", tied)
