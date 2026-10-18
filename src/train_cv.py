import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Leave-one-site-out evaluation on simulated windows.
Fold k: validation = windows whose background comes from site k AND whose vessel clip is
in clip-group (k mod 5); training = other sites AND other clip-groups (no background
site or vessel clip shared between train and validation). Hyper-parameters are fixed
in advance (no tuning on the folds). Reports RMSE of the model and baselines with a
95% bootstrap CI over validation windows (pooled over folds)."""
import json, time, numpy as np, lightgbm as lgb
from common import CACHE, SEED

name = sys.argv[1] if len(sys.argv) > 1 else "sim_train"
d = np.load(CACHE / f"{name}.npz", allow_pickle=False)
F, y, site, grp, names = d["F"], d["y"], d["site"], d["grp"], list(d["names"])
PARAMS = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              seed=SEED, deterministic=True, force_row_wise=True, num_threads=12, verbose=-1)
ROUNDS = 800
iT = names.index("T_med"); iE = names.index("exc_band_min")


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


rows = []; pooled = {k: [] for k in ["y", "model", "const", "energy", "excess_raw", "excess_cal", "fold"]}
t0 = time.time()
for fi, s in enumerate(sorted(set(site.tolist()))):
    g = fi % 5
    tr = (site != s) & (grp != g); va = (site == s) & (grp == g)
    m = lgb.train(PARAMS, lgb.Dataset(F[tr], y[tr]), ROUNDS)
    p = np.clip(m.predict(F[va]), 0, 1)
    const = np.full(va.sum(), y[tr].mean())
    me = lgb.train(dict(PARAMS, num_leaves=15), lgb.Dataset(F[tr][:, [iT]], y[tr]), 200)
    pe = np.clip(me.predict(F[va][:, [iT]]), 0, 1)
    px = np.clip(np.nan_to_num(F[va][:, iE]), 0, 1)
    mx = lgb.train(dict(PARAMS, num_leaves=15), lgb.Dataset(F[tr][:, [iE]], y[tr]), 200)
    pxc = np.clip(mx.predict(F[va][:, [iE]]), 0, 1)
    r = dict(site=int(s), clip_group=g, n_train=int(tr.sum()), n_val=int(va.sum()),
             rmse_model=rmse(p, y[va]), rmse_const=rmse(const, y[va]), rmse_zero=rmse(0, y[va]),
             rmse_energy=rmse(pe, y[va]), rmse_excess_raw=rmse(px, y[va]), rmse_excess_cal=rmse(pxc, y[va]))
    rows.append(r); print(r, f"{time.time() - t0:.0f}s", flush=True)
    for k, v in [("y", y[va]), ("model", p), ("const", const), ("energy", pe), ("excess_raw", px), ("excess_cal", pxc), ("fold", np.full(va.sum(), fi))]:
        pooled[k].append(v)
P = {k: np.concatenate(v) for k, v in pooled.items()}
rng = np.random.default_rng(0)
summ = {}
for k in ["model", "const", "energy", "excess_raw", "excess_cal"]:
    # block bootstrap: resample folds (sites), then windows within them
    bs = []
    folds = np.unique(P["fold"])
    for _ in range(300):
        fs = rng.choice(folds, len(folds))
        idx = np.concatenate([rng.choice(np.where(P["fold"] == f)[0], (P["fold"] == f).sum()) for f in fs])
        bs.append(rmse(P[k][idx], P["y"][idx]))
    summ[k] = dict(rmse=rmse(P[k], P["y"]), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
print(json.dumps(summ, indent=1))
out = pathlib.Path(__file__).resolve().parent.parent / "reports" / f"cv_{name}.json"
out.write_text(json.dumps(dict(params=PARAMS, rounds=ROUNDS, folds=rows, pooled=summ), indent=1))
