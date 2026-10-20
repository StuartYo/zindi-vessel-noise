import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 3: leave-one-site-out evaluation on simulated windows, with the
vessel clips split by hull (a hull never appears in both train and validation).
Fold k: validation = background site k AND hull-group (k mod 5); training = other sites
AND other hull-groups. Hyper-parameters fixed in advance (params.py), no tuning on folds.
Compares the report model with simple acoustic baselines, each mapped to share by a
1-feature LightGBM fitted on the training fold:
  constant (train mean) | received total energy (median minute total, dB) |
  low-band energy (31.6-500 Hz, dB) | 2.5 kHz temporal std | all-band excess over floor.
95% CI: block bootstrap over folds (sites), then windows within them.
Usage: python -I src/report/eval_loso.py v5a"""
import json, time, numpy as np, lightgbm as lgb
from common import CACHE
from exp import cfg_of, keep_feature, ROOT, N_GROUPS
from params import PARAMS, ROUNDS

name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
cfg = cfg_of(name)
d = np.load(CACHE / f"exp_{cfg.get('data', name)}.npz")
names = list(d["names"]); F = d["F"]; y = d["y"]; site = d["site"]; grp = d["grp"]
X = d["X"].reshape(-1, 15, 25)
cols = [i for i, k in enumerate(names) if keep_feature(cfg, k)]
L = np.power(10.0, X.astype(np.float64) / 10)
lf_db = 10 * np.log10(np.nanmean(np.nansum(L[:, :, :13], 2), 1))
base = {"received_energy": F[:, names.index("T_med")], "lowband_energy": lf_db,
        "hf_mod_2k5": F[:, names.index("b19_std")], "excess_all": F[:, names.index("exc_band_min")]}
P1 = dict(PARAMS, num_leaves=15)
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
pool = {k: [] for k in ["y", "fold", "model", "const", *base]}
rows = []; t0 = time.time()
for fi, s in enumerate(sorted(set(site.tolist()))):
    g = fi % N_GROUPS
    tr = (site != s) & (grp != g); va = (site == s) & (grp == g)
    m = lgb.train(PARAMS, lgb.Dataset(F[tr][:, cols], y[tr]), ROUNDS)
    out = {"model": np.clip(m.predict(F[va][:, cols]), 0, 1), "const": np.full(va.sum(), y[tr].mean())}
    for k, v in base.items():
        mb = lgb.train(P1, lgb.Dataset(v[tr, None], y[tr]), 200)
        out[k] = np.clip(mb.predict(v[va, None]), 0, 1)
    r = dict(site=int(s), hull_group=g, n_train=int(tr.sum()), n_val=int(va.sum()),
             **{f"rmse_{k}": rmse(v, y[va]) for k, v in out.items()})
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time()-t0:.0f}s", flush=True)
    pool["y"].append(y[va]); pool["fold"].append(np.full(va.sum(), fi))
    for k, v in out.items(): pool[k].append(v)
P = {k: np.concatenate(v) for k, v in pool.items()}
rng = np.random.default_rng(0); folds = np.unique(P["fold"]); idx_by = [np.where(P["fold"] == f)[0] for f in folds]
boots = []
for _ in range(500):
    fs = rng.choice(len(folds), len(folds))
    boots.append(np.concatenate([rng.choice(idx_by[f], len(idx_by[f])) for f in fs]))
summ = {}
for k in ["model", "const", *base]:
    bs = [rmse(P[k][b], P["y"][b]) for b in boots]
    summ[k] = dict(rmse=rmse(P[k], P["y"]), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
print(json.dumps(summ, indent=1))
(ROOT / "reports" / f"report_loso_{name}.json").write_text(json.dumps(dict(cfg=name, folds=rows, pooled=summ, n_val=int(len(P["y"]))), indent=1))
np.savez_compressed(CACHE / f"report_loso_{name}_preds.npz", **P)
