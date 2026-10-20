import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 5: controls and ablations. Does the model respond to vessel-related
signal rather than general noise?

A. Held-out vessels: a model with the report config is trained on hull-groups 0-3 only;
   fresh simulated windows (new seed) use only hull-group 4 passages. Each perturbation
   is applied to the INPUT windows; we report RMSE and mean prediction.
B. Real South African windows (unlabelled, sa_infer.py): the final report model, same
   perturbations; we report how the predictions move (no truth exists here).
Perturbations (all fixed per-window transforms):
  none | +10 dB everywhere (calibration offset) | minutes shuffled |
  bands shuffled (spectral identity destroyed) | high bands (>=398 Hz) frozen at their
  window median (no high-band time structure) | low bands (<398 Hz) frozen |
  stationary noise equal to each band's window median added in linear energy
  (about +3 dB at the median, constant in time: louder, not vessel-like)
Usage: python -I src/report/ablations.py v5a"""
import json, numpy as np, lightgbm as lgb, warnings
from common import CACHE, SEED
from background import BackgroundBank
from simulate import simulate
from features import features
from exp import cfg_of, keep_feature, vessel_bank, ROOT
from params import PARAMS, ROUNDS
warnings.simplefilter("ignore")

name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
cfg = cfg_of(name)
src = cfg_of(cfg.get("data", name))
rng = np.random.default_rng(SEED + 7)


def perturb(X, kind, rng):
    X = X.copy()
    if kind == "plus10db":
        X += 10
    elif kind == "shuffle_minutes":
        for i in range(len(X)):
            X[i] = X[i, rng.permutation(15)]
    elif kind == "shuffle_bands":
        for i in range(len(X)):
            X[i] = X[i][:, rng.permutation(25)]
    elif kind in ("freeze_high", "freeze_low"):
        sl = slice(11, 25) if kind == "freeze_high" else slice(0, 11)
        med = np.nanmedian(X[:, :, sl], 1, keepdims=True)
        X[:, :, sl] = np.where(np.isfinite(X[:, :, sl]), med, np.nan)
    elif kind == "stationary_floor":
        L = np.power(10.0, X / 10)
        floor = np.nanmedian(L, 1, keepdims=True)  # constant in time; ~+3 dB at the median level
        X = 10 * np.log10(L + floor)
    return X


KINDS = ["none", "plus10db", "shuffle_minutes", "shuffle_bands", "freeze_high", "freeze_low", "stationary_floor"]


def predict(model, X, cols):
    F, _ = features(X)
    return np.clip(model.predict(F[:, cols]), 0, 1)


d = np.load(CACHE / f"exp_{cfg.get('data', name)}.npz")
names = list(d["names"]); cols = [i for i, k in enumerate(names) if keep_feature(cfg, k)]
tr = d["grp"] != 4
mA = lgb.train(PARAMS, lgb.Dataset(d["F"][tr][:, cols], d["y"][tr]), ROUNDS)
bg = BackgroundBank(sites=src.get("bg_sites"), edge_only=src["edge_only"], max_range_db=src.get("max_range_db"))
vb = vessel_bank(src)
XA, yA, *_ = simulate(20000, rng, bg, vb, clip_groups=[4], prior=src["prior"])
res = {"A_heldout_vessels": {}, "B_real_sa": {}, "n_A": int(len(yA))}
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
LA = np.power(10.0, XA.astype(np.float64) / 10); obsA = np.isfinite(XA)
totA = np.nansum(np.where(obsA, LA, 0), (1, 2))
floorA = np.nansum(np.where(obsA, np.nanmedian(LA, 1, keepdims=True), 0), (1, 2))
for k in KINDS:
    p = predict(mA, perturb(XA, k, np.random.default_rng(1)), cols)
    # adding stationary noise raises the total energy, so the true share falls to
    # y * total / (total + added); every other perturbation leaves the share unchanged
    yk = yA * totA / (totA + floorA) if k == "stationary_floor" else yA
    res["A_heldout_vessels"][k] = dict(rmse=rmse(p, yk), pred_mean=float(p.mean()), true_mean=float(yk.mean()),
                                       corr=float(np.corrcoef(p, yk)[0, 1]))
    print("A", k, {a: round(b, 3) for a, b in res["A_heldout_vessels"][k].items()}, flush=True)
mB = lgb.Booster(model_file=str(ROOT / "models" / name / "share_lgbm.txt"))
XB = np.load(CACHE / "sa_windows_X.npy")
sub = np.random.default_rng(2).choice(len(XB), min(20000, len(XB)), replace=False)
XB = XB[sub]
p0 = predict(mB, XB, cols)
for k in KINDS:
    p = predict(mB, perturb(XB, k, np.random.default_rng(1)), cols)
    res["B_real_sa"][k] = dict(pred_mean=float(p.mean()), pred_p90=float(np.percentile(p, 90)),
                               corr_with_unperturbed=float(np.corrcoef(p, p0)[0, 1]) if p.std() > 0 else None)
    print("B", k, res["B_real_sa"][k], flush=True)
(ROOT / "reports" / f"report_ablations_{name}.json").write_text(json.dumps(res, indent=1))
