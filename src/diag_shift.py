import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Diagnostic: prediction distribution on fresh simulated windows vs Test (no fitting)."""
import numpy as np, lightgbm as lgb, warnings
from common import load_test
from background import BackgroundBank
from simulate import simulate, VesselBank
from features import features
warnings.simplefilter("ignore")
mdir = pathlib.Path(__file__).resolve().parent.parent / "models"
reg = lgb.Booster(model_file=str(mdir / "share_lgbm.txt"))
bg = BackgroundBank(); vb = VesselBank()
X, y, site, clip, lr = simulate(20000, np.random.default_rng(777), bg, vb)
F, names = features(X); p = np.clip(reg.predict(F), 0, 1)
print("fresh sim: true mean %.3f pred mean %.3f rmse %.3f" % (y.mean(), p.mean(), np.sqrt(np.mean((p - y) ** 2))))
z = y == 0
print("sim zero windows: pred mean %.3f p90 %.3f" % (p[z].mean(), np.percentile(p[z], 90)))
for s in np.unique(site):
    m = z & (site == s); print("  site", s, "zero-window pred mean %.3f" % p[m].mean())
_, Xt = load_test(); Ft, _ = features(Xt); pt = np.clip(reg.predict(Ft), 0, 1)
print("test pred mean %.3f, pct10/50/90 %s" % (pt.mean(), np.percentile(pt, [10, 50, 90]).round(3)))
print("sim pred pct10/50/90 %s" % np.percentile(p, [10, 50, 90]).round(3))
for k in ["exc_band_min", "T_range", "b19_std", "slope_T_corr", "T_med"]:
    i = names.index(k)
    print(f"{k:13s} sim zero {np.nanpercentile(F[z, i], [10, 50, 90]).round(2)} sim nonzero {np.nanpercentile(F[~z, i], [10, 50, 90]).round(2)} test {np.nanpercentile(Ft[:, i], [10, 50, 90]).round(2)}")
mf = names.index("miss_first")
print("test pred mean | first minute missing %.3f | present %.3f" % (pt[Ft[:, mf] == 1].mean(), pt[Ft[:, mf] == 0].mean()))
