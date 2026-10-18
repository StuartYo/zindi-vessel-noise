import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Train the final models on all simulated windows (same fixed hyper-parameters as CV).
share model: LightGBM cross-entropy regression on share in [0,1].
score model: LightGBM binary classifier on (share > 0)."""
import time, json, numpy as np, lightgbm as lgb
from common import CACHE, SEED
from params import PARAMS, ROUNDS

name = sys.argv[1] if len(sys.argv) > 1 else "sim_train"
d = np.load(CACHE / f"{name}.npz")
F, y, names = d["F"], d["y"], list(d["names"])
mdir = pathlib.Path(__file__).resolve().parent.parent / "models"; mdir.mkdir(exist_ok=True)
t0 = time.time()
reg = lgb.train(PARAMS, lgb.Dataset(F, y, feature_name=names), ROUNDS)
reg.save_model(str(mdir / "share_lgbm.txt"))
t1 = time.time()
clf = lgb.train(dict(PARAMS, objective="binary"), lgb.Dataset(F, (y > 0).astype(int), feature_name=names), ROUNDS // 2)
clf.save_model(str(mdir / "score_lgbm.txt"))
t2 = time.time()
imp = sorted(zip(names, reg.feature_importance("gain")), key=lambda t: -t[1])[:25]
info = dict(train_rows=int(len(y)), n_features=len(names), share_train_s=round(t1 - t0, 1),
            score_train_s=round(t2 - t1, 1), top_gain=[(a, float(b)) for a, b in imp])
(mdir.parent / "reports" / "train_final.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
