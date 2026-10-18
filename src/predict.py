import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Inference on Test.csv -> submission CSV (ID, share_added_vessel, score_added_vessel).
Test inputs are only passed through the fixed per-window feature transform."""
import time, tracemalloc, numpy as np, pandas as pd, lightgbm as lgb, warnings
from common import load_test, SAMPLE_CSV
from features import features
warnings.simplefilter("ignore")

out = pathlib.Path(sys.argv[1])
mdir = pathlib.Path(__file__).resolve().parent.parent / "models"
tracemalloc.start(); t0 = time.time()
ids, X = load_test()
F, names = features(X)
reg = lgb.Booster(model_file=str(mdir / "share_lgbm.txt"))
clf = lgb.Booster(model_file=str(mdir / "score_lgbm.txt"))
assert reg.feature_name() == names
share = np.clip(reg.predict(F), 0, 1)
score = np.clip(clf.predict(F), 0, 1)
sample = pd.read_csv(SAMPLE_CSV, dtype={"ID": str})
pred = pd.DataFrame({"ID": ids, "share_added_vessel": share, "score_added_vessel": score}).set_index("ID")
sub = sample[["ID"]].join(pred, on="ID")
assert sub.columns.tolist() == ["ID", "share_added_vessel", "score_added_vessel"]
assert len(sub) == len(sample) == 1500 and sub["ID"].is_unique
v = sub[["share_added_vessel", "score_added_vessel"]].to_numpy()
assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
out.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(out, index=False, lineterminator=chr(10))  # LF, same as sample_submission.csv
cur, peak = tracemalloc.get_traced_memory()
print(f"wrote {out} rows={len(sub)} time={time.time() - t0:.1f}s peak_py_mem={peak / 2**20:.0f}MiB")
print(sub.describe().to_string())
