import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 7: which acoustic features drive the predictions.
SHAP values from LightGBM (pred_contrib) of the final report model on (a) 20k simulated
windows and (b) 20k real SA windows. Mean |SHAP| aggregated by band (b00..b24 features)
and by statistic type (std, rng, iqr, maxmed, medmin, shape, high-band summaries).
Outputs: reports/report_explain_<cfg>.json, reports/fig_explain_<cfg>.png"""
import json, re, numpy as np, lightgbm as lgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import CACHE, BAND_LABELS
from features import features
from exp import cfg_of, keep_feature, ROOT
name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
cfg = cfg_of(name)
m = lgb.Booster(model_file=str(ROOT / "models" / name / "share_lgbm.txt"))
d = np.load(CACHE / f"exp_{cfg.get('data', name)}.npz"); names = list(d["names"])
cols = [i for i, k in enumerate(names) if keep_feature(cfg, k)]; fn = [names[i] for i in cols]
rng = np.random.default_rng(0)
Fs = d["F"][rng.choice(len(d["F"]), 20000, replace=False)][:, cols]
XB = np.load(CACHE / "sa_windows_X.npy"); XB = XB[rng.choice(len(XB), 20000, replace=False)]
Fb = features(XB)[0][:, cols]
out = {}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for tag, F in [("simulated", Fs), ("real_sa", Fb)]:
    S = np.abs(m.predict(F, pred_contrib=True)[:, :-1]).mean(0)
    band = np.zeros(25); typ = {}
    for v, k in zip(S, fn):
        mt = re.match(r"b(\d\d)_(\w+)", k)
        if mt:
            band[int(mt.group(1))] += v; typ[mt.group(2)] = typ.get(mt.group(2), 0) + v
        else:
            typ[k] = typ.get(k, 0) + v
    tot = S.sum()
    out[tag] = dict(by_band=(band / tot).round(4).tolist(),
                    by_type={k: round(v / tot, 4) for k, v in sorted(typ.items(), key=lambda t: -t[1])},
                    top_features=[(k, round(float(v / tot), 4)) for k, v in sorted(zip(fn, S), key=lambda t: -t[1])[:12]])
    ax[0].plot(range(25), band / tot, marker="o", label=tag)
ax[0].set_xticks(range(0, 25, 3)); ax[0].set_xticklabels(BAND_LABELS[::3], fontsize=7); ax[0].set_xlabel("band centre (Hz)")
ax[0].set_ylabel("share of mean |SHAP|"); ax[0].legend(); ax[0].set_title("Which bands drive the prediction")
ty = list(out["simulated"]["by_type"])[:8]
x = np.arange(len(ty))
ax[1].bar(x - .2, [out["simulated"]["by_type"].get(t, 0) for t in ty], .4, label="simulated")
ax[1].bar(x + .2, [out["real_sa"]["by_type"].get(t, 0) for t in ty], .4, label="real SA")
ax[1].set_xticks(x); ax[1].set_xticklabels(ty, rotation=30, fontsize=7); ax[1].legend(); ax[1].set_title("Which statistic types")
plt.tight_layout(); plt.savefig(ROOT / "reports" / f"fig_explain_{name}.png", dpi=110)
(ROOT / "reports" / f"report_explain_{name}.json").write_text(json.dumps(out, indent=1))
for tag in out: print(tag, out[tag]["by_type"], out[tag]["top_features"][:6])
