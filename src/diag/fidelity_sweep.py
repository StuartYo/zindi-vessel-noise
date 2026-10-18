import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Sweep a few a-priori simulator variants on 40k windows each and report the fidelity
profile against the leaderboard aggregates (see fidelity.py). Diagnostic/selection only."""
import json, numpy as np, warnings
from common import SEED
from background import BackgroundBank
from simulate import simulate
from features import features
from exp import vessel_bank, CONFIGS
from diag.fidelity import LB, FEAT, rank
warnings.simplefilter("ignore")
V3B = CONFIGS["v3b"]["prior"]
variants = {
    "screen20+pz.2":    dict(sites=None, rng_db=20, prior=dict(p_zero=0.2)),
    "screen25":         dict(sites=None, rng_db=25, prior={}),
    "screen20+pz.25":   dict(sites=None, rng_db=20, prior=dict(p_zero=0.25)),
}
vb = vessel_bank(CONFIGS["v2a"])
banks = {}
res = {}
for name, v in variants.items():
    key = (str(v["sites"]), v["rng_db"])
    if key not in banks:
        banks[key] = BackgroundBank(sites=v["sites"], edge_only=True, max_range_db=v["rng_db"])
    rng = np.random.default_rng(SEED)
    X, y, *_ = simulate(40000, rng, banks[key], vb, prior=v["prior"])
    F, names = features(X)
    p = dict(mean=y.mean(), sd=y.std())
    for k, f in FEAT.items():
        p[k] = np.corrcoef(rank(F[:, names.index(f)]), y)[0, 1]
    p["dist"] = float(np.sqrt(sum((p[k] - LB[k]) ** 2 for k in LB)))
    res[name] = {k: round(float(x), 3) for k, x in p.items()}
    print(name.ljust(16), res[name], flush=True)
out = pathlib.Path(__file__).resolve().parents[2] / "reports" / ("fidelity_sweep_" + (sys.argv[1] if len(sys.argv) > 1 else "a") + ".json")
out.write_text(json.dumps(dict(lb=LB, variants=res), indent=1))
