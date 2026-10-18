import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Generate the simulated training set and cache features. Usage: make_dataset.py N SEED OUTNAME"""
import time, numpy as np, warnings
from common import CACHE
from background import BackgroundBank
from simulate import simulate, VesselBank, PRIOR
from features import features
warnings.simplefilter("ignore")

n, seed, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
t0 = time.time()
bg = BackgroundBank(); vb = VesselBank(sys.argv[4] if len(sys.argv) > 4 else "vessel")
rng = np.random.default_rng(seed)
parts = []
CH = 20000
for i in range(0, n, CH):
    X, y, site, clip, lr = simulate(min(CH, n - i), rng, bg, vb)
    F, names = features(X)
    parts.append((F, y, site, clip, lr, X))
    print(i + CH, f"{time.time() - t0:.0f}s", flush=True)
F, y, site, clip, lr, X = (np.concatenate(z) for z in zip(*parts))
grp = np.where(clip >= 0, vb.group[np.maximum(clip, 0)], rng.integers(0, 5, len(clip)))
np.savez_compressed(CACHE / f"{name}.npz", F=F, y=y, site=site, clip=clip, grp=grp, log10r=lr,
                    X=X.reshape(len(X), -1), names=np.array(names))
print("saved", F.shape, "share mean", y.mean(), "time", time.time() - t0)
