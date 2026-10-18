import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""EDA of South African backgrounds and Test.csv marginal statistics.
Test is only summarised (marginals) to compare with the simulator; never used as labels."""
import numpy as np, pandas as pd
from common import CACHE, SA_COLS, BAND_LABELS, load_test, db_to_lin, lin_to_db

pd.set_option("display.width", 250)
df = pd.read_parquet(CACHE / "sa25.parquet")
B = df[SA_COLS].to_numpy(np.float32)
print("== SA overall", B.shape)
print("dur==60 frac", (df.dur == 60).mean(), "dur>=55", (df.dur >= 55).mean())
print("value range", np.nanmin(B), np.nanmax(B))
vals, cnt = np.unique(np.round(B[np.isfinite(B)], 1), return_counts=True)
top = np.argsort(-cnt)[:10]
print("most frequent values", list(zip(vals[top], cnt[top])))

g = []
for (sid, rec), d in df.groupby(["site_id", "recorder"]):
    b = d[SA_COLS].to_numpy(np.float32)
    miss = np.isnan(b).mean(0)
    tot = lin_to_db(np.nansum(db_to_lin(b), 1))
    g.append(dict(site=sid, rec=rec[:28], n=len(d), dur60=(d.dur == 60).mean().round(3),
                  allfinite=np.isfinite(b).all(1).mean().round(3),
                  miss_bands="".join("x" if m > .5 else ("." if m < .01 else "~") for m in miss),
                  tot_med=np.nanmedian(tot).round(1), tot_p10=np.nanpercentile(tot, 10).round(1),
                  tot_p90=np.nanpercentile(tot, 90).round(1),
                  lo_med=np.nanmedian(b[:, 0]).round(1), hi_med=np.nanmedian(b[:, -1]).round(1)))
print(pd.DataFrame(g).to_string())

# per-site median spectrum
print("== per-site median band level (dB)")
med = df.groupby("site_id")[SA_COLS].median().round(0)
med.columns = BAND_LABELS
print(med.to_string())

# gaps: consecutive minute continuity
dt = df.groupby(["site_id", "recorder"])["t"].diff().dt.total_seconds()
print("time step dist:", dt.round().value_counts().head(8).to_dict())

print("\n== TEST")
ids, X = load_test()
print("shape", X.shape, "missing cells", np.isnan(X).sum(), "frac", np.isnan(X).mean().round(4))
mw = np.isnan(X).reshape(len(X), -1).sum(1)
print("windows with any missing", (mw > 0).mean().round(3), "dist", np.percentile(mw, [50, 75, 90, 99, 100]))
bandmiss = np.isnan(X).all(1)  # band missing across all minutes
print("band missing all-minutes frac per band:", np.round(bandmiss.mean(0), 3))
minmiss = np.isnan(X).all(2)
print("minute fully missing frac per minute:", np.round(minmiss.mean(0), 3))
partial = np.isnan(X) & ~bandmiss[:, None, :] & ~minmiss[:, :, None]
print("isolated missing cells frac", partial.mean().round(5))
pat = pd.Series(["".join("x" if v else "." for v in r) for r in bandmiss])
print("band-missing patterns:", pat.value_counts().head(10).to_dict())
print("value range", np.nanmin(X), np.nanmax(X))
L = db_to_lin(X)
obsm = np.isfinite(X).all(2)
tot = np.where(obsm, lin_to_db(np.nansum(L, 2)), np.nan)  # window x minute total
print("test minute total dB percentiles", np.nanpercentile(tot, [1, 10, 50, 90, 99]).round(1))
rng = np.nanmax(tot, 1) - np.nanmin(tot, 1)
print("within-window range of minute total (dB) pct", np.nanpercentile(rng, [10, 25, 50, 75, 90, 99]).round(2))
print("test median band level", np.round(np.nanmedian(X, (0, 1)), 0))
# decimals check
fin = X[np.isfinite(X)]
print("test value decimals: frac multiple of 0.1:", np.mean(np.abs(fin * 10 - np.round(fin * 10)) < 1e-3).round(3))
