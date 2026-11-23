import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Report section 8b: do the real-data predictions follow human activity rhythms?

Uses only the real South African release (no leaderboard, no Test.csv). Input:
CACHE/sa_windows_<cfg>.parquet from sa_infer.py; recorder-restart windows are removed
with the same rule as the map (report/restart.py).
For each site (and each Richards Bay recorder) it compares
  day (export-clock 06:00-17:59) vs night (18:00-05:59), and
  weekday (Mon-Fri) vs weekend (Sat-Sun),
for the model output (fraction of windows with predicted share > 0.05, mean predicted
share) and for two raw acoustic controls that involve no model: 2.5 kHz temporal std
(median, dB) and received total level (median minute total, dB).
Uncertainty: 95% bootstrap over calendar days (day/night: days resampled, both halves
of a day kept together; weekday/weekend: days resampled within each group).
The export clock's timezone is not verified (UTC or SAST = UTC+2); a 2 h shift moves
the day/night boundary but not the weekday/weekend split by more than 2 h.
Output: reports/report_rhythm_<cfg>.json
Usage: python -I src/report/rhythm.py v5a"""
import json, numpy as np, pandas as pd
from common import CACHE
from exp import ROOT
from report.restart import restart_flags

name = sys.argv[1] if len(sys.argv) > 1 else "v5a"
M = pd.read_parquet(CACHE / f"sa_windows_{name}.parquet")
M["t0"] = pd.to_datetime(M["t0"])
M = M[~restart_flags(M)].copy()
M["day"] = M.t0.dt.floor("D")
M["is_day"] = M.t0.dt.hour.between(6, 17)
M["is_weekend"] = M.t0.dt.dayofweek >= 5
M["active"] = (M.pred_share > 0.05).astype(float)
NAMES = {1: "Richards Bay", 2: "Durban", 3: "Cape Recife", 4: "Bird Island", 5: "St Croix Island",
         6: "Riy Banks", 7: "St Francis", 9: "Fish Hoek", 10: "Sea Point", 13: "Saldanha Bay"}
STATS = {"frac_active": ("active", np.mean), "mean_share": ("pred_share", np.mean),
         "hf_mod_2k5_median_db": ("hf_mod", np.median), "total_level_median_db": ("total_db", np.median)}
rng = np.random.default_rng(0)
B = 400


def contrast(g, flag):
    """stat(flag) - stat(~flag) with a day bootstrap. Returns dict per statistic."""
    cols = [c for c, _ in STATS.values()]
    days = sorted(g.day.unique())
    per_day = [(x[cols].to_numpy(np.float64), x[flag].to_numpy()) for _, x in g.groupby("day")]
    split_days = flag == "is_weekend"          # a day is entirely weekday or weekend
    A = [i for i, (_, m) in enumerate(per_day) if m[0]]; Bd = [i for i, (_, m) in enumerate(per_day) if not m[0]]

    def stats(idx):
        V = np.concatenate([per_day[i][0] for i in idx]); m = np.concatenate([per_day[i][1] for i in idx])
        return V, m
    V, m = stats(range(len(per_day)))
    est = {k: (f(V[m, j]), f(V[~m, j])) for j, (k, (c, f)) in enumerate(STATS.items())}
    ok = m.sum() >= 30 and (~m).sum() >= 30 and (not split_days or (len(A) >= 3 and len(Bd) >= 3))
    bs = {k: [] for k in STATS}
    if ok:
        for _ in range(B):
            if split_days:
                idx = list(rng.choice(A, len(A))) + list(rng.choice(Bd, len(Bd)))
            else:
                idx = rng.integers(len(per_day), size=len(per_day))
            Vb, mb = stats(idx)
            for j, (k, (c, f)) in enumerate(STATS.items()):
                bs[k].append(f(Vb[mb, j]) - f(Vb[~mb, j]))
    out = {}
    for k in STATS:
        a, b = est[k]
        out[k] = dict(a=float(a), b=float(b), diff=float(a - b), n_a=int(m.sum()), n_b=int((~m).sum()),
                      ci95=[float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] if ok else None)
    return out


units = [(f"site {s} {NAMES[s]}", M[M.site == s]) for s in sorted(M.site.unique())]
units += [(f"Richards Bay recorder {r.split('_')[0]}", M[(M.site == 1) & (M.recorder == r)]) for r in sorted(M[M.site == 1].recorder.unique())]
res = {"cfg": name, "n_windows": int(len(M)), "definition": "day = export-clock 06:00-17:59; weekend = Sat-Sun; active = predicted share > 0.05", "units": {}}
for lab, g in units:
    nd = int(g.day.nunique())
    if nd < 14:
        res["units"][lab] = dict(n=int(len(g)), n_days=nd, skipped="fewer than 14 days"); continue
    res["units"][lab] = dict(n=int(len(g)), n_days=nd, n_weekend_days=int(g[g.is_weekend].day.nunique()),
                             day_minus_night=contrast(g, "is_day"), weekend_minus_weekday=contrast(g, "is_weekend"),
                             hour_block_frac_active={f"{h:02d}-{h+5:02d}": round(float(g[g.t0.dt.hour.between(h, h + 5)].active.mean()), 4) for h in (0, 6, 12, 18)})
    r = res["units"][lab]
    fa_d = r["day_minus_night"]["frac_active"]; fa_w = r["weekend_minus_weekday"]["frac_active"]
    fmt = lambda x: "n/a" if x is None else f"{x['diff']:+.3f} ({x['ci95'][0]:+.3f}..{x['ci95'][1]:+.3f})" if x["ci95"] else f"{x['diff']:+.3f} (no CI)"
    print(f"{lab:40s} n={r['n']:6d} days={nd:4d}  day-night {fmt(fa_d)}  weekend-weekday {fmt(fa_w)}  blocks {r['hour_block_frac_active']}", flush=True)
(ROOT / "reports" / f"report_rhythm_{name}.json").write_text(json.dumps(res, indent=1))
