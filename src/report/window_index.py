import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Declared evaluation windows and sample sizes (rules: "Declare window identifiers,
sample sizes and tuning").

Real South African windows: a window is identified by (recorder, start time t0); the
start grid is fixed by sa_infer.py (non-overlapping 15-minute windows per recorder).
  reports/window_index_sa.csv      one row per window: window_id, site, recorder, t0,
                                   n_obs, restart flag, and which held-out model never
                                   saw it as a background. (Not in git: *.csv; derived
                                   from challenge-only data, given to reviewers.)
  reports/window_index_summary.json  counts per site and recorder, date ranges,
                                   restart exclusions, held-out counts, and the
                                   simulated evaluation sets (config, seed, n, folds).
Usage: python -I src/report/window_index.py"""
import json, numpy as np, pandas as pd
from common import CACHE, SEED
from exp import ROOT
from report.restart import restart_flags

M = pd.read_parquet(CACHE / "sa_windows_v5a.parquet")
M["t0"] = pd.to_datetime(M.t0)
M["restart"] = restart_flags(M)
M["window_id"] = M.site.astype(str) + "|" + M.recorder + "|" + M.t0.dt.strftime("%Y-%m-%dT%H:%M:%S")
M["held_ho_site1"] = M.site == 1
M["held_ho_rec7005"] = M.recorder == "7005_Richards_Bay_7005.1.24000"
M["held_ho_2023"] = M.t0 >= pd.Timestamp("2023-01-01")
assert M.window_id.is_unique
cols = ["window_id", "site", "recorder", "t0", "n_obs", "restart", "held_ho_site1", "held_ho_rec7005", "held_ho_2023"]
M[cols].to_csv(ROOT / "reports" / "window_index_sa.csv", index=False, lineterminator="\n")

rec = []
for (s, r), g in M.groupby(["site", "recorder"]):
    rec.append(dict(site=int(s), recorder=r, windows=int(len(g)), restart_excluded=int(g.restart.sum()),
                    used_in_map=int((~g.restart).sum()), days=int(g.t0.dt.floor("D").nunique()),
                    first=str(g.t0.min()), last=str(g.t0.max())))
loso = json.loads((ROOT / "reports" / "report_loso_v5a.json").read_text())
out = dict(
    real_windows=dict(total=int(len(M)), restart_excluded=int(M.restart.sum()), used_in_map=int((~M.restart).sum()),
                      held_out=dict(ho_site1=int(M.held_ho_site1[~M.restart].sum()), ho_rec7005=int(M.held_ho_rec7005[~M.restart].sum()),
                                    ho_2023=int(M.held_ho_2023[~M.restart].sum())),
                      per_recorder=rec, id_format="<site>|<recorder>|<t0 export clock>"),
    simulated=dict(
        train_sets={"v3b (v5a data)": dict(n=200000, seed=SEED), "v2a (v5b data)": dict(n=200000, seed=SEED),
                    "v9a": dict(n=200000, seed=SEED), "ho_*": dict(n=200000, seed=SEED, note="ho_seed uses seed+1")},
        window_id_format="<config>:<row index>; rows are reproducible from (config, seed)",
        loso_folds=[dict(fold=i, val_site=f["site"], val_hull_group=f["hull_group"], n_train=f["n_train"], n_val=f["n_val"]) for i, f in enumerate(loso["folds"])],
        loso_n_val_total=loso.get("n_val")))
(ROOT / "reports" / "window_index_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["real_windows"], indent=1)[:3000])
