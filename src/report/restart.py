import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Recorder-restart flag shared by the report scripts. A window is a 'restart window' when
it starts within 15 minutes after a recording gap of >= 60 minutes on the same recorder.
The rule was defined after the 06:00 failure case was found (Section 6) and is then
applied uniformly to every site."""
import numpy as np, pandas as pd
from common import CACHE


def restart_flags(M):
    raw = pd.read_parquet(CACHE / "sa25.parquet", columns=["recorder", "t"])
    starts = {}
    for rec, g in raw.groupby("recorder"):
        t = g.t.sort_values()
        starts[rec] = t[t.diff() >= pd.Timedelta(minutes=60)].to_numpy()
    out = np.zeros(len(M), bool)
    t0 = pd.to_datetime(M.t0).to_numpy()
    for rec in M.recorder.unique():
        idx = np.where(M.recorder.to_numpy() == rec)[0]; st = starts.get(rec)
        if st is None or not len(st):
            continue
        j = np.searchsorted(st, t0[idx], side="right") - 1
        ok = j >= 0
        out[idx[ok]] = (t0[idx[ok]] - st[j[ok]]) < np.timedelta64(15, "m")
    return out
