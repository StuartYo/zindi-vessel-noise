import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""South African background windows: a 15-minute time span from one site/recorder.

Row validity: 55 <= dur <= 65 s, all 25 common bands finite and inside [20, 165] dB
(screens sentinel / out-of-range export values; SA overall range is -156.5..174.2).
Each valid row gets a minute slot = round((t - t_first_of_recorder) / 60 s); duplicate
slots keep the first row. A window starts at a valid row and covers 15 slots; slots with
no valid row are NaN (missing minute, never silence). Windows with more than
MAX_MISSING missing minutes are not used. This keeps duty-cycled recorders
(e.g. sites 3 and 6 record ~13 of every 61 minutes) and gives realistic gap patterns.
Sites are sampled with equal probability; recorders within a site proportionally to
their number of candidate windows."""
import numpy as np, pandas as pd
from common import CACHE, SA_COLS, N_MIN

MAX_MISSING = 3


class BackgroundBank:
    def __init__(self, sites=None, max_missing=MAX_MISSING, edge_only=False, max_range_db=None,
                 weight="equal", exclude=None):
        """weight: 'equal' = each site equally likely (v1-v8 default); 'volume' = sites in
        proportion to their number of candidate windows, i.e. the release's own recording
        volume (v9a). exclude: dict(sites=[..], recorders=[..], t_from='YYYY-MM-DD')
        - rows matching ANY given rule are removed before windows are
        cut (held-out stations / recorders / periods, report section 4b)."""
        df = pd.read_parquet(CACHE / "sa25.parquet")
        if sites is not None:
            df = df[df.site_id.isin(sites)]
        if exclude:
            drop = np.zeros(len(df), bool)
            if exclude.get("sites"): drop |= df.site_id.isin(exclude["sites"]).to_numpy()
            if exclude.get("recorders"): drop |= df.recorder.isin(exclude["recorders"]).to_numpy()
            if exclude.get("t_from"): drop |= (df.t >= pd.Timestamp(exclude["t_from"])).to_numpy()
            df = df[~drop]
        self.weight = weight
        self.groups = []  # (site_id, recorder, X (n,25), slot (n,), starts, end_idx)
        for (sid, rec), d in df.groupby(["site_id", "recorder"], sort=True):
            d = d.sort_values("t")
            X = d[SA_COLS].to_numpy(np.float32)
            ok = ((d.dur >= 55) & (d.dur <= 65)).to_numpy() & np.isfinite(X).all(1) \
                & (X >= 20).all(1) & (X <= 165).all(1)
            d = d[ok]; X = X[ok]
            if len(d) < N_MIN - max_missing:
                continue
            slot = np.round((d.t - d.t.iloc[0]).dt.total_seconds().to_numpy() / 60).astype(np.int64)
            keep = np.r_[True, np.diff(slot) > 0]
            slot = slot[keep]; X = X[keep]
            end = np.searchsorted(slot, slot + N_MIN)
            cnt = end - np.arange(len(slot))
            ok_w = cnt >= N_MIN - max_missing
            if edge_only:  # observed minutes contiguous: missing only at the window edges
                last = slot[np.maximum(end - 1, 0)]
                ok_w &= (last - slot) == (cnt - 1)
            if max_range_db is not None:  # screen windows with large natural level jumps
                T = 10 * np.log10(np.power(10.0, X.astype(np.float64) / 10).sum(1))
                hi = T.copy(); lo = T.copy(); n = len(T)
                for o in range(1, N_MIN):
                    sh = np.r_[T[o:], np.full(o, np.nan)]
                    inwin = (np.arange(n) + o) < end
                    sh = np.where(inwin, sh, np.nan)
                    hi = np.fmax(hi, sh); lo = np.fmin(lo, sh)
                ok_w &= (hi - lo) <= max_range_db
            starts = np.where(ok_w)[0]
            if len(starts):
                self.groups.append((int(sid), rec, X, slot, starts, end))
        self.sites = sorted({g[0] for g in self.groups})

    def summary(self):
        out = []
        for g in self.groups:
            full = int(((g[5][g[4]] - g[4]) == N_MIN).sum())
            out.append((g[0], g[1], len(g[4]), full))
        return out

    def sample(self, n, rng, sites=None):
        sites = self.sites if sites is None else [s for s in self.sites if s in sites]
        if self.weight == "volume":
            vol = np.array([sum(len(g[4]) for g in self.groups if g[0] == s) for s in sites], float)
            site_pick = rng.choice(sites, size=n, p=vol / vol.sum())
        else:
            site_pick = rng.choice(sites, size=n)
        out = np.full((n, N_MIN, 25), np.nan, np.float32)
        for s in sites:
            idx = np.where(site_pick == s)[0]
            gs = [g for g in self.groups if g[0] == s]
            w = np.array([len(g[4]) for g in gs], float); w /= w.sum()
            gp = rng.choice(len(gs), size=len(idx), p=w)
            for j, gi in zip(idx, gp):
                _, _, X, slot, starts, end = gs[gi]
                i = starts[rng.integers(len(starts))]
                rows = slice(i, end[i])
                out[j, slot[rows] - slot[i]] = X[rows]
                # gaps after the last valid row may equally sit before the first one:
                # roll trailing missing minutes to the front by a random amount
                obs = np.isfinite(out[j, :, 0])
                trail = N_MIN - 1 - np.max(np.where(obs)[0])
                if trail:
                    out[j] = np.roll(out[j], rng.integers(trail + 1), axis=0)
        return out, site_pick
