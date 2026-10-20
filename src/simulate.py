import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Simulator: South African background window + VTUAD vessel-passage reference, mixed in
linear energy at a known ratio. Produces (X dB, share, flag) like Test.csv windows.

Timeline: one window = 15 minutes = 450 two-second segments. A passage reference
(2 s band powers from wav_to_bands.py) is re-timed (stretch), spectrally re-shaped
("relative acoustic channel"), optionally given an extra approach/depart envelope,
placed at a random offset (>= 1 overlapping minute), then averaged 30 segments ->
1 minute, exactly like the organisers' reference conversion.
Mixing: r = (added energy)/(background energy) summed over the observed minute-band
cells; gain g = r * sum(B_obs) / sum(V_obs); mixture = B + g V (linear);
share = g sum(V_obs) / (sum(B_obs) + g sum(V_obs)) = r / (1 + r).
Output dB is rounded to 0.1 dB (as in the exports/Test.csv); a global offset is added
to the whole window (share is invariant to it) to de-emphasise absolute calibration.

Prior (set a priori, see README): P(no addition) = 0.30; log10 r ~ U(-2.5, 0.5);
P(two passages) = 0.15. This prior gives RMSE 0.26 for a constant 0 and 0.22 for a
constant 0.1, bracketing the organisers' published constant baseline (0.246).
No Test.csv input is used anywhere in this file."""
import json
import numpy as np
from common import CACHE, CENTRES, N_MIN

SEG_PER_MIN = 30
N_SEG = N_MIN * SEG_PER_MIN
PRIOR = dict(p_zero=0.30, log10r_lo=-2.5, log10r_hi=0.5, p_two=0.15,
             stretch_lo=0.5, stretch_hi=2.0, tilt_db_per_decade=4.0,
             ripple_db=3.0, absorb_db_at_8k=12.0, p_envelope=0.5,
             global_offset_db=6.0, p_extra_drop=0.15)
LOGF = np.log10(CENTRES)


class VesselBank:
    def __init__(self, kind="vessel"):
        meta = json.loads((CACHE / "vtuad_seg2s_meta.json").read_text())
        keys = sorted([k for k in meta if k.startswith(kind + "_")], key=lambda k: int(k.split("_")[1]))
        self.keys = keys
        self.clips = [np.load(CACHE / "vtuad_seg2s" / f"{k}.npy").astype(np.float64) for k in keys]
        n = len(keys)
        # contiguous blocks of clip index (clips are time-ordered) -> 5 groups for CV
        self.group = (np.arange(n) * 5 // n).astype(int)


def _passage(clip, rng, P):
    if P.get("small_mode") == "short_hf":
        return _passage_v3b(clip, rng, P)
    m = len(clip)
    k = np.exp(rng.uniform(np.log(P["stretch_lo"]), np.log(P["stretch_hi"])))
    m2 = max(2, int(round(m * k)))
    pos = np.linspace(0, m - 1, m2)
    lg = np.log10(np.maximum(clip, 1e-30))
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, m - 1); w = (pos - i0)[:, None]
    seg = 10 ** ((1 - w) * lg[i0] + w * lg[i1])                       # (m2,25)
    # optional "small craft" passages (v3+): positive spectral tilt pivoting at 1 kHz.
    # Only draws an extra random number when enabled, so v1/v2 streams are unchanged.
    if P.get("p_small", 0) > 0 and rng.random() < P["p_small"]:
        tdb = rng.uniform(P["small_tilt_lo"], P["small_tilt_hi"])
    else:
        tdb = rng.uniform(-1, 1) * P["tilt_db_per_decade"]
    tilt = tdb * (LOGF - 3.0)
    rip = rng.uniform(0, P["ripple_db"]) * np.cos(2 * np.pi * rng.uniform(0.5, 2.0) * np.arange(25) / 24 + rng.uniform(0, 2 * np.pi))
    absb = -rng.uniform(0, P["absorb_db_at_8k"]) * (CENTRES / 8000.0) ** 1.5
    seg = seg * 10 ** ((tilt + rip + absb) / 10)
    if rng.random() < P["p_envelope"]:
        t = np.arange(m2); t0 = rng.uniform(0, m2); wd = rng.uniform(0.2, 1.0) * m2
        seg = seg * (1.0 / (1.0 + ((t - t0) / wd) ** 2))[:, None]
    return seg


def _passage_v3b(clip, rng, P):
    """v3b: with prob p_small the passage is a fast small craft: compressed to
    small_min_lo..small_min_hi minutes, positive tilt (pivot 1 kHz) and a high-pass below
    fc ~ U(small_fc_lo, small_fc_hi) Hz (outboard/propeller noise sits around 1-5 kHz).
    Otherwise identical to the v1 passage."""
    small = rng.random() < P["p_small"]
    m = len(clip)
    if small:
        m2 = max(2, int(round(30 * rng.uniform(P["small_min_lo"], P["small_min_hi"]))))
    else:
        k = np.exp(rng.uniform(np.log(P["stretch_lo"]), np.log(P["stretch_hi"])))
        m2 = max(2, int(round(m * k)))
    pos = np.linspace(0, m - 1, m2)
    lg = np.log10(np.maximum(clip, 1e-30))
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, m - 1); w = (pos - i0)[:, None]
    seg = 10 ** ((1 - w) * lg[i0] + w * lg[i1])
    if small:
        tilt = rng.uniform(P["small_tilt_lo"], P["small_tilt_hi"]) * (LOGF - 3.0)
        fc = rng.uniform(np.log10(P["small_fc_lo"]), np.log10(P["small_fc_hi"]))
        tilt = tilt - rng.uniform(10, 30) * np.maximum(fc - LOGF, 0)
    elif P.get("big_tilt_lo") is not None:
        # v8b: large ships with low-frequency emphasis (propulsion/blade-rate noise dominates
        # close large-ship spectra): tilt big_tilt_lo..big_tilt_hi dB/decade, pivot 1 kHz
        tilt = rng.uniform(P["big_tilt_lo"], P["big_tilt_hi"]) * (LOGF - 3.0)
    else:
        tilt = rng.uniform(-1, 1) * P["tilt_db_per_decade"] * (LOGF - 3.0)
    rip = rng.uniform(0, P["ripple_db"]) * np.cos(2 * np.pi * rng.uniform(0.5, 2.0) * np.arange(25) / 24 + rng.uniform(0, 2 * np.pi))
    absb = -rng.uniform(0, P["absorb_db_at_8k"]) * (CENTRES / 8000.0) ** 1.5
    seg = seg * 10 ** ((tilt + rip + absb) / 10)
    if not small and P.get("big_env_p") is not None:
        # v8: large ships pass the hydrophone (closest point of approach): an envelope with
        # probability big_env_p and width big_env_wd_lo..hi of the passage length
        if rng.random() < P["big_env_p"]:
            t = np.arange(m2); t0 = rng.uniform(0.2, 0.8) * m2
            wd = rng.uniform(P["big_env_wd_lo"], P["big_env_wd_hi"]) * m2
            seg = seg * (1.0 / (1.0 + ((t - t0) / wd) ** 2))[:, None]
    elif rng.random() < P["p_envelope"]:
        t = np.arange(m2); t0 = rng.uniform(0, m2); wd = rng.uniform(0.2, 1.0) * m2
        seg = seg * (1.0 / (1.0 + ((t - t0) / wd) ** 2))[:, None]
    return seg


def _place(seg, rng, obs):
    """Place passage on the 450-segment window; require overlap with an observed minute."""
    m2 = len(seg)
    for _ in range(50):
        if m2 <= N_SEG:
            o = rng.integers(-(m2 - SEG_PER_MIN), N_SEG - SEG_PER_MIN + 1) if m2 > SEG_PER_MIN else rng.integers(0, N_SEG - m2 + 1)
        else:
            o = rng.integers(N_SEG - m2, 1)
        full = np.zeros((N_SEG, 25))
        a, b = max(o, 0), min(o + m2, N_SEG)
        full[a:b] = seg[a - o:b - o]
        V = full.reshape(N_MIN, SEG_PER_MIN, 25).mean(1)
        if V[obs].sum() > 0:
            return V
    return None


def simulate(n, rng, bg_bank, vessel_bank, bg_sites=None, clip_groups=None, prior=None):
    P = dict(PRIOR, **(prior or {}))
    B, site = bg_bank.sample(n, rng, sites=bg_sites)
    if clip_groups is None:
        pool = np.arange(len(vessel_bank.clips))
    else:
        pool = np.where(np.isin(vessel_bank.group, clip_groups))[0]
    X = np.empty_like(B); share = np.zeros(n); clip_id = np.full(n, -1); log10r = np.full(n, -np.inf)
    for j in range(n):
        Bj = B[j].astype(np.float64)
        obs = np.isfinite(Bj).all(1)
        if P["p_extra_drop"] > 0 and rng.random() < P["p_extra_drop"] and obs.sum() > 12:
            edge = np.where(obs)[0][[0, -1]][rng.integers(2)]
            obs[edge] = False; Bj[edge] = np.nan
        LB = np.where(obs[:, None], 10 ** (Bj / 10), 0.0)
        mix = LB.copy()
        if rng.random() >= P["p_zero"]:
            V = np.zeros((N_MIN, 25))
            for _ in range(2 if rng.random() < P["p_two"] else 1):
                c = pool[rng.integers(len(pool))]
                Vi = _place(_passage(vessel_bank.clips[c], rng, P), rng, obs)
                if Vi is not None:
                    # each passage gets its own random relative weight before global scaling
                    V += Vi / Vi[obs].sum() * 10 ** rng.uniform(-1, 0)
                    clip_id[j] = c
            if V[obs].sum() > 0:
                lr = rng.uniform(P["log10r_lo"], P["log10r_hi"])
                g = 10 ** lr * LB[obs].sum() / V[obs].sum()
                add = g * V * obs[:, None]
                mix = LB + add
                share[j] = add.sum() / mix.sum()
                log10r[j] = lr
        Xj = np.where(obs[:, None], np.round(10 * np.log10(np.maximum(mix, 1e-30)), 1), np.nan)
        X[j] = Xj + np.round(rng.uniform(-1, 1) * P["global_offset_db"], 1)
    return X.astype(np.float32), share, site, clip_id, log10r
