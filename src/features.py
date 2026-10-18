"""Hand-crafted window features. Input X: (n, 15, 25) band levels in dB, NaN = missing.
Every feature is a fixed per-window transformation (allowed by the rules); nothing is
fitted on test inputs."""
import numpy as np

LOG_F = np.log10(10.0 ** (1.5 + 0.1 * np.arange(25)))


def _nanpct(a, q, axis):
    """Fast nan-percentile (linear interpolation, same as numpy default) along axis 1."""
    assert axis == 1
    S = np.sort(a, axis=1)                                   # NaN sorted last
    cnt = np.isfinite(S).sum(1)                              # (n,) or (n,k)
    pos = q / 100.0 * np.maximum(cnt - 1, 0)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, np.maximum(cnt - 1, 0))
    w = pos - lo
    take = lambda idx: np.take_along_axis(S, np.expand_dims(idx, 1), 1).squeeze(1)
    out = (1 - w) * take(lo) + w * take(hi)
    return np.where(cnt > 0, out, np.nan)


def features(X):
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    with np.errstate(all="ignore"):
        L = np.power(10.0, X / 10.0)                      # linear energy, NaN kept
        obs = np.isfinite(X).all(2)                         # (n,15) observed minutes
        nobs = obs.sum(1).astype(np.float64)
        Lmin_tot = np.where(obs, np.nansum(L, 2), np.nan)   # minute totals
        T = 10 * np.log10(Lmin_tot)                         # (n,15) dB
        Tsort = np.sort(T, axis=1)                          # NaN go last
        Tmin = np.nanmin(T, 1); Tmax = np.nanmax(T, 1); Tmed = _nanpct(T, 50, 1)
        F = {}
        F["n_obs"] = nobs
        F["miss_first"] = (~obs[:, 0]).astype(float)
        F["miss_last"] = (~obs[:, -1]).astype(float)
        F["T_med"] = Tmed
        F["T_range"] = Tmax - Tmin
        F["T_max_med"] = Tmax - Tmed
        F["T_med_min"] = Tmed - Tmin
        F["T_std"] = np.nanstd(T, 1)
        for i in range(15):
            F[f"Tsort_{i:02d}"] = Tsort[:, i] - Tmin
        F["T_argmax"] = np.nanargmax(np.where(np.isfinite(T), T, -np.inf), 1) / 14.0
        d = np.diff(T, axis=1)
        F["T_absdiff_mean"] = np.nanmean(np.abs(d), 1)
        F["T_absdiff_max"] = np.nanmax(np.abs(d), 1)
        # total-energy excess estimators (share-like): 1 - floor / total
        totL = np.nansum(Lmin_tot, 1)
        for name, q in [("min", 0), ("p20", 20), ("p40", 40), ("med", 50)]:
            fl = np.power(10, _nanpct(T, q, 1) / 10)
            F[f"exc_tot_{name}"] = 1 - nobs * fl / totL
        # per-band statistics over minutes
        bmin = np.nanmin(X, 1); bmax = np.nanmax(X, 1); bmed = _nanpct(X, 50, 1)
        bp25 = _nanpct(X, 25, 1); bp75 = _nanpct(X, 75, 1); bstd = np.nanstd(X, 1)
        sigmed = np.nanmedian(bmed, 1, keepdims=True)
        for b in range(25):
            F[f"b{b:02d}_med"] = bmed[:, b]
            F[f"b{b:02d}_shape"] = bmed[:, b] - sigmed[:, 0]
            F[f"b{b:02d}_rng"] = bmax[:, b] - bmin[:, b]
            F[f"b{b:02d}_maxmed"] = bmax[:, b] - bmed[:, b]
            F[f"b{b:02d}_medmin"] = bmed[:, b] - bmin[:, b]
            F[f"b{b:02d}_iqr"] = bp75[:, b] - bp25[:, b]
            F[f"b{b:02d}_std"] = bstd[:, b]
        # per-band excess estimators summed over bands
        for name, q in [("min", 0), ("p20", 20), ("p40", 40)]:
            fl = np.power(10, _nanpct(X, q, 1) / 10)        # (n,25)
            F[f"exc_band_{name}"] = 1 - (fl * nobs[:, None]).sum(1) / totL
            lo = slice(0, 13); hi = slice(13, 25)
            for tag, sl in [("lo", lo), ("hi", hi)]:
                tl = np.nansum(np.nansum(L[:, :, sl], 2), 1)
                F[f"exc_band_{name}_{tag}"] = 1 - (fl[:, sl] * nobs[:, None]).sum(1) / tl
        # low / high band sub-totals
        Llo = np.where(obs, np.nansum(L[:, :, :13], 2), np.nan)
        Lhi = np.where(obs, np.nansum(L[:, :, 13:], 2), np.nan)
        Tlo = 10 * np.log10(Llo); Thi = 10 * np.log10(Lhi)
        F["Tlo_range"] = np.nanmax(Tlo, 1) - np.nanmin(Tlo, 1)
        F["Thi_range"] = np.nanmax(Thi, 1) - np.nanmin(Thi, 1)
        F["lo_hi_med"] = np.nanmedian(Tlo - Thi, 1)
        F["lo_hi_rng"] = np.nanmax(Tlo - Thi, 1) - np.nanmin(Tlo - Thi, 1)
        # correlation between low and high band time series (common modulation)
        a = Tlo - np.nanmean(Tlo, 1, keepdims=True); c = Thi - np.nanmean(Thi, 1, keepdims=True)
        F["lo_hi_corr"] = np.nansum(a * c, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(c * c, 1) + 1e-9)
        # spectral slope per minute
        lf = LOG_F - LOG_F.mean()
        slope = np.nansum((X - np.nanmean(X, 2, keepdims=True)) * lf, 2) / (lf ** 2).sum()
        slope = np.where(obs, slope, np.nan)
        F["slope_med"] = np.nanmedian(slope, 1)
        F["slope_rng"] = np.nanmax(slope, 1) - np.nanmin(slope, 1)
        s0 = slope - np.nanmean(slope, 1, keepdims=True); t0 = T - np.nanmean(T, 1, keepdims=True)
        F["slope_T_corr"] = np.nansum(s0 * t0, 1) / np.sqrt(np.nansum(s0 ** 2, 1) * np.nansum(t0 ** 2, 1) + 1e-9)
        # rank-1 structure of the centred dB matrix (broadband co-variation)
        Z = X - np.nanmean(X, 1, keepdims=True)
        Z = np.where(np.isfinite(Z), Z, 0.0)
        sv = np.linalg.svd(Z, compute_uv=False)
        F["svd1_share"] = sv[:, 0] ** 2 / ((sv ** 2).sum(1) + 1e-9)
        F["svd1"] = sv[:, 0]
        F["svd2"] = sv[:, 1]
    names = list(F)
    M = np.column_stack([F[k] for k in names]).astype(np.float32)
    return M, names
