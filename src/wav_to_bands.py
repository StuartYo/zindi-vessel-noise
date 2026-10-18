import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
"""Convert VTUAD strict-interval WAV clips into 2-second deci-decade band powers.

Method = the organisers' reference conversion in maritime_starter_notebook.ipynb
(non-overlapping 2 s segments, per-segment mean removal, Hann-window one-sided
periodogram PSD, sum of PSD bins with low <= f < high times df, linear units),
except that we keep the 2 s segments instead of averaging 30 of them into a minute,
so the simulator can re-time / stretch passages before forming minutes.
Units: uncalibrated digital full-scale^2 (absolute gain is discarded later anyway).
Output: cache/vtuad_seg2s/<kind>_<clip>.npy, shape (n_segments, 25), float32.
"""
import numpy as np, soundfile as sf, json
from scipy.signal import periodogram
from common import CENTRES, CACHE, VTUAD_DIR

root = VTUAD_DIR / "strict_interval_wav" / "inclusion_4000_exclusion_6000"
out = CACHE / "vtuad_seg2s"; out.mkdir(parents=True, exist_ok=True)
meta = {}
mf = CACHE / "vtuad_seg2s_meta.json"
if mf.exists(): meta = json.loads(mf.read_text())
for kind in ["background", "vessel"]:
    for wav in sorted((root / kind).glob("*.wav"), key=lambda p: int(p.stem)):
        key = f"{kind}_{wav.stem}"
        if (out / f"{key}.npy").exists() and key in meta: continue
        info = sf.info(str(wav))
        fs = int(info.samplerate); seg = 2 * fs
        rows = []
        for block in sf.blocks(str(wav), blocksize=seg * 30, dtype="float64", always_2d=True):
            x = block[:, 0]
            n = x.size // seg
            if n == 0: continue
            segs = x[: n * seg].reshape(n, seg)
            f, psd = periodogram(segs, fs=fs, window="hann", detrend="constant",
                                 return_onesided=True, scaling="density", axis=1)
            df = f[1] - f[0]
            p = np.full((n, 25), np.nan)
            for b, c in enumerate(CENTRES):
                lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
                m = (f >= lo) & (f < hi)
                if hi <= fs / 2 and m.any():
                    p[:, b] = psd[:, m].sum(1) * df
            rows.append(p)
        P = np.concatenate(rows).astype(np.float32)
        np.save(out / f"{key}.npy", P)
        meta[key] = dict(fs=fs, channels=info.channels, seconds=info.frames / fs, n_seg=len(P))
        print(key, meta[key], flush=True)
mf.write_text(json.dumps(meta, indent=1))
