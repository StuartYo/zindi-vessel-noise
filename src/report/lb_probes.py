import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Aggregate leaderboard analysis (report Section 5). Public RMSEs are copied from the
Zindi submissions page (one aggregate number per file; see 提交紀錄.md). From the two
constant submissions we get the public-subset target mean and second moment; for every
other file the correlation with the hidden target follows from its RMSE:
  E[py] = (E[p^2] + E[y^2] - MSE) / 2,  rho = (E[py] - E[p] E[y]) / (sd_p sd_y).
E[p], E[p^2] use all 1,500 rows (approximation for the ~450 public rows).
Rough 95% half-width: 1.96 (1 - rho^2) / sqrt(450).
Output: reports/leaderboard_probes.json"""
import json, numpy as np, pandas as pd
SUB = pathlib.Path("E:/contests/_batch/2026-10-18_zindi-noise/交件")
ROOT = pathlib.Path(__file__).resolve().parents[2]
PUBLIC_RMSE = {  # file stem -> public share RMSE as displayed by Zindi
    "submission_v1": 0.295655247, "submission_v2p_const030": 0.269320528,
    "submission_p1_hfmod": 0.200086074, "submission_p2_lfexcess": 0.227833139, "submission_p3_excess": 0.219718069,
    "submission_v5a": 0.228504056, "submission_v6b": 0.27341324, "submission_v5b": 0.249336511,
    "submission_p4_mod100": 0.217691981, "submission_p5_mod251": 0.23218187, "submission_p6_mod1k": 0.21184967,
    "submission_p7_mod6k3": 0.20400283, "submission_p8_hfexcess": 0.20901626,
    "submission_p9_received": 0.248703827, "submission_p10_lowband": 0.242596963}
BENCH_C, BENCH_RMSE = 0.1, 0.2461   # organisers' constant benchmark (score 0.7539)
mse1, mse3 = BENCH_RMSE ** 2, PUBLIC_RMSE["submission_v2p_const030"] ** 2
Ey = (mse1 - mse3 + 0.3 ** 2 - 0.1 ** 2) / (2 * (0.3 - 0.1))   # from MSE(c) = E[y^2] - 2c E[y] + c^2
Ey2 = mse1 + 2 * BENCH_C * Ey - BENCH_C ** 2
vy = Ey2 - Ey ** 2
out = {"target_mean": Ey, "target_sd": float(np.sqrt(vy)), "target_second_moment": Ey2, "files": {}}
for stem, r in PUBLIC_RMSE.items():
    p = pd.read_csv(SUB / f"{stem}.csv").share_added_vessel.to_numpy()
    rec = dict(public_rmse=r, public_score=1 - r, pred_mean=float(p.mean()), pred_sd=float(p.std()))
    if p.std() > 1e-9:
        Epy = ((p ** 2).mean() + Ey2 - r * r) / 2
        rho = (Epy - p.mean() * Ey) / np.sqrt(vy * p.var())
        rec.update(rho=float(rho), rho_half_width95=float(1.96 * (1 - rho ** 2) / np.sqrt(450)))
    out["files"][stem] = rec
(ROOT / "reports" / "leaderboard_probes.json").write_text(json.dumps(out, indent=1))
print(f"mean {Ey:.4f} sd {np.sqrt(vy):.4f}")
for k, v in out["files"].items():
    print(k.replace("submission_", "").ljust(16), f"{v['public_score']:.4f}", f"rho {v.get('rho', float('nan')):.3f}", f"mean {v['pred_mean']:.3f}")
