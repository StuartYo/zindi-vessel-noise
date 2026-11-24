import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Site-level map of relative acoustic activity (report Figure 1). Aggregates only.

Value per site: fraction of 15-minute windows with predicted share > 0.05 (restart windows
removed), with its 95% CI over calendar days, from reports/report_pressure_<cfg>.json.
Position: the working site-level candidate coordinate in stations.csv. Saldanha Bay has two
unresolved candidates (bay / offshore); both are drawn, joined by a dashed line. Marker
area grows with the number of recording days (coverage). No interpolation, no basemap.
Usage: python -I src/report/site_map.py c1a
Output: reports/fig_site_map_<cfg>.png"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DATA_ROOT
from exp import ROOT

name = sys.argv[1] if len(sys.argv) > 1 else "c1a"
P = json.loads((ROOT / "reports" / f"report_pressure_{name}.json").read_text())["sites"]
S = pd.read_csv(DATA_ROOT / "sa" / "stations.csv")
S["sid"] = S.site.str.extract(r"^(\d+)")[0]

fig = plt.figure(figsize=(8.4, 6.0))
ax = fig.add_axes([0.08, 0.47, 0.76, 0.48])
axw = fig.add_axes([0.08, 0.05, 0.30, 0.30]); axe = fig.add_axes([0.46, 0.05, 0.40, 0.30])
cax = fig.add_axes([0.87, 0.50, 0.018, 0.42])
vmax = max(r["frac_active_gt005"][0] for r in P.values())
cmap = plt.get_cmap("viridis"); norm = plt.Normalize(0, 100 * vmax)
OFF = {"1": (0.25, 0.25), "2": (0.25, 0.25), "13": (0.08, 0.06), "10": (-0.06, 0.0), "9": (-0.06, 0.0),
       "7": (0.06, 0.05), "3": (0.05, -0.05), "6": (0.05, 0.04), "5": (0.05, 0.05), "4": (-0.05, 0.06)}


def draw(a, labels):
    for _, s in S.iterrows():
        r = P.get(s.sid)
        if r is None:
            continue
        f = r["frac_active_gt005"][0]
        size = 25 + 55 * np.log10(1 + r["n_days"])
        pts = [(s.longitude_candidate, s.latitude_candidate)]
        if pd.notna(s.longitude_alternative):
            pts.append((s.longitude_alternative, s.latitude_alternative))
            a.plot([p[0] for p in pts], [p[1] for p in pts], "k--", lw=0.8)
        for j, (x, y) in enumerate(pts):
            a.scatter(x, y, s=size, c=[cmap(norm(100 * f))], edgecolors="k", linewidths=0.8,
                      marker="o" if j == 0 else "s", zorder=3)
        if labels:
            x, y = pts[0]; dx, dy = OFF.get(s.sid, (0.1, 0.1))
            a.text(x + dx, y + dy, r["name"], fontsize=7, ha="right" if dx < 0 else "left", va="center", clip_on=True)


def frame(a, x0, x1, y0, y1, title):
    lat = (y0 + y1) / 2
    a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect(1 / np.cos(np.radians(lat)))
    a.set_title(title, fontsize=8); a.tick_params(labelsize=7)


draw(ax, False)
for sid in ["1", "2"]:
    s = S[S.sid == sid].iloc[0]; dx, dy = OFF[sid]
    ax.text(s.longitude_candidate + dx, s.latitude_candidate + dy, P[sid]["name"], fontsize=7)
frame(ax, 16.8, 33.6, -35.4, -27.9, "Relative acoustic activity by site (uncalibrated; marker area grows with recording days)")
ax.set_xlabel("Longitude (°E)", fontsize=8); ax.set_ylabel("Latitude (°)", fontsize=8)
for (x0, x1, y0, y1) in [(17.6, 18.9, -34.35, -32.85), (24.6, 26.6, -34.35, -33.6)]:
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.6, ls=":"))
x0, y0 = 28.5, -34.9; dlon = 100 / (111.32 * np.cos(np.radians(y0)))
ax.plot([x0, x0 + dlon], [y0, y0], "k-", lw=2); ax.text(x0 + dlon / 2, y0 + 0.15, "100 km", ha="center", fontsize=7)
draw(axw, True); frame(axw, 17.6, 18.9, -34.35, -32.85, "West coast (Saldanha: circle = bay,\nsquare = offshore candidate)")
draw(axe, True); frame(axe, 24.6, 26.6, -34.35, -33.6, "South-east: Algoa Bay and St Francis")
for a, x0, y0 in [(axw, 17.7, -34.25), (axe, 24.7, -34.27)]:
    d = 20 / (111.32 * np.cos(np.radians(y0))); a.plot([x0, x0 + d], [y0, y0], "k-", lw=2)
    a.text(x0 + d / 2, y0 + 0.04, "20 km", ha="center", fontsize=6.5)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cb = fig.colorbar(sm, cax=cax); cb.set_label("Windows with predicted share > 0.05 (%)", fontsize=7)
cb.ax.tick_params(labelsize=7)
plt.savefig(ROOT / "reports" / f"fig_site_map_{name}.png", dpi=200)
print("saved")
