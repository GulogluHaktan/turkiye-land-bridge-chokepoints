"""Explanatory figures: route schematic, transit series with detected episodes, event-library timeline, captured-share heat map."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
OUT = ROOT + "/figures/figs/"
# 1. route schematic (approximate coordinates; schematic, not to scale of real routes)
P = {"Shanghai": (121.5, 31.2), "Singapore": (103.8, 1.3), "Bab el-Mandeb": (43.4, 12.6), "Suez": (32.5, 30.0), "Rotterdam": (4.5, 51.9),
     "Cape of Good Hope": (18.5, -34.4), "Strait of Hormuz": (56.4, 26.6), "Gulf port (Faw)": (48.5, 29.9), "Istanbul": (29.0, 41.0),
     "Xi'an": (108.9, 34.3), "Aktau": (51.2, 43.6), "Baku": (49.9, 40.4), "Kars": (43.1, 40.6)}
fig, ax = plt.subplots(figsize=(7.2, 4.0))
def line(pts, **k): xs, ys = zip(*[P[p] if isinstance(p, str) else p for p in pts]); ax.plot(xs, ys, **k)
line(["Shanghai", "Singapore", (80, 6), "Bab el-Mandeb", "Suez", (15, 36), (-6, 36), "Rotterdam"], color="#2a6fbb", lw=2, label="Suez route (30 days)")
line(["Singapore", (80, 6), (55, -5), (40, -30), "Cape of Good Hope", (5, -10), (-15, 10), (-12, 40), "Rotterdam"], color="#7a7a7a", lw=1.6, ls="--", label="Cape route (+9 days)")
line([(80, 6), (62, 22), "Strait of Hormuz", "Gulf port (Faw)", (44, 36), "Istanbul", (10, 48), "Rotterdam"], color="#1b4f8a", lw=1.8, ls="-.", label="Development Road (needs Hormuz open)")
line(["Xi'an", (80, 44), "Aktau", "Baku", "Kars", "Istanbul"], color="#c0392b", lw=1.8, label="Middle Corridor (avoids both seas)")
for n in ("Bab el-Mandeb", "Suez", "Strait of Hormuz"): ax.plot(*P[n], marker="X", ms=9, color="#d35400", zorder=5)
for n, (x, y) in P.items(): ax.annotate(n, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
ax.plot([], [], "X", color="#d35400", ms=8, label="chokepoint")
ax.set_xlim(-25, 130); ax.set_ylim(-40, 58); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.legend(fontsize=6.5, loc="lower right", frameon=True)
ax.set_title("Schematic of the routes compared (not to scale)", fontsize=8); plt.tight_layout(); plt.savefig(OUT + "fig_routes.png", dpi=200); plt.close()
# 2. transit series with episodes
df = pd.read_csv(ROOT + "/realdata/chokepoints_daily.csv", parse_dates=["date"]); L = pd.read_csv("event_library_v3.csv", parse_dates=["start", "end"])
fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
for ax, cp in zip(axs, ("Bab el-Mandeb Strait", "Suez Canal", "Strait of Hormuz")):
    s = df[df.portname == cp].set_index("date").n_total.sort_index(); ax.plot(s.index, s.rolling(7, min_periods=4).mean(), color="#2a6fbb", lw=.9)
    for r in L[L.chokepoint == cp].itertuples(): ax.axvspan(r.start, r.end, color="#c0392b", alpha=.18, lw=0)
    ax.set_ylabel("transits/day", fontsize=7); ax.set_title(cp, fontsize=8, loc="left"); ax.set_ylim(bottom=0)
axs[0].plot([], [], color="#2a6fbb", label="7-day mean of daily transits (IMF PortWatch)"); axs[0].fill_between([], [], color="#c0392b", alpha=.18, label="detected disruption episode")
axs[0].legend(fontsize=6.5, loc="lower left"); plt.tight_layout(); plt.savefig(OUT + "fig_series.png", dpi=200); plt.close()
# 3. event-library timeline
cps = L.groupby("chokepoint").days.sum().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for k, cp in enumerate(cps):
    for r in L[L.chokepoint == cp].itertuples():
        ax.plot([r.start, r.end], [k, k], lw=5, color="#c0392b" if r.censored else "#2a6fbb", solid_capstyle="butt")
        if r.days < 15: ax.plot(r.start, k, "|", color="#2a6fbb", ms=7)
ax.set_yticks(range(len(cps))); ax.set_yticklabels(cps, fontsize=6.5); ax.grid(axis="x", alpha=.25)
ax.plot([], [], lw=5, color="#2a6fbb", label="ended episode"); ax.plot([], [], lw=5, color="#c0392b", label="still running (censored)"); ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
ax.set_title(f"Event library: {len(L)} disruption episodes at {L.chokepoint.nunique()} chokepoints, 2019-2026", fontsize=8); plt.tight_layout(); plt.savefig(OUT + "fig_library.png", dpi=200); plt.close()
# 4. captured share heat map (no-wait bound) and saving, 12k vessel
R = pickle.load(open("lb_map2_documented_nowait.pkl", "rb")); rows = [("DR", 0.12), ("DR", 0.23), ("MC", 0.23), ("MC", 0.35), ("MC", 0.58)]; teus = [500, 1000, 3000, 5000, 15000]
M = np.array([[next(100 * (r["cape"] - r["rule"]) / r["cape"] for r in R if r["corr"] == c and r["lbx"] == l and r["teu"] == t and r["vs"] == 12000) for t in teus] for c, l in rows])
fig, ax = plt.subplots(figsize=(6.0, 2.8)); im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=50)
for i in range(len(rows)):
    for j in range(len(teus)): ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 28 else "black")
ax.set_xticks(range(len(teus))); ax.set_xticklabels([f"{t:,}" for t in teus]); ax.set_xlabel("land-bridge capacity available to the service (TEU/week)")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{'Development Road' if c == 'DR' else 'Middle Corridor'}, +{l}" for c, l in rows], fontsize=7)
plt.colorbar(im, ax=ax, label="saving vs always Cape (%)"); ax.set_title("Saving of the split rule, 12,000 TEU vessel", fontsize=8); plt.tight_layout(); plt.savefig(OUT + "fig_heat.png", dpi=200); plt.close()
print("figs ok")
