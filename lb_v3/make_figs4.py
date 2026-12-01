"""Figures, tables and numbers for the revised land-bridge paper (library v3, joint calendars, two corridors)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from survival import km, mrl
from single3 import summarise
OUT = ROOT + "/figures/"; N = {}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
lib = pd.read_csv("event_library_v3.csv", parse_dates=["start", "end"]); d = lib.days.values.astype(float); c = lib.censored.values.astype(bool)
t, S = km(d, c); rng = np.random.default_rng(0); E = list(range(61)); boot = []
for _ in range(500):
    i = rng.integers(0, len(d), len(d)); tt, SS = km(d[i], c[i]); boot.append([mrl(tt, SS, e, 365) for e in E])
boot = np.array(boot); m = [mrl(t, S, e, 365) for e in E]
N["events"] = dict(n=len(lib), censored=int(c.sum()), chokepoints=int(lib.chokepoint.nunique()), S7=float(S[t <= 7][-1]), S30=float(S[t <= 30][-1]),
                   mrl={e: round(m[e], 1) for e in (0, 7, 14, 30)}, ci={e: [round(float(np.nanpercentile(boot[:, e], 2.5)), 1), round(float(np.nanpercentile(boot[:, e], 97.5)), 1)] for e in (0, 7, 14, 30)},
                   at_risk={e: int((d > e).sum()) for e in (0, 7, 14, 30)})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); g = np.arange(366); Sg = [S[t <= x][-1] if (t <= x).any() else 1.0 for x in g]
ax[0].step(g, Sg, where="post", color="#2a6fbb"); ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlabel("days since onset"); ax[0].set_ylabel("share still disrupted (Kaplan-Meier)")
ax[1].plot(E, m, color="#2a6fbb"); ax[1].fill_between(E, np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0), color="#2a6fbb", alpha=.15)
ax[1].set_xlabel("elapsed disruption (days)"); ax[1].set_ylabel("mean remaining (days, cap 365)"); plt.tight_layout(); plt.savefig(OUT + "figs/fig_survival.png", dpi=200); plt.close()
open(OUT + "table_events.tex", "w").write("\n".join(f"{r.chokepoint} & {r.start.date()} & {int(r.days)}{'+' if r.censored else ''} & {r.base:.0f} & {r.pre:.2f} \\\\" for r in lib.sort_values('start').itertuples()) + "\n")
order = ["always wait", "always divert", "timeout (K tuned, event weight)", "timeout (K tuned, shipment weight)", "KM stopping", "Weibull stopping", "stratified KM stopping (pre-onset level)", "hindsight"]
rows = []; N["single"] = {}
for name, f in (("all", "single3_all_v3.csv"), ("major", "single3_major_chokepoints.csv")):
    df = pd.read_csv(f); sub = lib if name == "all" else lib[lib.chokepoint.isin(["Suez Canal", "Bab el-Mandeb Strait", "Panama Canal", "Strait of Hormuz", "Bosporus Strait", "Gibraltar Strait", "Malacca Strait", "Dover Strait"])].reset_index(drop=True)
    res = summarise(df, sub); N["single"][name] = {p: [float(v[0]), [float(x) for x in v[1]], float(v[2]), [float(x) for x in v[3]]] for p, v in res.items()}
open(OUT + "table_single.tex", "w").write("\n".join(f"{p} & {N['single']['all'][p][0]:.3f} [{N['single']['all'][p][1][0]:.3f}, {N['single']['all'][p][1][1]:.3f}] & {N['single']['all'][p][2]:.3f} [{N['single']['all'][p][3][0]:.3f}, {N['single']['all'][p][3][1]:.3f}] & {N['single']['major'][p][0]:.3f} \\\\" for p in order) + "\n")
R = pickle.load(open("lb_map2_documented.pkl", "rb")); N["map"] = R
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True); teus = [500, 1000, 3000, 5000, 15000]
for ax, vs in zip(axs, (12000, 15000)):
    for (corr, lbx), col, ls in ((("DR", 0.12), "#1b4f8a", "-"), (("DR", 0.23), "#2a6fbb", "--"), (("MC", 0.23), "#c0392b", "-"), (("MC", 0.35), "#e08060", "--"), (("MC", 0.58), "#7a7a7a", ":")):
        y = [100 * (r["rule"] - r["cape"]) / r["cape"] for teu in teus for r in R if r["corr"] == corr and r["lbx"] == lbx and r["teu"] == teu and r["vs"] == vs]
        ax.plot(teus, y, ls, marker="o", color=col, label=f"{'Development Road' if corr == 'DR' else 'Middle Corridor'}, extra cost {lbx}")
    ax.set_xscale("log"); ax.set_xticks(teus); ax.set_xticklabels([str(x) for x in teus]); ax.set_xlabel("land-bridge capacity available to the service (TEU/week)")
    ax.set_title(f"vessel {vs:,} TEU per weekly service", fontsize=8); ax.axhline(0, color="k", lw=.6); ax.grid(alpha=.25)
axs[0].set_ylabel("saving vs always Cape (%)"); axs[0].legend(fontsize=6.3)
plt.tight_layout(); plt.savefig(OUT + "figs/fig_map.png", dpi=200); plt.close()
json.dump(N, open(OUT + "numbers4.json", "w"), indent=1, default=float); print(N["events"]); print({k: [round(x, 3) if isinstance(x, float) else x for x in v[:1]] for k, v in N["single"]["all"].items()})
