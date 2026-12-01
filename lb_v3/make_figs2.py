"""Figures, tables and numbers for the revised land-bridge paper (library v2, corrected liner test)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from survival import km, mrl
from single2 import summarise
import liner_fix as LF
OUT = ROOT + "/figures/paper2/"; N = {}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
B1, R1, G1, G2 = "#2a6fbb", "#c0392b", "#7a7a7a", "#2e8b57"
lib = pd.read_csv("event_library_main.csv", parse_dates=["start", "end"]); d = lib.days.values.astype(float); c = lib.censored.values.astype(bool)
t, S = km(d, c); rng = np.random.default_rng(0); E = list(range(0, 61)); boot = []
for _ in range(500):
    i = rng.integers(0, len(d), len(d)); tt, SS = km(d[i], c[i]); boot.append([mrl(tt, SS, e, 365) for e in E])
boot = np.array(boot); m = [mrl(t, S, e, 365) for e in E]
N["events"] = dict(n=len(lib), censored=int(c.sum()), chokepoints=int(lib.chokepoint.nunique()),
                   S7=float(S[t <= 7][-1]), S30=float(S[t <= 30][-1]), mrl={e: round(m[e], 1) for e in (0, 7, 14, 30)},
                   ci={e: [round(float(np.nanpercentile(boot[:, e], 2.5)), 1), round(float(np.nanpercentile(boot[:, e], 97.5)), 1)] for e in (0, 7, 14, 30)},
                   at_risk={e: int((d > e).sum()) for e in (0, 7, 14, 30)})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
g = np.arange(0, 366); Sg = [S[t <= x][-1] if (t <= x).any() else 1.0 for x in g]
ax[0].step(g, Sg, where="post", color=B1); ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlabel("days since onset"); ax[0].set_ylabel("share still disrupted (Kaplan-Meier)")
ax[1].plot(E, m, color=B1); ax[1].fill_between(E, np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0), color=B1, alpha=.15)
ax[1].set_xlabel("elapsed disruption (days)"); ax[1].set_ylabel("mean remaining (days, cap 365)")
plt.tight_layout(); plt.savefig(OUT + "figs/fig_survival.png", dpi=200); plt.close()
# event list table (appendix)
rows = [f"{r.chokepoint} & {r.start.date()} & {int(r.days)}{'+' if r.censored else ''} & {r.base:.0f} & {r.pre:.2f} \\\\" for r in lib.sort_values('start').itertuples()]
open(OUT + "table_events.tex", "w").write("\n".join(rows) + "\n")
# single shipment
df = pd.read_csv("single2_results.csv"); res = summarise(df)
N["single"] = {p: dict(event=float(v["event"]), event_ci=[float(x) for x in v["event_ci"]], shipment=float(v["shipment"]), shipment_ci=[float(x) for x in v["shipment_ci"]]) for p, v in res.items()}
order = ["always wait", "always divert", "timeout (K tuned, event weight)", "timeout (K tuned, shipment weight)", "KM stopping", "Weibull stopping", "stratified KM stopping (pre-onset level)", "hindsight"]
open(OUT + "table_single.tex", "w").write("\n".join(f"{p} & {N['single'][p]['event']:.3f} [{N['single'][p]['event_ci'][0]:.3f}, {N['single'][p]['event_ci'][1]:.3f}] & {N['single'][p]['shipment']:.3f} [{N['single'][p]['shipment_ci'][0]:.3f}, {N['single'][p]['shipment_ci'][1]:.3f}] \\\\" for p in order) + "\n")
# liner, corrected
val, test = LF.calendars(50, 5000), LF.calendars(200, 0); N["liner"] = {}
def ci(x): b = rng.integers(0, len(x), (2000, len(x))); return [float(v) for v in np.percentile(x[b].mean(1), [2.5, 97.5])]
for cap in (0.25, 0.5, 1.0):
    params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); fo, to, hs = LF.rules(params); qs = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf)
    qb = min(qs, key=lambda q: LF.run(params, fo(q), val).mean()); kq = min(itertools.product((0, 3, 7, 14, 21, 28), qs), key=lambda x: LF.run(params, to(*x), val).mean())
    r = dict(cape=LF.run(params, lambda e, o: 1, test), lbany=LF.run(params, lambda e, o: 2 if not e.st["HZ"][e.t] else 1, test),
             stopcape=LF.run(params, fo(0.0), test), forecast=LF.run(params, fo(qb), test), timeout=LF.run(params, to(*kq), test), hind=LF.run(params, hs, test))
    N["liner"][cap] = {k: float(v.mean()) for k, v in r.items()}; N["liner"][cap].update(q=qb, K=kq[0], qK=kq[1],
        timeout_vs_cape_ci=[x / r["cape"].mean() for x in ci(r["timeout"] - r["cape"])], forecast_vs_timeout_ci=[x / r["timeout"].mean() for x in ci(r["forecast"] - r["timeout"])])
fig, ax = plt.subplots(figsize=(7.2, 2.8)); caps = [0.25, 0.5, 1.0]; x = np.arange(3); w = 0.15
for i, (k, lab, col) in enumerate((("cape", "always Cape", G1), ("lbany", "land bridge whenever possible", "#d8a35d"), ("stopcape", "stopping, Cape only", "#9bb7d4"),
                                    ("timeout", "tuned timeout + queue", B1), ("forecast", "forecast + queue", "#1b4f8a"), ("hind", "duration hindsight", G2))):
    ax.bar(x + (i - 2.5) * w, [min(N["liner"][cc][k], 160) for cc in caps], w, label=lab, color=col)
ax.set_xticks(x); ax.set_xticklabels([f"rail capacity {cc} ship-loads/week" for cc in caps]); ax.set_ylabel("extra cost, 200 shifted real calendars"); ax.legend(fontsize=6.5, ncol=3)
plt.tight_layout(); plt.savefig(OUT + "figs/fig_liner.png", dpi=200); plt.close()
json.dump(N, open(OUT + "numbers2.json", "w"), indent=1, default=float); print(json.dumps(N["liner"], indent=1, default=float))
