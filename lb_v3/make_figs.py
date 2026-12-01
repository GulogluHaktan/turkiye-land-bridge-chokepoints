"""Figures, tables and a numbers file for the land-bridge paper, all computed from the stored results."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from survival import km
from shipment_replay import costs
from allevents_replay import evaluate as ev_all
from tuned_rule import rule_q, run as run_rule
from robust import shifted
from rules2 import rule2, evaluate as ev2
from liner_env2 import service_params
OUT = ROOT + "/figures/paper2/"; N = {}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
B1, R1, G1 = "#2a6fbb", "#c0392b", "#7a7a7a"
rng = np.random.default_rng(0)
def ci(x): b = rng.integers(0, len(x), (2000, len(x))); return [float(v) for v in np.percentile(x[b].mean(1), [2.5, 97.5])]
lib = pd.read_csv("event_library_drop70.csv"); d = lib.days.values.astype(float); c = lib.censored.values.astype(bool)
t, S = km(d, c); H = 365
Sg = np.array([S[t <= g][-1] if (t <= g).any() else 1.0 for g in range(H + 2)])
mrl = [float(Sg[e + 1:H + 1].sum() / Sg[e]) for e in range(0, 61)]
N["events"] = dict(n=int(len(lib)), censored=int(c.sum()), chokepoints=int(lib.chokepoint.nunique()), S7=float(Sg[7]), S30=float(Sg[30]),
                   mrl={e: round(mrl[e], 1) for e in (0, 7, 14, 30)}, n_at={e: int((d > e).sum()) for e in (0, 7, 14, 30)})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
ax[0].step(range(H + 2), Sg, where="post", color=B1); ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlabel("days since onset"); ax[0].set_ylabel("share still disrupted (Kaplan-Meier)")
ax[1].plot(range(61), mrl, color=B1); ax[1].axhline(25, ls="--", color=R1, lw=1); ax[1].text(40, 27, "break-even 25 d", color=R1, fontsize=7)
ax[1].set_xlabel("elapsed disruption (days)"); ax[1].set_ylabel("mean remaining (days, cap 365)")
plt.tight_layout(); plt.savefig(OUT + "figs/fig_survival.png", dpi=200); plt.close()
# single shipment, all events leave-one-out
C = costs(); df = ev_all(lib, C); piv = df.pivot_table(index="event", columns="policy", values="cost"); reg = piv.sub(piv["hindsight"], axis=0)
N["single"] = {p: dict(cost=float(piv[p].mean()), regret=float(reg[p].mean()), ci=ci(reg[p].values)) for p in piv.columns}
N["single"]["gap_closed"] = float(1 - reg["elapsed-time stopping"].mean() / reg["always divert"].mean())
# liner, one service: shifted calendars, tuned rule vs PPO
rob = pickle.load(open("robust_shifted.pkl", "rb")); cals = [shifted(s) for s in range(200)]; N["liner"] = {}
for cap in (0.25, 0.5, 1.0):
    params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); tr = run_rule(params, rule_q(params, 0.25), states=cals)
    get = lambda k: np.array([r[k] for cc, sd, r in rob if cc == cap])
    ppo_u = np.mean([get(f"guided PPO seed {s}") for s in range(3)], 0); untuned = get("stopping + rail-queue aware (forecast)")
    tuned_ppo = np.mean([pickle.load(open(f"results_tuned/cap{cap}_{s}.pkl", "rb"))["cal"] for s in range(3)], 0) if cap < 1 else None
    N["liner"][cap] = dict(cape=float(get("always Cape").mean()), untuned_rule=float(untuned.mean()), tuned_rule=float(tr.mean()),
                           hindsight=float(get("hindsight on RS duration (approx. bound)").mean()),
                           ppo_vs_untuned=float((ppo_u.mean() - untuned.mean()) / untuned.mean()), ppo_vs_untuned_ci=[v / untuned.mean() for v in ci(ppo_u - untuned)],
                           ppo_untunedguide_vs_tuned=float((ppo_u.mean() - tr.mean()) / tr.mean()),
                           ppo_tunedguide_vs_tuned=None if tuned_ppo is None else float((tuned_ppo.mean() - tr.mean()) / tr.mean()),
                           ppo_tunedguide_ci=None if tuned_ppo is None else [v / tr.mean() for v in ci(tuned_ppo - tr)],
                           rule_vs_cape=float((tr.mean() - get("always Cape").mean()) / get("always Cape").mean()))
fig, ax = plt.subplots(figsize=(7.2, 2.8)); caps = [0.25, 0.5, 1.0]; w = 0.2; x = np.arange(3)
for i, (k, lab, col) in enumerate((("cape", "always Cape", G1), ("untuned_rule", "forecast rule, untuned", "#9bb7d4"), ("tuned_rule", "forecast rule, tuned", B1), ("hindsight", "hindsight (approx.)", "#2e8b57"))):
    ax.bar(x + (i - 1.5) * w, [N["liner"][cc][k] for cc in caps], w, label=lab, color=col)
ax.set_xticks(x); ax.set_xticklabels([f"rail capacity {cc}" for cc in caps]); ax.set_ylabel("extra cost, 200 shifted real calendars"); ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(OUT + "figs/fig_liner.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(5.0, 2.6))
vals = [100 * N["liner"][cc]["ppo_vs_untuned"] for cc in caps]; vals2 = [100 * N["liner"][cc]["ppo_untunedguide_vs_tuned"] for cc in caps]
vals3 = [100 * (N["liner"][cc]["ppo_tunedguide_vs_tuned"] or 0) for cc in caps]
ax.bar(x - 0.25, vals, 0.25, label="PPO vs untuned rule", color="#9bb7d4"); ax.bar(x, vals2, 0.25, label="same PPO vs tuned rule", color=R1); ax.bar(x + 0.25, vals3, 0.25, label="PPO guided by tuned rule vs tuned rule", color=B1)
ax.axhline(0, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels([f"cap {cc}" for cc in caps]); ax.set_ylabel("cost change (%)"); ax.legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(OUT + "figs/fig_rl_baseline.png", dpi=200); plt.close()
# two-service model
S2 = service_params(); N["two"] = {}
for cap, q in ((0.25, (0.0, 0.25, 0.0)), (0.5, (0.0, 0.5, 0.0))):
    tr = ev2(rule2(S2, *q), dict(RAIL_CAP=cap), states=cals); cape = ev2(lambda e, o: 1, dict(RAIL_CAP=cap), states=cals)
    tt = ev2(rule2(S2, *q), dict(RAIL_CAP=cap), seeds=range(1000, 1300))
    res = {}
    for g in ("guided", "plain"):
        L = [pickle.load(open(f"results_rl3bc/cap{cap}_{g}_{s}.pkl", "rb")) for s in range(3)]
        res[g] = dict(test=[float((r["syn"].mean() - tt.mean()) / tt.mean()) for r in L], cal=[float((r["cal"].mean() - tr.mean()) / tr.mean()) for r in L], picked=[r["picked_step"] for r in L])
        L0 = [pickle.load(open(f"results_rl2svc/cap{cap}_{g}_{s}.pkl", "rb")) for s in range(3)]
        res[g + "_scratch"] = dict(test=[float((r["syn"].mean() - tt.mean()) / tt.mean()) for r in L0])
    N["two"][cap] = dict(tuned=q, rule_test=float(tt.mean()), rule_cal=float(tr.mean()), cape_cal=float(cape.mean()), rl=res)
json.dump(N, open(OUT + "numbers.json", "w"), indent=1, default=str); print(json.dumps(N, indent=1, default=str)[:3000])
