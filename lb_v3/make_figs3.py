"""Figures and numbers for the land-bridge paper (final framing)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, json, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = ROOT + "/figures/"; N = {}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
# value map heatmap
R = pickle.load(open("lb_map.pkl", "rb")); L = sorted({r["lbx"] for r in R}); C = sorted({r["cap"] for r in R})
M = np.array([[100 * (r["rule"] - r["cape"]) / r["cape"] for c in C for r in R if r["lbx"] == l and r["cap"] == c] for l in L])
G = np.array([[100 * (r["rule"] - r["lp"]) / r["rule"] for c in C for r in R if r["lbx"] == l and r["cap"] == c] for l in L])
N["map"] = dict(lbx=L, cap=C, saving=M.round(1).tolist(), gap=G.round(1).tolist())
fig, ax = plt.subplots(figsize=(5.4, 3.0)); im = ax.imshow(-M, cmap="Blues", aspect="auto", vmin=0, vmax=50)
for i in range(len(L)):
    for j in range(len(C)): ax.text(j, i, f"{M[i, j]:+.1f}%", ha="center", va="center", fontsize=8, color="white" if -M[i, j] > 25 else "black")
ax.set_xticks(range(len(C))); ax.set_xticklabels(["0.06\n(current)", "0.25", "0.5\n(planned)", "1.0\n(DR proj.)"])
ax.set_yticks(range(len(L))); ax.set_yticklabels([f"{l:.2f}" for l in L]); ax.set_xlabel("rail capacity of the land bridge (ship-loads per week)")
ax.set_ylabel("extra cost of the land bridge"); plt.colorbar(im, ax=ax, label="saving vs always Cape (%)")
plt.tight_layout(); plt.savefig(OUT + "figs/fig_map.png", dpi=200); plt.close()
# ECR headroom decomposition
H = pickle.load(open("ecr_headroom.pkl", "rb")); a = {k: np.array([r[k] for r in H["res"]]) for k in H["res"][0]}
H2 = pickle.load(open("ecr_headroom2.pkl", "rb")); b = {k: np.array([r[k] for r in H2["res"]]) for k in H2["res"][0]}
rl_p = np.mean([pickle.load(open(f"results_ecr_rl2/mpc_{s}.pkl", "rb"))["test"] for s in range(5)], 0)
rl_r = np.mean([pickle.load(open(f"results_ecr_rl3/mpc_{s}.pkl", "rb"))["test"] for s in range(3)], 0)
rl_d = [pickle.load(open(f"results_ecr_rl2/di_{s}.pkl", "rb"))["test"].mean() for s in range(5)]
N["ecr_poisson"] = dict(sea=float(a["sea"].mean()), rule=float(a["di"].mean()), mpc=float(a["mpc"].mean()), mpc_foresight26=9765.6, pi=float(a["pi"].mean()),
                        rl_over_mpc=float(rl_p.mean()), rl_over_rule_seeds=[float(x) for x in rl_d])
N["ecr_real"] = dict(rule=float(b["static"].mean()), seas=float(b["seas"].mean()), seas_ar=float(b["seas_ar"].mean()), mpc=float(b["mpc_flat"].mean()),
                     mpc_seas=float(b["mpc_seas"].mean()), pi=float(b["pi"].mean()), rl_over_mpc=float(rl_r.mean()))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k, (d, lab) in enumerate(((N["ecr_poisson"], "Poisson demand"), (N["ecr_real"], "real Shanghai/Singapore demand"))):
    keys = ["rule", "mpc", "rl_over_mpc", "pi"]; names = ["tuned rule", "MPC", "RL over MPC", "perfect info"]
    if "mpc_foresight26" in d: keys.insert(3, "mpc_foresight26"); names.insert(3, "MPC + 26-wk\nforesight")
    v = [d[x] for x in keys]; ax[k].bar(range(len(v)), v, color=["#7a7a7a", "#2a6fbb", "#1b4f8a", "#9bb7d4", "#2e8b57"][:len(v)])
    ax[k].set_ylim(min(v) * 0.95, max(v) * 1.01); ax[k].set_xticks(range(len(v))); ax[k].set_xticklabels(names, fontsize=6.5); ax[k].set_title(lab, fontsize=8)
ax[0].set_ylabel("cost over 60 calendars")
plt.tight_layout(); plt.savefig(OUT + "figs/fig_ecr.png", dpi=200); plt.close()
json.dump(N, open(OUT + "numbers3.json", "w"), indent=1); print(json.dumps(N, indent=1)[:2500])
