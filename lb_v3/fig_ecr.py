"""Figure: empty-container network, cost by policy (needs the result files of run_all_v3.sh)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
_os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs(ROOT + "/figures/figs", exist_ok=True)
import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
H=pickle.load(open("ecr_headroom.pkl","rb")); a={k:np.array([r[k] for r in H["res"]]) for k in H["res"][0]}
H2=pickle.load(open("ecr_headroom2.pkl","rb")); b={k:np.array([r[k] for r in H2["res"]]) for k in H2["res"][0]}
S=pickle.load(open("ecr_smpc.pkl","rb"))
rlp=np.mean([pickle.load(open(f"results_ecr_rl2/mpc_{s}.pkl","rb"))["test"] for s in range(5)],0); rlr=np.mean([pickle.load(open(f"results_ecr_rl3/mpc_{s}.pkl","rb"))["test"] for s in range(3)],0)
sc=np.mean([pickle.load(open(f"results_ecr_scratch/scratch_{s}.pkl","rb"))["test"] for s in range(3)],0)
print("smpc", np.mean(S["poisson"]), np.mean(S["real"]))
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9),gridspec_kw={"width_ratios":[6,5]})
cols=["#7a7a7a","#9b59b6","#2a6fbb","#1b4f8a","#c0392b","#2e8b57"]
for k,(vals,labs,lab) in enumerate((([a["di"].mean(),sc.mean(),a["mpc"].mean(),rlp.mean(),np.mean(S["poisson"]),a["pi"].mean()],["tuned\nrule","RL from\nscratch","MPC","RL over\nMPC","stochastic\nMPC","perfect\ninfo"],"Poisson demand"),
                                   ([b["static"].mean(),b["mpc_flat"].mean(),rlr.mean(),np.mean(S["real"]),b["pi"].mean()],["tuned\nrule","MPC","RL over\nMPC","stochastic\nMPC","perfect\ninfo"],"real Shanghai/Singapore demand"))):
    c=cols if k==0 else [cols[0]]+cols[2:]
    ax[k].bar(range(len(vals)),vals,color=c); ax[k].set_ylim(min(vals)*0.95,max(vals)*1.01)
    ax[k].set_xticks(range(len(vals))); ax[k].set_xticklabels(labs,fontsize=6.3); ax[k].set_title(lab,fontsize=8)
ax[0].set_ylabel("cost over 60 joint calendars"); plt.tight_layout(); plt.savefig(ROOT + "/figures/figs/fig_ecr.png",dpi=200); print("ok")
