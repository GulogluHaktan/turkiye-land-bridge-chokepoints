"""Figure: saving of the split rule vs the Hormuz-Red Sea overlap (needs overlap_axis.pkl from overlap_axis.py)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
_os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs(ROOT + "/figures/figs", exist_ok=True)
import pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
R=pickle.load(open("overlap_axis.pkl","rb")); fig,axs=plt.subplots(1,2,figsize=(7.2,3.0))
for ax,teu in zip(axs,(3000,15000)):
    for (c,l),col,ls in ((("DR",0.12),"#1b4f8a","-"),(("DR",0.23),"#2a6fbb","--"),(("MC",0.23),"#c0392b","-")):
        pts=sorted((r["overlap"],100*(r["cape"]-r["rule"])/r["cape"]) for r in R if r["corr"]==c and r["lbx"]==l and r["teu"]==teu)
        ax.plot([100*p[0] for p in pts],[p[1] for p in pts],ls,marker="o",color=col,label=f"{'Development Road' if c=='DR' else 'Middle Corridor'}, extra cost {l}")
    ax.set_ylim(bottom=0); ax.set_xlim(-3,78); ax.axvline(24.8,color="k",lw=.6,ls=":")
    ax.annotate("documented 2026 closure",xy=(24.8,ax.get_ylim()[1]*0.97),xytext=(28,ax.get_ylim()[1]*0.97),fontsize=6,va="top")
    ax.set_xlabel("Hormuz closure days / Red Sea disruption days (%)"); ax.set_title(f"{teu:,} TEU/week, 12,000 TEU vessel",fontsize=8); ax.grid(alpha=.25)
axs[0].set_ylabel("saving vs always Cape (%)"); axs[1].legend(fontsize=6.3,loc="lower left")
fig.tight_layout(w_pad=2.5); plt.savefig(ROOT + "/figures/figs/fig_overlap.png",dpi=200); print("ok")
