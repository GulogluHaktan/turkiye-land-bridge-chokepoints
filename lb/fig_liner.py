"""Figure: liner service, mean extra cost by rail capacity.
Values are the means printed by liner_fix2.py; bars above 160 are cut."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
_os.makedirs(ROOT + "/figures/figs", exist_ok=True)
import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
caps=[0.25,0.5,1.0]; D={"always Cape":[77.62]*3,"land bridge whenever possible":[1256.4,567.4,43.8],"tuned timeout (never wait)":[70.79,61.73,43.82],"forecast rule":[71.15,62.04,43.97]}
cols=["#7a7a7a","#d8a35d","#2a6fbb","#1b4f8a"]; x=np.arange(3); w=0.2
fig,ax=plt.subplots(figsize=(7.2,2.8))
for i,(k,v) in enumerate(D.items()): ax.bar(x+(i-1.5)*w,[min(a,160) for a in v],w,label=k,color=cols[i])
ax.set_xticks(x); ax.set_xticklabels([f"capacity {c} ship-loads/week" for c in caps]); ax.set_ylabel("extra cost, 200 joint calendars"); ax.legend(fontsize=7,ncol=2)
plt.tight_layout(); plt.savefig(ROOT + "/figures/figs/fig_liner.png",dpi=200); plt.close()
