"""Network ablation (review round 5): where does MPC's advantage over the tuned rule come from? Variants: base, no land
bridge (LB_CAP=0), no feeder (feeder cost 10 per box), neither. Rule re-tuned per variant (192 combinations, 20 validation
calendars); rule and MPC tested on the 60 joint test calendars, Poisson demand."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, itertools, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_policies import dual_index, mpc
VAL = [weekly(s) for s in LF.calendars(20, 5000)]; TEST = [weekly(s) for s in LF.calendars(60, 0)]
GRID = list(itertools.product((2, 2.5, 3, 3.5, 4, 4.5, 5, 6), (4, 5, 5.5, 6, 6.5, 7, 8, 9), (0.1, 0.3, 0.6, 1e9)))
VARS = {"base": {}, "no land bridge": {"LB_CAP": 0.0}, "no feeder": {"FEEDER": 10.0}, "neither": {"LB_CAP": 0.0, "FEEDER": 10.0}}
def val_cost(a): v, g = a; return np.mean([run(ECR(rs, hz, 100 + i, params=VARS[v]), dual_index(*g)) for i, (rs, hz) in enumerate(VAL)])
def test_one(a):
    v, g, i = a; rs, hz = TEST[i]
    return run(ECR(rs, hz, i, params=VARS[v]), dual_index(*g)), run(ECR(rs, hz, i, params=VARS[v]), mpc(12))
if __name__ == "__main__":
    out = {}
    with Pool(14) as p:
        for v in VARS:
            vc = p.map(val_cost, [(v, g) for g in GRID]); g = GRID[int(np.argmin(vc))]
            r = np.array(p.map(test_one, [(v, g, i) for i in range(60)])); out[v] = dict(best=g, rule=r[:, 0], mpc=r[:, 1])
            print(f"{v:15s} tuned {g} | rule {r[:,0].mean():.1f} | MPC {r[:,1].mean():.1f} | MPC vs rule {100*(r[:,1].mean()-r[:,0].mean())/r[:,0].mean():+.2f}% (better on {100*np.mean(r[:,1]<r[:,0]):.0f}%)", flush=True)
    pickle.dump(out, open("ecr_ablation.pkl", "wb"))
