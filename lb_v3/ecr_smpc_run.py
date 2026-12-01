import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_demand import IDX
from ecr_smpc import smpc
TEST = [weekly(s) for s in LF.calendars(60, 0)]
def one(a):
    i, real = a; rs, hz = TEST[i]
    return run(ECR(rs, hz, i, index=IDX if real else None), smpc(12, 12, use_forecast=False, seed=i))
if __name__ == "__main__":
    with Pool(10) as p:
        P = p.map(one, [(i, False) for i in range(60)]); R = p.map(one, [(i, True) for i in range(60)])
    pickle.dump(dict(poisson=P, real=R), open("ecr_smpc.pkl", "wb"))
    H = pickle.load(open("ecr_headroom.pkl", "rb")); a = {k: np.array([r[k] for r in H["res"]]) for k in H["res"][0]}
    H2 = pickle.load(open("ecr_headroom2.pkl", "rb")); b = {k: np.array([r[k] for r in H2["res"]]) for k in H2["res"][0]}
    P = np.array(P); R = np.array(R)
    print(f"Poisson: rule {a['di'].mean():.1f} MPC {a['mpc'].mean():.1f} stochastic MPC {P.mean():.1f} ({100*(P.mean()-a['mpc'].mean())/a['mpc'].mean():+.2f}% vs MPC; better on {np.mean(P<a['mpc'])*100:.0f}%) PI {a['pi'].mean():.1f}")
    print(f"real demand: rule {b['static'].mean():.1f} MPC {b['mpc_flat'].mean():.1f} stochastic MPC {R.mean():.1f} ({100*(R.mean()-b['mpc_flat'].mean())/b['mpc_flat'].mean():+.2f}% vs MPC; better on {np.mean(R<b['mpc_flat'])*100:.0f}%) PI {b['pi'].mean():.1f}")
