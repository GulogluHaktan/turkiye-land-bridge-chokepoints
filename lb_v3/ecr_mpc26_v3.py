"""MPC with a 26-week horizon and persistence forecast (control for the foresight run) on the joint test calendars (Poisson and real demand)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_policies import mpc
from ecr_demand import IDX
TEST = [weekly(s) for s in LF.calendars(60, 0)]
def one(a):
    i, real = a; rs, hz = TEST[i]
    return run(ECR(rs, hz, seed=i, index=IDX if real else None), mpc(26))
if __name__ == "__main__":
    with Pool(12) as p: po = p.map(one, [(i, False) for i in range(60)]); re = p.map(one, [(i, True) for i in range(60)])
    pickle.dump(dict(poisson=po, real=re), open("ecr_mpc26_v3.pkl", "wb")); print("mpc26 poisson", np.mean(po), "real", np.mean(re))
