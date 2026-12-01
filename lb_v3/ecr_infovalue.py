import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import numpy as np, pickle, sys
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_policies import mpc, mpc_oracle
TEST = [weekly(s) for s in LF.calendars(60, 0)]
def one(i):
    rs, hz = TEST[i]
    return dict(mpc=run(ECR(rs, hz, i), mpc(12)), mpc_or12=run(ECR(rs, hz, i), mpc_oracle(12)), mpc_or26=run(ECR(rs, hz, i), mpc_oracle(26)))
if __name__ == "__main__":
    with Pool(6) as p: R = p.map(one, range(60))
    H = pickle.load(open("ecr_headroom.pkl", "rb")); a = {k: np.array([r[k] for r in H["res"]]) for k in H["res"][0]}
    b = {k: np.array([r[k] for r in R]) for k in R[0]}
    print(f"tuned rule {a['di'].mean():.1f} | MPC persistence {b['mpc'].mean():.1f} | MPC with disruption foresight 12 wk {b['mpc_or12'].mean():.1f} | 26 wk {b['mpc_or26'].mean():.1f} | perfect info {a['pi'].mean():.1f}")
    gap = a["di"].mean() - a["pi"].mean()
    print(f"share of the rule-to-perfect-info gap: persistence MPC {100*(a['di'].mean()-b['mpc'].mean())/gap:.0f}%, disruption foresight (26 wk) {100*(a['di'].mean()-b['mpc_or26'].mean())/gap:.0f}%")
