import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import itertools, numpy as np, pickle, sys
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_policies import dual_index, mpc, perfect_info_bound
VAL = [weekly(s) for s in LF.calendars(20, 5000)]; TEST = [weekly(s) for s in LF.calendars(60, 0)]
GRID = list(itertools.product((2, 2.5, 3, 3.5, 4, 4.5, 5, 6), (4, 5, 5.5, 6, 6.5, 7, 8, 9), (0.1, 0.3, 0.6, 1e9)))
def val_cost(g): return np.mean([run(ECR(rs, hz, 100 + i), dual_index(*g)) for i, (rs, hz) in enumerate(VAL)])
def test_one(arg):
    i, BEST = arg; rs, hz = TEST[i]
    return dict(sea=run(ECR(rs, hz, i), dual_index(0, 8)), di=run(ECR(rs, hz, i), dual_index(*BEST)), mpc=run(ECR(rs, hz, i), mpc(12)),
                pi=perfect_info_bound(ECR(rs, hz, i)))
if __name__ == "__main__":
    with Pool(14) as p: v = p.map(val_cost, GRID)
    BEST = GRID[int(np.argmin(v))]; print("tuned (sf, ss, feed_gap) =", BEST, flush=True)
    with Pool(14) as p: R = p.map(test_one, [(i, BEST) for i in range(len(TEST))])
    pickle.dump(dict(best=BEST, res=R), open("ecr_headroom.pkl", "wb"))
    a = {k: np.array([r[k] for r in R]) for k in R[0]}; rng = np.random.default_rng(0)
    def ci(x): b = rng.integers(0, len(x), (2000, len(x))); return np.percentile(x[b].mean(1), [2.5, 97.5])
    for k in a: print(f"{k:4s} {a[k].mean():9.1f}")
    for k in ("mpc", "pi"):
        d = a["di"] - a[k]; lo, hi = ci(d); print(f"dual index minus {k}: {100*d.mean()/a['di'].mean():+.1f}% of dual index [{100*lo/a['di'].mean():+.1f}, {100*hi/a['di'].mean():+.1f}]; MPC better on {np.mean(a['mpc']<a['di'])*100:.0f}% of calendars" if k=="mpc" else f"dual index minus {k}: {100*d.mean()/a['di'].mean():+.1f}%")
