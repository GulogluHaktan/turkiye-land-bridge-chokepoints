import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import itertools, numpy as np, pickle, sys
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from ecr import ECR, weekly, run
from ecr_demand import IDX
from ecr_policies import dual_index, dual_index_seasonal, mpc, mpc_seasonal, perfect_info_bound
VAL = [weekly(s) for s in LF.calendars(20, 5000)]; TEST = [weekly(s) for s in LF.calendars(60, 0)]
G1 = list(itertools.product((2, 2.5, 3, 3.5, 4, 4.5, 5, 6), (4, 5, 5.5, 6, 6.5, 7, 8), (0.1, 0.3, 1e9)))
def v_static(g): return np.mean([run(ECR(rs, hz, 100 + i, index=IDX), dual_index(*g)) for i, (rs, hz) in enumerate(VAL)])
def v_seas(g): return np.mean([run(ECR(rs, hz, 100 + i, index=IDX), dual_index_seasonal(*g)) for i, (rs, hz) in enumerate(VAL)])
def v_seas_ar(g): return np.mean([run(ECR(rs, hz, 100 + i, index=IDX), dual_index_seasonal(*g, use_ar=True)) for i, (rs, hz) in enumerate(VAL)])
def v_mpc(s): return np.mean([run(ECR(rs, hz, 100 + i, index=IDX), mpc_seasonal(12, True, s)) for i, (rs, hz) in enumerate(VAL[:10])])
def test_one(arg):
    i, gs, gse, gsa, sf = arg; rs, hz = TEST[i]; E = lambda: ECR(rs, hz, i, index=IDX)
    return dict(static=run(E(), dual_index(*gs)), seas=run(E(), dual_index_seasonal(*gse)), seas_ar=run(E(), dual_index_seasonal(*gsa, use_ar=True)),
                mpc_flat=run(E(), mpc(12)), mpc_seas=run(E(), mpc_seasonal(12, True, sf)), pi=perfect_info_bound(E()))
if __name__ == "__main__":
    with Pool(14) as p:
        gs = G1[int(np.argmin(p.map(v_static, G1)))]; gse = G1[int(np.argmin(p.map(v_seas, G1)))]; gsa = G1[int(np.argmin(p.map(v_seas_ar, G1)))]
        S = (0.9, 1.0, 1.1, 1.2, 1.3); sf = S[int(np.argmin(p.map(v_mpc, S)))]
    print("tuned:", gs, gse, gsa, "mpc safety", sf, flush=True)
    with Pool(14) as p: R = p.map(test_one, [(i, gs, gse, gsa, sf) for i in range(60)])
    pickle.dump(dict(params=(gs, gse, gsa, sf), res=R), open("ecr_headroom2.pkl", "wb"))
    a = {k: np.array([r[k] for r in R]) for k in R[0]}; best_rule = min(("static", "seas", "seas_ar"), key=lambda k: a[k].mean())
    for k in a: print(f"{k:9s} {a[k].mean():9.1f}  ({100*(a[k].mean()-a[best_rule].mean())/a[best_rule].mean():+.1f}% vs best rule '{best_rule}')")
