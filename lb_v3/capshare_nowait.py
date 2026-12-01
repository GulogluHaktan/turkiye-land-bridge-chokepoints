"""Captured share against the no-wait perfect-information bound (review round 2, P3): the split rule cannot wait, so it is
compared with an LP that also may not wait (land bridge or Cape on arrival only). Uses the stored rule results of lb_map2."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import calendars2 as C2
from lp_bound2 import bound
TEST = C2.calendars(60, 0, "documented")
def one(r):
    base = dict(RAIL_CAP=r["cap"], EMPTY_COST=0.08, LB_EXTRA=r["lbx"], LB_NEEDS_HZ=(r["corr"] == "DR"))
    lp0 = np.mean([bound(st, base, allow_wait=False) for st in TEST]); r = dict(r); r["lp_nowait"] = lp0
    r["captured_nowait"] = (r["cape"] - r["rule"]) / (r["cape"] - lp0) if r["cape"] - lp0 > 1e-6 else np.nan
    return r
if __name__ == "__main__":
    R = pickle.load(open("lb_map2_documented.pkl", "rb"))
    with Pool(8) as p: R2 = p.map(one, R)
    pickle.dump(R2, open("lb_map2_documented_nowait.pkl", "wb"))
    for r in R2:
        print(f"{r['corr']} {r['lbx']:.2f} {r['teu']:5d} {r['vs']}: captured vs bound with waiting {100*r['captured']:.0f}% | vs no-wait bound {100*r['captured_nowait']:.0f}%" if r['captured']==r['captured'] else f"{r['corr']} {r['lbx']:.2f} {r['teu']} {r['vs']}: n/a")
