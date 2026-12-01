"""Overlap axis (review round 3): Hormuz closure placed so that it covers a target share of the Red Sea disruption days
(0 = outside the Red Sea crisis with the documented length; 0.125, 0.248 = documented, 0.5, 0.75 inside the main Red Sea
interval). Development Road (needs Hormuz) vs Middle Corridor (independent); tuned split rule, 60 test / 30 validation calendars."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb")
from multiprocessing import Pool
import calendars2 as C2
import lb_map2 as M
LDOC = sum(e - s for s, e, c in C2.HZ_DOC)
def make(n, seed0, target):
    out = []
    for k, st in enumerate(C2.calendars(n, seed0, "documented")):
        rng = np.random.default_rng(10_000 + seed0 + k); rs = st["RS"]; hz = np.zeros_like(rs); T = len(rs)
        d = np.diff(np.r_[0, rs.astype(int), 0]); starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
        i = int(np.argmax(ends - starts)); s, e = starts[i], ends[i]
        if target == 0:
            for _ in range(10000):
                a = int(rng.integers(0, T - LDOC))
                if not rs[a:a + LDOC].any(): hz[a:a + LDOC] = True; break
        else:
            L = min(e - s, int(round(target * rs.sum()))); a = int(rng.integers(s, e - L + 1)); hz[a:a + L] = True
        out.append({"RS": rs, "HZ": hz})
    return out
def cell(a):
    target, corr, lbx, teu = a
    M.TEST = make(60, 0, target); M.VAL = make(30, 5000, target); M.REAL = M.TEST[0]
    r = M.cell((corr, lbx, teu, 12000)); r["target"] = target
    r["overlap"] = float(np.mean([np.sum(c["RS"] & c["HZ"]) / c["RS"].sum() for c in M.TEST])); return r
if __name__ == "__main__":
    cells = [(t, c, l, teu) for t in (0.0, 0.125, 0.248, 0.5, 0.75) for (c, l) in (("DR", 0.12), ("DR", 0.23), ("MC", 0.23)) for teu in (3000, 15000)]
    with Pool(10) as p: R = p.map(cell, cells)
    pickle.dump(R, open("overlap_axis.pkl", "wb"))
    for r in R: print(f"overlap {100*r['overlap']:5.1f}% | {r['corr']} {r['lbx']:.2f} {r['teu']:5d}: saving vs Cape {100*(r['cape']-r['rule'])/r['cape']:.1f}%", flush=True)
