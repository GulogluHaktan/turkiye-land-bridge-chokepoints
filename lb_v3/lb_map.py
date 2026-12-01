"""Scenario map of the land-bridge value: extra cost of the land bridge (0.12 = Cipriani et al. 2026; 0.23-0.58 =
Mohseni et al. 2025 rail/sea chain-cost ratio 1.5-2.0 combined with a 40 % shorter transit and time share 0.3) x rail
capacity (0.06 = current Middle Corridor traffic, OECD 2025; 0.25-0.5 = planned terminals; 1.0 = Development Road
projection). Tuned split rule (fraction and queue threshold chosen on validation calendars) vs always Cape, and the
perfect-information LP bound. 60 test calendars."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import itertools, sys, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import liner_fix as LF
from lp_bound import bound
TEST = LF.calendars(60, 0); VAL = LF.calendars(30, 5000)
def cell(a):
    lbx, cap = a; params = dict(RAIL_CAP=cap, EMPTY_COST=0.08, LB_EXTRA=lbx); best = None
    for f, q in itertools.product(sorted(set([min(1.0, cap), min(1.0, 2 * cap), 0.5 * cap, 1.0])), (0.0, 0.1, 0.25, 0.5, 1.0)):
        pp = dict(params, SPLIT=f); r = lambda e, o, q=q: (3 if e.queue < q else 1) if not e.st["HZ"][e.t] else 1
        v = LF.run(pp, r, VAL).mean()
        if best is None or v < best[0]: best = (v, f, q)
    cape = LF.run(params, lambda e, o: 1, TEST).mean(); v0 = LF.run(params, lambda e, o: 1, VAL).mean()
    if best[0] >= v0: rule = cape; best = (v0, 0.0, 0.0)                    # never using the land bridge is allowed
    else:
        pp = dict(params, SPLIT=best[1]); rule = LF.run(pp, lambda e, o, q=best[2]: (3 if e.queue < q else 1) if not e.st["HZ"][e.t] else 1, TEST).mean()
    lb = np.mean([bound(st, params) for st in TEST])
    return dict(lbx=lbx, cap=cap, cape=cape, rule=rule, lp=lb, f=best[1], q=best[2])
if __name__ == "__main__":
    cells = list(itertools.product((0.12, 0.23, 0.35, 0.58), (0.06, 0.25, 0.5, 1.0)))
    with Pool(14) as p: R = p.map(cell, cells)
    pickle.dump(R, open("lb_map.pkl", "wb"))
    print("land-bridge extra cost | capacity | saving of the tuned split rule vs always Cape | gap to perfect-information bound")
    for r in R: print(f"  {r['lbx']:.2f} | {r['cap']:.2f} | {100*(r['rule']-r['cape'])/r['cape']:+6.1f}% | {100*(r['rule']-r['lp'])/r['rule']:4.1f}%  (split {r['f']}, q {r['q']})")
