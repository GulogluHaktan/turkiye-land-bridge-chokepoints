"""Liner policy comparison on the joint calendars (documented Hormuz), library v3, forecaster fitted out of sample
(episodes of other chokepoints), Development Road (extra cost 0.12), capacities 0.25 / 0.5 / 1.0 ship-loads per week."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import calendars2 as C2, liner_env as LE
from single2 import surv_km, stop_rule
from lp_bound2 import bound
L3 = pd.read_csv("event_library_v3.csv"); OOS = L3[~L3.chokepoint.isin(["Suez Canal", "Bab el-Mandeb Strait", "Strait of Hormuz"])]
def run(params, f, states):
    out = []
    for st in states: e = LE.LinerEnv(mode="replay", params=params); e.reset(states=st); out.append(e.run(f))
    return np.array(out)
if __name__ == "__main__":
    test = C2.calendars(200, 0); val = C2.calendars(50, 5000); rng = np.random.default_rng(0)
    def ci(x): b = rng.integers(0, len(x), (2000, len(x))); return np.percentile(x[b].mean(1), [2.5, 97.5])
    for cap in (0.25, 0.5, 1.0):
        p = dict(LE.P, RAIL_CAP=cap, EMPTY_COST=0.08); Sg = surv_km(OOS.days, OOS.censored)
        wc = stop_rule(Sg, dict(divert=p["CAPE_EXTRA"], wait_day=p["WAIT_DAY"])); wl = stop_rule(Sg, dict(divert=p["LB_EXTRA"], wait_day=p["WAIT_DAY"]))
        fore = lambda q: (lambda e, o: ((0 if wl[min(e.eRS[e.t], 400)] else 2) if (not e.st["HZ"][e.t] and e.queue < q) else (0 if wc[min(e.eRS[e.t], 400)] else 1)))
        tout = lambda K, q: (lambda e, o: 0 if e.eRS[e.t] < K else (2 if (not e.st["HZ"][e.t] and e.queue < q) else 1))
        qs = (0.0, 0.1, 0.25, 0.5, 1.0, np.inf)
        qf = min(qs, key=lambda q: run(p, fore(q), val).mean()); kq = min(itertools.product((0, 3, 7, 14, 21), qs), key=lambda x: run(p, tout(*x), val).mean())
        cape = run(p, lambda e, o: 1, test); lbany = run(p, lambda e, o: 2 if not e.st["HZ"][e.t] else 1, test)
        fr = run(p, fore(qf), test); to = run(p, tout(*kq), test)
        lp = np.array([bound(st, dict(RAIL_CAP=cap, EMPTY_COST=0.08)) for st in test[:60]])
        lo, hi = ci(fr - to)
        print(f"cap {cap}: Cape {cape.mean():.2f} | land bridge whenever possible {lbany.mean():.1f} | timeout (K*={kq[0]}, q*={kq[1]}) {to.mean():.2f} ({100*(to.mean()-cape.mean())/cape.mean():+.1f}%) | forecast (q*={qf}) {fr.mean():.2f} ({100*(fr.mean()-to.mean())/to.mean():+.2f}% vs timeout [{100*lo/to.mean():+.2f},{100*hi/to.mean():+.2f}]) | whole-vessel timeout vs LP (60 cal.) {100*(to[:60].mean()-lp.mean())/lp.mean():+.1f}% above bound", flush=True)
