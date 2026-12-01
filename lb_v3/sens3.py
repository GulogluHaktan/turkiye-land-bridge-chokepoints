"""Sensitivity of the liner result on the joint calendars (review round 2, P2): capacity 0.5, Development Road;
rules re-tuned in each case; timeout and forecast rules vs always Cape."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import calendars2 as C2, liner_env as LE
from shipment_replay import costs
from single2 import surv_km, stop_rule
L3 = pd.read_csv("event_library_v3.csv"); OOS = L3[~L3.chokepoint.isin(["Suez Canal", "Bab el-Mandeb Strait", "Strait of Hormuz"])]
def run(params, f, states):
    out = []
    for st in states: e = LE.LinerEnv(mode="replay", params=params); e.reset(states=st); out.append(e.run(f))
    return np.array(out)
test = C2.calendars(200, 0); val = C2.calendars(50, 5000)
CASES = {"base": {}}
for be in (15.0, 40.0):
    C = costs(break_even=be); CASES[f"break-even {int(be)} d"] = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
for lb in (0.23, 0.51): CASES[f"land-bridge extra cost {lb}"] = dict(LB_EXTRA=lb)
C = costs(d_cape=14.0); CASES["Cape +14 d"] = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
C = costs(time_share=0.15); CASES["time share 0.15"] = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
C = costs(time_share=0.50); CASES["time share 0.50"] = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
for nm, extra in CASES.items():
    p = dict(LE.P, RAIL_CAP=0.5, EMPTY_COST=0.08, **extra); Sg = surv_km(OOS.days, OOS.censored)
    wc = stop_rule(Sg, dict(divert=p["CAPE_EXTRA"], wait_day=p["WAIT_DAY"])); wl = stop_rule(Sg, dict(divert=p["LB_EXTRA"], wait_day=p["WAIT_DAY"]))
    fore = lambda q: (lambda e, o: ((0 if wl[min(e.eRS[e.t], 400)] else 2) if (not e.st["HZ"][e.t] and e.queue < q) else (0 if wc[min(e.eRS[e.t], 400)] else 1)))
    tout = lambda K, q: (lambda e, o: 0 if e.eRS[e.t] < K else (2 if (not e.st["HZ"][e.t] and e.queue < q) else 1))
    qs = (0.0, 0.1, 0.25, 0.5, 1.0, np.inf)
    qf = min(qs, key=lambda q: run(p, fore(q), val).mean()); kq = min(itertools.product((0, 3, 7, 14, 21), qs), key=lambda x: run(p, tout(*x), val).mean())
    cape = run(p, lambda e, o: 1, test).mean(); fr = run(p, fore(qf), test).mean(); to = run(p, tout(*kq), test).mean()
    print(f"{nm:28s} | forecast {100*(fr-cape)/cape:+6.1f}% | timeout (K*={kq[0]}) {100*(to-cape)/cape:+6.1f}%", flush=True)
