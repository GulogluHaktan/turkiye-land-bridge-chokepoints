"""Land-bridge value map v2 (review round 2, items 1-3): joint shifted calendars (documented Hormuz closure), corridor
type (DR: Development Road, needs Hormuz open; MC: Middle Corridor, independent of Hormuz), capacity in TEU per week
available to the service, vessel size 12,000 or 15,000 TEU, land-bridge extra cost. Tuned split rule (fraction and queue
threshold on 30 validation calendars; never using the land bridge allowed) vs always Cape and the LP bound (v2).
Reports saving vs Cape and the share of the attainable saving captured: (Cape - rule) / (Cape - LP)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import itertools, sys, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import calendars2 as C2, liner_env as LE
from lp_bound2 import bound
HZSET = sys.argv[1] if len(sys.argv) > 1 else "documented"
TEST = C2.calendars(60, 0, HZSET); VAL = C2.calendars(30, 5000, HZSET); REAL = C2.real_record(HZSET)
def run(params, f, states):
    out = []
    for st in states:
        e = LE.LinerEnv(mode="replay", params=params); e.reset(states=st); out.append(e.run(f))
    return np.array(out)
def split_rule(q, needs):
    return lambda e, o: (3 if e.queue < q else 1) if ((not e.st["HZ"][e.t]) or not needs) else 1
def cell(a):
    corr, lbx, teu, vs = a; needs = corr == "DR"; cap = teu / vs
    base = dict(RAIL_CAP=cap, EMPTY_COST=0.08, LB_EXTRA=lbx, LB_NEEDS_HZ=needs)
    cands = sorted(set([min(1.0, cap), min(1.0, 2 * cap), min(1.0, 0.5 * cap), 1.0]))
    best = (run(base, lambda e, o: 1, VAL).mean(), 0.0, 0.0)
    for f, q in itertools.product(cands, (0.0, 0.1, 0.25, 0.5, 1.0)):
        v = run(dict(base, SPLIT=f), split_rule(q, needs), VAL).mean()
        if v < best[0]: best = (v, f, q)
    _, f, q = best; pol = (lambda e, o: 1) if f == 0 else split_rule(q, needs)
    cape = run(base, lambda e, o: 1, TEST); rule = run(dict(base, SPLIT=f), pol, TEST); lp = np.array([bound(st, base) for st in TEST])
    cape_r = run(base, lambda e, o: 1, [REAL])[0]; rule_r = run(dict(base, SPLIT=f), pol, [REAL])[0]
    return dict(corr=corr, lbx=lbx, teu=teu, vs=vs, cap=cap, cape=cape.mean(), rule=rule.mean(), lp=lp.mean(), f=f, q=q,
                captured=float((cape.mean() - rule.mean()) / (cape.mean() - lp.mean())) if cape.mean() - lp.mean() > 1e-6 else np.nan,
                cape_real=cape_r, rule_real=rule_r)
if __name__ == "__main__":
    cells = [(c, l, t, v) for (c, l) in (("DR", 0.12), ("DR", 0.23), ("MC", 0.23), ("MC", 0.35), ("MC", 0.58))
             for t in (500, 1000, 3000, 5000, 15000) for v in (12000, 15000)]
    with Pool(14) as p: R = p.map(cell, cells)
    pickle.dump(R, open(f"lb_map2_{HZSET}.pkl", "wb"))
    print(f"Hormuz set: {HZSET}. corridor | extra cost | TEU/week | vessel | saving vs Cape (shifted) | real record | captured share of attainable saving")
    for r in R:
        cap = f"{100*r['captured']:.0f}%" if r['captured'] == r['captured'] else "n/a"
        print(f"  {r['corr']} | {r['lbx']:.2f} | {r['teu']:5d} | {r['vs']} | {100*(r['rule']-r['cape'])/r['cape']:+6.1f}% | {100*(r['rule_real']-r['cape_real'])/r['cape_real']:+6.1f}% | {cap}")
