"""Review item 5: sensitivity on the corrected liner test (full-length shifted calendars, out-of-sample forecaster),
rail capacity 0.5 unless stated. Rules re-tuned on the validation calendars in every case."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
import liner_fix as LF
from shipment_replay import costs
val, test = LF.calendars(50, 5000), LF.calendars(200, 0)
def case(params):
    forecast, timeout, hindsight = LF.rules(params); qs = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf)
    qb = min(qs, key=lambda q: LF.run(params, forecast(q), val).mean())
    kq = min(itertools.product((0, 3, 7, 14, 21, 28), qs), key=lambda x: LF.run(params, timeout(*x), val).mean())
    cape = LF.run(params, lambda e, o: 1, test); fr = LF.run(params, forecast(qb), test); to = LF.run(params, timeout(*kq), test); hs = LF.run(params, hindsight, test)
    return cape.mean(), fr.mean(), to.mean(), hs.mean(), qb, kq
CASES = {"base (break-even 25 d, LB 1.12, cap 0.5)": {}}
for be in (15.0, 40.0):
    C = costs(break_even=be); CASES[f"break-even {int(be)} d"] = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
for lb in (0.21, 0.51): CASES[f"land-bridge extra cost {lb}"] = dict(LB_EXTRA=lb)
CASES["Cape +14 d"] = (lambda C: dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"]))(costs(d_cape=14.0))
for nm, p in CASES.items():
    p = dict(RAIL_CAP=0.5, EMPTY_COST=0.08, **p); c, f, t, h, qb, kq = case(p)
    print(f"{nm:40s} Cape {c:6.2f} | forecast {f:6.2f} ({100*(f-c)/c:+5.1f}%) q*={qb} | timeout {t:6.2f} ({100*(t-c)/c:+5.1f}%) K*,q*={kq} | dur-hindsight {h:6.2f} ({100*(h-c)/c:+5.1f}%)", flush=True)
