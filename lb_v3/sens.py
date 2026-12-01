"""Parameter sensitivity of the rules (synthetic test seeds 1000-1299 and the real replay); RL is not retrained here."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from liner_env import LinerEnv, LIB, replay_states, P
from shipment_replay import costs
from policies import make_rules
st, _ = replay_states()
CASES = {"base": {}, "Cape +14 d": dict(d_cape=14.0), "time share 0.15": dict(time_share=0.15), "time share 0.50": dict(time_share=0.50),
         "land-bridge cost 0.97": "lb-0.03", "land-bridge cost 1.21": "lb0.21"}
for nm, cc in CASES.items():
    params = {}
    if isinstance(cc, dict):
        C = costs(**cc); params = dict(CAPE_EXTRA=C["divert"], WAIT_DAY=C["wait_day"], VOT=C["vot"])
    else: params = dict(LB_EXTRA=float(cc[2:]))
    R = make_rules(LIB, params); line = []
    for rn in ("always Cape", "stopping vs Cape (forecast)", "stopping + rail-queue aware (forecast)", "hindsight on RS duration (approx. bound)"):
        cs = []
        for sd in range(1000, 1300):
            e = LinerEnv(mode="synthetic", rate_mult=6.0, seed=sd, params=params); e.reset(seed=sd); cs.append(e.run(R[rn]))
        e = LinerEnv(mode="replay", params=params); e.reset(states=st); line.append(f"{np.mean(cs):.3f}/{e.run(R[rn]):.1f}")
    print(f"{nm:22s} Cape {line[0]:>12s} | stop-Cape {line[1]:>12s} | stop+queue {line[2]:>12s} | hindsight {line[3]:>12s}", flush=True)
