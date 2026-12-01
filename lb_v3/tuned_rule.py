"""Stronger classical baseline: the forecast + rail-queue rule with its queue threshold q tuned per rail capacity on the
VALIDATION scenarios (seeds 2000-2049), q in {0, 0.25, 0.5, 1, 2, 4, inf}; then evaluated on the test seeds 1000-1299
and on the 200 shifted real calendars, against the stored guided-PPO results."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, pickle, numpy as np, collections
sys.path.insert(0, ROOT + "/lb_v3")
from liner_env import LinerEnv, LIB, replay_states
from shipment_replay import dp_policy
from robust import shifted
QS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)

def rule_q(params, q):
    from liner_env import P
    p = dict(P, **params)
    wc = dp_policy(LIB.days, LIB.censored, dict(divert=p["CAPE_EXTRA"], wait_day=p["WAIT_DAY"]))
    wl = dp_policy(LIB.days, LIB.censored, dict(divert=p["LB_EXTRA"], wait_day=p["WAIT_DAY"]))
    def f(env, o):
        e = min(env.eRS[env.t], 400); hz = not env.st["HZ"][env.t]
        if hz and env.queue < q: return 0 if wl[e] else 2
        return 0 if wc[e] else 1
    return f

def run(params, f, seeds=None, states=None):
    out = []
    for x in (seeds if seeds is not None else states):
        if seeds is not None: e = LinerEnv(mode="synthetic", rate_mult=6.0, seed=x, params=params); e.reset(seed=x)
        else: e = LinerEnv(mode="replay", params=params); e.reset(states=x)
        out.append(e.run(f))
    return np.array(out)

if __name__ == "__main__":
    rob = pickle.load(open("robust_shifted.pkl", "rb")); rng = np.random.default_rng(0)
    def ci(x): B = rng.integers(0, len(x), (2000, len(x))); return np.percentile(x[B].mean(1), [2.5, 97.5])
    cals = [shifted(s) for s in range(200)]
    for cap in (0.25, 0.5, 1.0):
        params = dict(RAIL_CAP=cap, EMPTY_COST=0.08)
        val = {q: run(params, rule_q(params, q), seeds=range(2000, 2050)).mean() for q in QS}
        qb = min(val, key=val.get)
        test = run(params, rule_q(params, qb), seeds=range(1000, 1300)); cal = run(params, rule_q(params, qb), states=cals)
        g = pickle.load(open(f"results_grid/cap{cap}_emp0.08_0.pkl", "rb"))
        ppo_test = np.mean([pickle.load(open(f"results_grid/cap{cap}_emp0.08_{s}.pkl", "rb"))["syn"] for s in range(3)], 0)
        ppo_cal = np.mean([np.array([r[f"guided PPO seed {s}"] for c, sd, r in rob if c == cap]) for s in range(3)], 0)
        cape_cal = np.array([r["always Cape"] for c, sd, r in rob if c == cap])
        lo, hi = ci(ppo_test - test); lo2, hi2 = ci(ppo_cal - cal)
        print(f"cap {cap}: validation costs by q {', '.join(f'{q}:{v:.3f}' for q, v in val.items())} -> q*={qb}")
        print(f"   tuned rule test {test.mean():.3f} | guided PPO (seed avg) {ppo_test.mean():.3f} ({100*(ppo_test.mean()-test.mean())/test.mean():+.1f}% [{100*lo/test.mean():+.1f},{100*hi/test.mean():+.1f}])")
        print(f"   shifted real calendars: Cape {cape_cal.mean():.2f} | tuned rule {cal.mean():.2f} | guided PPO {ppo_cal.mean():.2f} ({100*(ppo_cal.mean()-cal.mean())/cal.mean():+.1f}% [{100*lo2/cal.mean():+.1f},{100*hi2/cal.mean():+.1f}])")
