"""Review round 1, item 4: liner test with (a) library v2, (b) forecaster fitted WITHOUT the Red Sea and Hormuz events
that drive the calendars (out-of-sample), (c) shifted calendars that keep the full observed length of censored
intervals (start drawn so that the interval fits; it may run to the end). Policies: always Cape, tuned timeout,
forecast rule with tuned queue threshold (q tuned on validation), duration-hindsight heuristic."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb")
import liner_env as LE
from shipment_replay import disrupted_intervals, dp_policy
from single2 import surv_km, stop_rule
LIB2 = pd.read_csv(ROOT + "/lb/event_library_main.csv")
T = 2883
RS_N, HZ_N = ("Suez Canal", "Bab el-Mandeb Strait"), ("Strait of Hormuz",)
OOS = LIB2[~LIB2.chokepoint.isin(RS_N + HZ_N)]          # training pool without the replayed chokepoints

def calendars(n, seed0=0):
    out = []
    for sd in range(seed0, seed0 + n):
        rng = np.random.default_rng(sd); st = {}
        for cp, names in (("RS", RS_N), ("HZ", HZ_N)):
            x = np.zeros(T, bool)
            for s, e, c in disrupted_intervals(LIB2, names):
                L = (e - s).days
                for _ in range(2000):
                    a = int(rng.integers(0, max(1, T - L) if not c else max(1, T - L)))  # full observed length fits
                    if not x[a:a + L].any(): x[a:a + L] = True; break
            st[cp] = x
        out.append(st)
    return out

def rules(params):
    p = dict(LE.P, **params)
    Sg = surv_km(OOS.days, OOS.censored)
    wc = stop_rule(Sg, dict(divert=p["CAPE_EXTRA"], wait_day=p["WAIT_DAY"])); wl = stop_rule(Sg, dict(divert=p["LB_EXTRA"], wait_day=p["WAIT_DAY"]))
    def forecast(q):
        def f(env, o):
            e = min(env.eRS[env.t], 400); hz = not env.st["HZ"][env.t]
            if hz and env.queue < q: return 0 if wl[e] else 2
            return 0 if wc[e] else 1
        return f
    def timeout(K, q):
        def f(env, o):
            e = env.eRS[env.t]; hz = not env.st["HZ"][env.t]
            if e < K: return 0
            return 2 if (hz and env.queue < q) else 1
        return f
    def hindsight(env, o):
        t = env.t; x = env.st["RS"]; rem = 0
        while t + rem < len(x) and x[t + rem]: rem += 1
        if t + rem >= len(x): rem = 10**6
        hz = not env.st["HZ"][env.t]
        if rem * p["WAIT_DAY"] < min(p["CAPE_EXTRA"], p["LB_EXTRA"] if hz else 9): return 0
        return 2 if (hz and env.queue < 0.25) else 1
    return forecast, timeout, hindsight

def run(params, f, states):
    out = []
    for st in states:
        e = LE.LinerEnv(mode="replay", params=params); e.reset(states=st); out.append(e.run(f))
    return np.array(out)

if __name__ == "__main__":
    val = calendars(50, 5000); test = calendars(200, 0)
    rng = np.random.default_rng(0)
    def ci(x): b = rng.integers(0, len(x), (2000, len(x))); return np.percentile(x[b].mean(1), [2.5, 97.5])
    print("RS mean disrupted days per test calendar:", np.mean([s["RS"].sum() for s in test]).round(0), "(real record 2019-2026:", LE.replay_states()[0]["RS"].sum(), ")")
    for cap in (0.25, 0.5, 1.0):
        params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); forecast, timeout, hindsight = rules(params)
        qs = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf)
        qb = min(qs, key=lambda q: run(params, forecast(q), val).mean())
        Kq = min(itertools.product((0, 3, 7, 14, 21, 28), qs), key=lambda kq: run(params, timeout(*kq), val).mean())
        res = {"always Cape": run(params, lambda e, o: 1, test), f"forecast rule (q*={qb})": run(params, forecast(qb), test),
               f"timeout rule (K*={Kq[0]}, q*={Kq[1]})": run(params, timeout(*Kq), test), "duration-hindsight heuristic": run(params, hindsight, test)}
        cape = res["always Cape"]
        print(f"\nrail capacity {cap}")
        for k, v in res.items():
            lo, hi = ci(v - cape); print(f"  {k:40s} {v.mean():7.2f}  vs Cape {100*(v.mean()-cape.mean())/cape.mean():+6.1f}% [{100*lo/cape.mean():+.1f},{100*hi/cape.mean():+.1f}]")
        fr = res[f"forecast rule (q*={qb})"]; to = res[f"timeout rule (K*={Kq[0]}, q*={Kq[1]})"]; lo, hi = ci(fr - to)
        print(f"  forecast rule vs timeout rule: {100*(fr.mean()-to.mean())/to.mean():+.1f}% [{100*lo/to.mean():+.1f},{100*hi/to.mean():+.1f}]")
