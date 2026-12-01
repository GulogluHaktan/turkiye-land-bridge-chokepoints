"""Rule family for the two-service model and its tuning on validation seeds (2000-2049)."""
import itertools, numpy as np
from liner_env import LIB
from liner_env2 import LinerEnv2
from shipment_replay import dp_policy
QS = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf); HS = (0.0, 0.5, 1.0)

def rule2(env_services, qA, qB, h):
    W = {}
    for k, s in enumerate(env_services):
        W[k] = (dp_policy(LIB.days, LIB.censored, dict(divert=s["cape"], wait_day=s["wait"])),
                dp_policy(LIB.days, LIB.censored, dict(divert=s["lb"] if s["lb"] > 0 else 1e-3, wait_day=s["wait"])))
    q = (qA, qB)
    def f(env, o):
        k = env.cur()[0]; e = min(env.eRS[env.t], 400); hz = not env.st["HZ"][env.t]; wc, wl = W[k]
        if hz and env.queue < q[k]: return 0 if wl[e] else 2
        if hz and env.queue < q[k] + h: return 0 if wc[e] else 3          # split: half land bridge, half Cape
        return 0 if wc[e] else 1
    return f

def evaluate(f, params, seeds=None, states=None, services=None):
    out = []
    for x in (seeds if seeds is not None else states):
        e = LinerEnv2(mode="synthetic", rate_mult=6.0, seed=x if seeds is not None else 0, params=params, services=services)
        e.reset(seed=x) if seeds is not None else e.reset(states=x); out.append(e.run(f))
    return np.array(out)

def tune(params, services=None):
    from liner_env2 import service_params
    S = services or service_params(); best = None
    for qA, qB, h in itertools.product(QS, QS, HS):
        v = evaluate(rule2(S, qA, qB, h), params, seeds=range(2000, 2050), services=S).mean()
        if best is None or v < best[0]: best = (v, qA, qB, h)
    return best
