"""Rule-based policies for the liner environment (classical benchmarks)."""
import numpy as np
from liner_env import P, Forecaster
from shipment_replay import costs, dp_policy

def make_rules(lib, params=None):
    p = dict(P, **(params or {})); C = dict(divert=p["CAPE_EXTRA"], wait_day=p["WAIT_DAY"])
    wait_cape = dp_policy(lib.days, lib.censored, C)                       # optimal stopping vs the Cape
    C_lb = dict(divert=p["LB_EXTRA"], wait_day=p["WAIT_DAY"])
    wait_lb = dp_policy(lib.days, lib.censored, C_lb)                      # optimal stopping vs the land bridge
    def hz_open(env): return not env.st["HZ"][env.t]
    def eR(env): return min(env.eRS[env.t], 400)
    rules = {
        "always wait": lambda env, o: 0,
        "always Cape": lambda env, o: 1,
        "land bridge if Hormuz open, else Cape": lambda env, o: 2 if hz_open(env) else 1,
        "stopping vs Cape (forecast)": lambda env, o: 0 if wait_cape[eR(env)] else 1,
        "stopping, cheapest detour (forecast)": lambda env, o: (0 if wait_lb[eR(env)] else 2) if hz_open(env) else (0 if wait_cape[eR(env)] else 1),
        "stopping + rail-queue aware (forecast)": lambda env, o: ((0 if wait_lb[eR(env)] else 2) if env.queue < 1.0 else (0 if wait_cape[eR(env)] else 1)) if hz_open(env) else (0 if wait_cape[eR(env)] else 1),
    }
    def hindsight(env, o):
        t = env.t; x = env.st["RS"]; rem = 0
        while t + rem < len(x) and x[t + rem]: rem += 1
        if t + rem >= len(x): rem = 10**6
        best_div = min(p["CAPE_EXTRA"], p["LB_EXTRA"] if hz_open(env) else 9)
        if rem * p["WAIT_DAY"] < best_div: return 0
        return 2 if (hz_open(env) and p["LB_EXTRA"] < p["CAPE_EXTRA"] and env.queue < 1.0) else 1
    rules["hindsight on RS duration (approx. bound)"] = hindsight
    return rules
