"""Enriched liner model: two services share the land bridge, cargo can be split, rail capacity is shared.

Services (one vessel per week each; B arrives 3 days after A):
  A  Asia - North Europe: Cape +9 days (Cipriani et al. 2026); land-bridge cost ratio 1.12 (Cipriani et al. 2026).
  B  Asia - East Mediterranean / Türkiye: Cape detour longer (+15 days, ASSUMPTION; varied), land bridge ends in Türkiye,
     cost ratio 1.00 (ASSUMPTION; varied).
Actions for the vessel at the decision point while RS is disrupted:
  0 wait one day, 1 Cape (all), 2 land bridge (all), 3 half land bridge + half Cape, 4 half land bridge + half waits.
Land bridge actions need Hormuz open (otherwise treated as wait). Costs scale with the load (1.0 = full ship-load).
Only the extra cost caused by disruptions is counted; waiting cost is charged at each wait decision; the reward is minus
the cost of the step (no discounting issue: training uses gamma 0.9999 on a finite horizon).
"""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sys
sys.path.insert(0, ROOT + "/lb_v3")
from shipment_replay import costs
from liner_env import LIB, Forecaster, synthetic_states, elapsed

def service_params(d_cape_B=15.0, lb_B=0.00, lb_A=0.12):
    A = costs(); B = costs(d_cape=d_cape_B)
    return [dict(name="A", cape=A["divert"], wait=A["wait_day"], lb=lb_A, vot=A["vot"], offset=0),
            dict(name="B", cape=B["divert"], wait=B["wait_day"], lb=lb_B, vot=B["vot"], offset=3)]

BASE = dict(RAIL_CAP=0.5, STORE=0.002, EMPTY_FREE=0.25, EMPTY_COST=0.08)


class LinerEnv2(gym.Env):
    def __init__(self, mode="synthetic", seed=0, rate_mult=6.0, days=365, params=None, services=None):
        super().__init__()
        self.mode, self.rate_mult, self.days = mode, rate_mult, days
        self.p = dict(BASE, **(params or {})); self.S = services or service_params()
        self.F = Forecaster(LIB); self.obs_dim = 12
        self.observation_space = spaces.Box(-1, 5, (self.obs_dim,), np.float32); self.action_space = spaces.Discrete(5)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None, options=None, states=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        if states is not None: self.st = states
        else:
            while True:
                self.st = synthetic_states(self.rng, self.days, LIB, self.rate_mult)
                if self.st["RS"].any(): break
        self.T = len(self.st["RS"]); self.eRS = elapsed(self.st["RS"]); self.eHZ = elapsed(self.st["HZ"])
        self.t = 0; self.waiting = []; self.queue = 0.0; self.empty = 0.0; self.cost = 0.0; self.acc = 0.0
        self.decided = 0; self.log = dict(cape=0.0, lb=0.0, wait_days=0.0, split=0)
        self._arr = -1; self._advance()
        return self._obs(), {}

    # waiting entries: [service index, waiting days, load]
    def _arrivals(self):
        if self._arr == self.t: return
        self._arr = self.t
        for k, s in enumerate(self.S):
            if (self.t - s["offset"]) % 7 == 0 and self.t >= s["offset"]: self.waiting.append([k, 0, 1.0])

    def _day_end(self):
        p = self.p
        served = min(self.queue, p["RAIL_CAP"] / 7.0); self.queue -= served; self.empty += served
        self.acc += self.queue * (self.S[0]["vot"] + p["STORE"])
        self.empty = max(0.0, self.empty - p["EMPTY_FREE"] / 7.0)
        if self.empty > 1.0: self.acc += p["EMPTY_COST"] * (self.empty - 1.0); self.empty = 1.0
        for w in self.waiting: w[1] += 1

    def _advance(self):
        while self.t < self.T:
            self._arrivals()
            if self.waiting:
                if not self.st["RS"][self.t]: self.waiting = []
                else: self.decided = 0; return
            self._day_end(); self.t += 1
        for k, _, load in self.waiting: self.acc += load * self.S[k]["cape"]; self.log["cape"] += load
        self.waiting = []

    def cur(self): return self.waiting[0]

    def _obs(self):
        o = np.zeros(self.obs_dim, np.float32)
        if self.t >= self.T or not self.waiting: return o
        k, wd, load = self.cur(); eR, eH = self.eRS[self.t], self.eHZ[self.t]; hz = not self.st["HZ"][self.t]
        nA = sum(w[2] for w in self.waiting if w[0] == 0); nB = sum(w[2] for w in self.waiting if w[0] == 1)
        o[:] = [min(eR, 400) / 100, float(hz), min(eH, 400) / 100, wd / 30, self.queue, self.empty, nA / 3, nB / 3,
                float(k == 1), load, self.F.mean_remaining(eR) / 100, self.F.p_end_tomorrow(eR)]
        return o

    def step(self, a):
        if self.t >= self.T or not self.waiting: return self._obs(), 0.0, True, False, {"cost": self.cost}
        a = int(a); k, wd, load = self.cur(); s = self.S[k]; hz = not self.st["HZ"][self.t]
        if a in (2, 3, 4) and not hz: a = 0
        if a == 1:
            self.waiting.pop(0); self.acc += load * s["cape"]; self.log["cape"] += load
        elif a == 2:
            self.waiting.pop(0); self.acc += load * s["lb"]; self.queue += load; self.log["lb"] += load
        elif a == 3:
            self.waiting.pop(0); h = load / 2; self.acc += h * s["lb"] + h * s["cape"]; self.queue += h
            self.log["lb"] += h; self.log["cape"] += h; self.log["split"] += 1
        elif a == 4:
            h = load / 2; self.waiting[0][2] = h; self.acc += h * s["lb"]; self.queue += h; self.log["lb"] += h; self.log["split"] += 1
            self.acc += h * s["wait"]; self.log["wait_days"] += h
            self.waiting.append(self.waiting.pop(0)); self.decided += 1
        else:
            self.acc += load * s["wait"]; self.log["wait_days"] += load
            self.waiting.append(self.waiting.pop(0)); self.decided += 1
        if not self.waiting or self.decided >= len(self.waiting):
            self._day_end(); self.t += 1; self._advance()
        r = -self.acc; self.cost += self.acc; self.acc = 0.0
        return self._obs(), r, self.t >= self.T, False, {"cost": self.cost}

    def run(self, policy):
        o = self._obs(); done = self.t >= self.T
        while not done: o, _, done, _, _ = self.step(policy(self, o))
        return self.cost
