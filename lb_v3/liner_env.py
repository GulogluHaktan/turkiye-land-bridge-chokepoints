"""Liner service on the Asia-Europe corridor with two chokepoints (Red Sea/Suez = RS, Strait of Hormuz = HZ) and a land
bridge through Türkiye (Gulf port + Iraq/Türkiye rail, the Development Road of Cipriani et al. 2026).

Time step: one day. One vessel (one ship-load = 1 cargo unit) reaches the decision point every 7 days.
When RS is open, a vessel sails via Suez (base cost 1.0, no decision). When RS is disrupted, the vessel decides each day:
  0 = wait one day at anchorage, 1 = divert via the Cape, 2 = land bridge (only if HZ is open; otherwise treated as wait).
Coupling between vessels (why a learned policy can matter):
  - rail capacity: the land bridge carries RAIL_CAP ship-loads per week; cargo beyond that waits at the Gulf port
    (queue), paying time and storage cost per day;
  - empty returns: land-bridge boxes end inland in Europe; the regular eastbound loop returns EMPTY_FREE ship-loads of
    empties per week at no extra cost; the rest needs paid repositioning (EMPTY_COST per ship-load when it is moved).
Costs are per ship-load, normalised so that an undisturbed Suez voyage costs 1.0. Only the EXTRA cost caused by the
disruption is counted (the base voyage cost is paid whatever the decision and is left out of cost and reward; keeping
it in the reward made deferring it by waiting look profitable under discounting, so RL learned to wait forever).

Parameters (source or assumption; assumptions are varied in the sensitivity runs):
  CAPE_EXTRA, WAIT_DAY      from shipment_replay.costs(): Suez 30 d and Cape +9 d (Cipriani et al. 2026), reroute
                            operating cost +60 % (Strukov 2026), break-even waiting time 25 d (Strukov 2026)
  LB_EXTRA = 0.12           generalised-cost ratio 1.12 of the Development Road vs Suez (Cipriani et al. 2026, mean;
                            range 0.97-1.21)
  RAIL_CAP = 0.5 / week     assumption (limited capacity of land corridors noted by Çatuk and Peyravi 2026)
  QUEUE_DAY = VOT + 0.002   time cost per day (VOT from the cost model) + storage (assumption)
  EMPTY_FREE = 0.25 / week, EMPTY_COST = 0.08   assumptions
Disruptions: replay of the real event library (PortWatch, 2019-2026) or synthetic scenarios with onset rates and
durations resampled from the library (training of learned policies uses synthetic scenarios only).
"""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import math, numpy as np, pandas as pd
import gymnasium as gym
from gymnasium import spaces
import sys
sys.path.insert(0, ROOT + "/lb_v3")
from shipment_replay import costs, disrupted_intervals
from survival import km

C0 = costs()
P = dict(CAPE_EXTRA=C0["divert"], WAIT_DAY=C0["wait_day"], VOT=C0["vot"], LB_EXTRA=0.12, RAIL_CAP=0.5,
         STORE=0.002, EMPTY_FREE=0.25, EMPTY_COST=0.08, HORIZON=400)
LIB = pd.read_csv(ROOT + "/lb_v3/event_library_drop70.csv")


class Forecaster:
    """Kaplan-Meier on a set of training episodes: residual-duration features from the elapsed time."""
    def __init__(self, lib, H=400):
        t, S = km(lib.days.values.astype(float), lib.censored.values.astype(bool))
        self.Sg = np.array([S[t <= g][-1] if (t <= g).any() else 1.0 for g in range(H + 2)]); self.H = H
        self.mrl = np.array([self.Sg[e + 1:].sum() / self.Sg[e] if self.Sg[e] > 0 else H for e in range(H + 1)])
    def mean_remaining(self, e): return float(self.mrl[min(e, self.H)])
    def p_end_tomorrow(self, e):
        e = min(e, self.H); return float(1 - self.Sg[e + 1] / self.Sg[e]) if self.Sg[e] > 0 else 0.0


def synthetic_states(rng, days, lib, rate_mult=1.0):
    """Daily disrupted flags for RS and HZ. Onsets: Poisson with the per-chokepoint rate of the library x rate_mult.
    Durations: resampled from all library episodes (censored ones count as at least their observed length + 400 d)."""
    yrs = (pd.Timestamp("2026-11-22") - pd.Timestamp("2019-01-01")).days / 365.25
    rates = {"RS": 2 / yrs, "HZ": max(1, (lib.chokepoint == "Strait of Hormuz").sum()) / yrs}
    durs = np.where(lib.censored.values, lib.days.values + 400, lib.days.values).astype(int)
    out = {}
    for cp, r in rates.items():
        x = np.zeros(days, bool); d = 0
        while d < days:
            gap = int(rng.exponential(365.25 / (r * rate_mult))); d += gap
            if d >= days: break
            L = int(rng.choice(durs)); x[d:d + L] = True; d += L + 1
        out[cp] = x
    return out


def replay_states(start="2019-01-01", end="2026-11-22"):
    days = pd.date_range(start, end, freq="D"); out = {}
    for cp, names in (("RS", ("Suez Canal", "Bab el-Mandeb Strait")), ("HZ", ("Strait of Hormuz",))):
        x = np.zeros(len(days), bool)
        for s, e, c in disrupted_intervals(LIB, names):
            i0 = (s - days[0]).days; i1 = (e - days[0]).days if not c else len(days)
            x[max(0, i0):max(0, i1)] = True
        out[cp] = x
    return out, days


def elapsed(x):
    e = np.zeros(len(x), int); run = 0
    for i, v in enumerate(x):
        run = run + 1 if v else 0; e[i] = run
    return e


class LinerEnv(gym.Env):
    """Decision events: a vessel at the decision point while RS is disrupted. Observation (all in [0,1]-ish):
    RS elapsed, HZ open, HZ elapsed, own waiting days, rail queue, empty stock, number of waiting vessels,
    and (if forecast=True) the KM mean remaining duration and next-day end probability for RS and HZ."""
    def __init__(self, mode="synthetic", seed=0, forecast=True, rate_mult=6.0, days=365, lib=None, params=None):
        super().__init__()
        self.mode, self.forecast, self.rate_mult, self.days = mode, forecast, rate_mult, days
        self.lib = LIB if lib is None else lib; self.F = Forecaster(self.lib); self.p = dict(P, **(params or {}))
        self.obs_dim = 7 + (4 if forecast else 0)
        self.observation_space = spaces.Box(-1, 5, (self.obs_dim,), np.float32); self.action_space = spaces.Discrete(3)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None, options=None, states=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        if states is not None: self.st = states
        elif self.mode == "synthetic":
            while True:
                self.st = synthetic_states(self.rng, self.days, self.lib, self.rate_mult)
                if self.st["RS"].any(): break
        self.T = len(self.st["RS"]); self.eRS = elapsed(self.st["RS"]); self.eHZ = elapsed(self.st["HZ"])
        self.t = 0; self.waiting = []; self.queue = 0.0; self.empty = 0.0; self.cost = 0.0; self.acc = 0.0
        self.log = dict(suez=0, wait_days=0, cape=0, lb=0, queue_cost=0.0, empty_cost=0.0)
        self.cur = None; self._advance()
        return self._obs(), {}

    def _day_end(self):
        p = self.p
        served = min(self.queue, p["RAIL_CAP"] / 7.0); self.queue -= served; self.empty += served
        qc = self.queue * (p["VOT"] + p["STORE"]); self.acc += qc; self.log["queue_cost"] += qc
        self.empty = max(0.0, self.empty - p["EMPTY_FREE"] / 7.0)
        if self.empty > 1.0:                                   # more than one ship-load of empties: paid repositioning
            self.acc += p["EMPTY_COST"] * (self.empty - 1.0); self.log["empty_cost"] += p["EMPTY_COST"] * (self.empty - 1.0); self.empty = 1.0
        self.waiting = [w + 1 for w in self.waiting]          # waiting cost is charged at each wait decision (credit to that vessel)

    def _advance(self):
        """Move time until a vessel needs a decision (RS disrupted) or the horizon ends."""
        while self.t < self.T:
            if self.t % 7 == 0 and self.cur is None and not getattr(self, "_arrived", {}).get(self.t):
                self._arrived = {self.t: True}; self.waiting.append(0)
            if self.waiting:
                if not self.st["RS"][self.t]:                  # RS open: all waiting vessels sail via Suez
                    self.acc += 0.0; self.log["suez"] += len(self.waiting); self.waiting = []
                else:
                    self.cur_idx = 0; return
            self._day_end(); self.t += 1
        # end of horizon: vessels still waiting divert (cost of the Cape)
        self.log["cape"] += len(self.waiting); self.acc += len(self.waiting) * self.p["CAPE_EXTRA"]; self.waiting = []

    def _obs(self):
        o = np.zeros(self.obs_dim, np.float32)
        if self.t >= self.T: return o
        eR, eH = self.eRS[self.t], self.eHZ[self.t]; hz_open = not self.st["HZ"][self.t]
        o[:7] = [min(eR, 400) / 100, float(hz_open), min(eH, 400) / 100, (self.waiting[0] if self.waiting else 0) / 30,
                 self.queue, self.empty, len(self.waiting) / 5]
        if self.forecast:
            o[7:] = [self.F.mean_remaining(eR) / 100, self.F.p_end_tomorrow(eR),
                     self.F.mean_remaining(eH) / 100 if not hz_open else 0.0, self.F.p_end_tomorrow(eH) if not hz_open else 1.0]
        return o

    def step(self, a):
        if self.t >= self.T or not self.waiting:
            return self._obs(), 0.0, True, False, {"cost": self.cost}
        a = int(a); hz_open = (not self.st["HZ"][self.t]) or (not self.p.get("LB_NEEDS_HZ", True))
        if a == 1:
            self.waiting.pop(0); self.acc += self.p["CAPE_EXTRA"]; self.log["cape"] += 1
        elif a >= 3 and hz_open:                               # split: fraction SPLIT over the land bridge, rest via the Cape
            f = self.p.get("SPLIT", 0.5); self.waiting.pop(0)
            self.acc += f * self.p["LB_EXTRA"] + (1 - f) * self.p["CAPE_EXTRA"]; self.queue += f; self.log["lb"] += f; self.log["cape"] += 1 - f
        elif a == 2 and hz_open:
            self.waiting.pop(0); self.acc += self.p["LB_EXTRA"]; self.queue += 1.0; self.log["lb"] += 1
        else:
            # wait: this vessel stays one more day; its waiting cost is charged now, to this decision
            self.acc += self.p["WAIT_DAY"]; self.log["wait_days"] += 1
            self.cur_idx = getattr(self, "cur_idx", 0) + 1
            if self.cur_idx < len(self.waiting):
                self.waiting.append(self.waiting.pop(0)); return self._finish_step()
            self._day_end(); self.t += 1; self._advance(); return self._finish_step()
        if not self.waiting or getattr(self, "cur_idx", 0) >= len(self.waiting):
            self._day_end(); self.t += 1; self._advance()
        return self._finish_step()

    def _finish_step(self):
        r = -self.acc; self.cost += self.acc; self.acc = 0.0
        done = self.t >= self.T
        return self._obs(), r, done, False, {"cost": self.cost}

    def run(self, policy):
        obs = self._obs(); done = self.t >= self.T
        while not done:
            obs, _, done, _, _ = self.step(policy(self, obs))
        return self.cost
