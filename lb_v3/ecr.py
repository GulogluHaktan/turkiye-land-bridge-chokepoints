"""Empty-container repositioning network under chokepoint disruptions (weekly time step).

Nodes: Asian ports SH (Shanghai) and SG (Singapore), European pool EU. Loaded export demand at SH and SG each week
(Poisson); a booking is served only if an empty is on hand at that port (otherwise lost, penalty LOST). Served boxes
sail loaded to EU and become empties there after the sea lead time. A small backhaul (loaded EU -> Asia) returns boxes.
Decisions each week (the repositioning plan): empties from EU to SH and to SG by sea, and from EU over the land bridge
(Türkiye, Iraq rail, Gulf port; then feeder) to SH or SG, plus a feeder transfer between SH and SG.
Sea lead time EU<->Asia: 5 weeks via Suez, 7 weeks via the Cape when the Red Sea route is disrupted (Suez 30 d,
Cape +9..14 d; Cipriani et al. 2026). Land bridge: 3 weeks, capacity LB_CAP boxes/week, only if Hormuz is open.
Costs (normalised units per box; ASSUMPTIONS unless stated): LOST 1.0, HOLD 0.01 per box-week, SEA 0.10 per empty move
(Cape: x1.6, reroute operating cost +60 %, Strukov 2026), LB 0.25, FEEDER 0.03.
Disruption calendars: weekly aggregation of the shifted real calendars (liner_fix.calendars).
"""
import numpy as np

P = dict(LAM={"SH": 60.0, "SG": 40.0}, BACK=30.0, LOST=1.0, HOLD=0.01, SEA=0.10, CAPE_MULT=1.6, LB=0.25, FEEDER=0.03,
         LB_CAP=20.0, L_SUEZ=5, L_CAPE=7, L_LB=3, L_FEED=1, START={"SH": 200.0, "SG": 140.0, "EU": 600.0})
PORTS = ("SH", "SG")

def weekly(st):
    T = len(st["RS"]) // 7
    return np.array([st["RS"][7 * w:7 * w + 7].mean() > 0.5 for w in range(T)]), np.array([st["HZ"][7 * w:7 * w + 7].mean() > 0.5 for w in range(T)])

class ECR:
    def __init__(self, rs, hz, seed, params=None, index=None):
        self.p = dict(P, **(params or {})); self.rs, self.hz = rs, hz; self.T = len(rs); self.rng = np.random.default_rng(seed)
        self.index = index
        if index is None:
            self.D = {k: self.rng.poisson(self.p["LAM"][k], self.T).astype(float) for k in PORTS}
        else:                                                      # real demand trace (weekly index) with Poisson noise
            self.D = {k: self.rng.poisson(self.p["LAM"][k] * np.asarray(index[k][:self.T])).astype(float) for k in PORTS}
        self.B = self.rng.poisson(self.p["BACK"], self.T).astype(float)
        self.reset()

    def reset(self):
        H = self.T + 40
        self.inv = dict(self.p["START"]); self.pipe = {k: np.zeros(H) for k in ("SH", "SG", "EU")}   # arrivals by week
        self.t = 0; self.cost = 0.0; self.lost = 0.0
        return self

    def sea_lead(self, t): return self.p["L_CAPE"] if self.rs[min(t, self.T - 1)] else self.p["L_SUEZ"]

    def step(self, act):
        """act: dict with sea_SH, sea_SG, lb_SH, lb_SG, feed_SH2SG, feed_SG2SH (boxes shipped this week)."""
        p, t = self.p, self.t
        for k in ("SH", "SG", "EU"): self.inv[k] += self.pipe[k][t]
        cape = self.rs[t]; Ls = self.sea_lead(t)
        lbcap = p["LB_CAP"] if not self.hz[t] else 0.0
        a = {k: max(0.0, float(v)) for k, v in act.items()}
        lb = a.get("lb_SH", 0) + a.get("lb_SG", 0)
        if lb > lbcap and lb > 0: s = lbcap / lb; a["lb_SH"] = a.get("lb_SH", 0) * s; a["lb_SG"] = a.get("lb_SG", 0) * s
        out_eu = a.get("sea_SH", 0) + a.get("sea_SG", 0) + a.get("lb_SH", 0) + a.get("lb_SG", 0)
        if out_eu > self.inv["EU"] and out_eu > 0:
            s = self.inv["EU"] / out_eu
            for k in ("sea_SH", "sea_SG", "lb_SH", "lb_SG"): a[k] = a.get(k, 0) * s
        self.inv["EU"] -= sum(a.get(k, 0) for k in ("sea_SH", "sea_SG", "lb_SH", "lb_SG"))
        for src, dst, key in (("SH", "SG", "feed_SH2SG"), ("SG", "SH", "feed_SG2SH")):
            q = min(a.get(key, 0), self.inv[src]); self.inv[src] -= q; self.pipe[dst][t + p["L_FEED"]] += q; a[key] = q
        self.pipe["SH"][t + Ls] += a.get("sea_SH", 0); self.pipe["SG"][t + Ls] += a.get("sea_SG", 0)
        self.pipe["SH"][t + p["L_LB"]] += a.get("lb_SH", 0); self.pipe["SG"][t + p["L_LB"]] += a.get("lb_SG", 0)
        c = (p["SEA"] * (p["CAPE_MULT"] if cape else 1.0)) * (a.get("sea_SH", 0) + a.get("sea_SG", 0)) + p["LB"] * (a.get("lb_SH", 0) + a.get("lb_SG", 0)) \
            + p["FEEDER"] * (a.get("feed_SH2SG", 0) + a.get("feed_SG2SH", 0))
        for k in PORTS:                                            # export demand: needs empties on hand
            served = min(self.inv[k], self.D[k][t]); lost = self.D[k][t] - served
            self.inv[k] -= served; self.pipe["EU"][t + Ls] += served; c += p["LOST"] * lost; self.lost += lost
        back = self.B[t]; served_b = min(self.inv["EU"], back); self.inv["EU"] -= served_b       # backhaul to Asia
        self.pipe["SH"][t + Ls] += served_b * 0.6; self.pipe["SG"][t + Ls] += served_b * 0.4
        c += p["HOLD"] * sum(self.inv.values())
        self.cost += c; self.t += 1
        return c

    def position(self, k, horizon):
        """On hand + pipeline arriving within `horizon` weeks."""
        return self.inv[k] + self.pipe[k][self.t:self.t + horizon].sum()

def run(env, policy):
    env.reset()
    while env.t < env.T: env.step(policy(env))
    return env.cost
