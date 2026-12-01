"""Policies for the empty-container network: tuned dual-index base-stock rule, model predictive control (deterministic
LP with expected demand, re-solved weekly), and the perfect-information LP bound (known demand and calendar)."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from ecr import PORTS

def dual_index(sf, ss, feed_gap=0.3):
    """Fast mode (land bridge) raises the position within L_LB weeks to sf x weekly demand; slow mode (sea) raises the
    position within the current sea lead time + 1 to ss x weekly demand. Feeder moves stock from the port above its
    fast target to the port below it."""
    def pol(env):
        p = env.p; Ls = env.sea_lead(env.t); a = {}
        for k in PORTS:
            lam = p["LAM"][k]
            ipf = env.position(k, p["L_LB"] + 1); a[f"lb_{k}"] = max(0.0, sf * lam - ipf)
            ips = env.position(k, Ls + 1) + a[f"lb_{k}"]; a[f"sea_{k}"] = max(0.0, ss * lam - ips)
        gap = {k: env.inv[k] - sf * p["LAM"][k] for k in PORTS}
        if gap["SH"] > feed_gap * p["LAM"]["SH"] and gap["SG"] < 0: a["feed_SH2SG"] = min(gap["SH"], -gap["SG"])
        if gap["SG"] > feed_gap * p["LAM"]["SG"] and gap["SH"] < 0: a["feed_SG2SH"] = min(gap["SG"], -gap["SH"])
        return a
    return pol

VARS = ("sea_SH", "sea_SG", "lb_SH", "lb_SG", "f12", "f21", "srv_SH", "srv_SG", "lost_SH", "lost_SG", "inv_SH", "inv_SG", "inv_EU", "back")

def plan_lp(env, D, B, rs, hz, H):
    """Fluid LP from the current state over H weeks; D[k][h], B[h], rs[h], hz[h] for h = 0..H-1 (h = 0 is this week).
    Returns the first-week decisions (and the objective)."""
    p = env.p; nv = len(VARS); idx = lambda h, v: h * nv + VARS.index(v); n = H * nv
    c = np.zeros(n); ub = [None] * n
    lead = [p["L_CAPE"] if rs[h] else p["L_SUEZ"] for h in range(H)]
    for h in range(H):
        m = p["CAPE_MULT"] if rs[h] else 1.0
        c[idx(h, "sea_SH")] = c[idx(h, "sea_SG")] = p["SEA"] * m; c[idx(h, "lb_SH")] = c[idx(h, "lb_SG")] = p["LB"]
        c[idx(h, "f12")] = c[idx(h, "f21")] = p["FEEDER"]; c[idx(h, "lost_SH")] = c[idx(h, "lost_SG")] = p["LOST"]
        for k in ("inv_SH", "inv_SG", "inv_EU"): c[idx(h, k)] = p["HOLD"]
        ub[idx(h, "back")] = B[h]
    rows = []; rhs = []; A = lil_matrix((6 * H + H, n)); r = 0
    t0 = env.t
    for h in range(H):
        # Asian ports: inv_k[h] = inv_k[h-1] + fixed pipeline + decided arrivals - served - feeder out + feeder in
        for k, fo, fi in (("SH", "f12", "f21"), ("SG", "f21", "f12")):
            A[r, idx(h, f"inv_{k}")] = 1; A[r, idx(h, f"srv_{k}")] = 1; A[r, idx(h, fo)] = 1
            if h > 0: A[r, idx(h, f"inv_{k}")] = 1; A[r, idx(h - 1, f"inv_{k}")] = -1
            if h - p["L_FEED"] >= 0: A[r, idx(h - p["L_FEED"], fi)] = -1
            if h - p["L_LB"] >= 0: A[r, idx(h - p["L_LB"], f"lb_{k}")] = -1
            for g in range(h):
                if g + lead[g] == h:
                    A[r, idx(g, f"sea_{k}")] = -1; A[r, idx(g, "back")] = -(0.6 if k == "SH" else 0.4)
            base = (env.inv[k] if h == 0 else 0.0) + env.pipe[k][t0 + h]
            rhs.append(base); r += 1
            A[r, idx(h, f"srv_{k}")] = 1; A[r, idx(h, f"lost_{k}")] = 1; rhs.append(D[k][h]); r += 1
        A[r, idx(h, "inv_EU")] = 1
        if h > 0: A[r, idx(h - 1, "inv_EU")] = -1
        for v in ("sea_SH", "sea_SG", "lb_SH", "lb_SG", "back"): A[r, idx(h, v)] = 1
        for g in range(h):
            if g + lead[g] == h: A[r, idx(g, "srv_SH")] = -1; A[r, idx(g, "srv_SG")] = -1
        rhs.append((env.inv["EU"] if h == 0 else 0.0) + env.pipe["EU"][t0 + h]); r += 1
    A_eq = A[:r].tocsr()
    A_ub = lil_matrix((H, n)); b_ub = []
    for h in range(H):
        A_ub[h, idx(h, "lb_SH")] = 1; A_ub[h, idx(h, "lb_SG")] = 1; b_ub.append(0.0 if hz[h] else p["LB_CAP"])
    res = linprog(c, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq, b_eq=rhs, bounds=[(0, u) for u in ub], method="highs")
    if res.status != 0: return None, np.nan
    x = res.x; first = {"sea_SH": x[idx(0, "sea_SH")], "sea_SG": x[idx(0, "sea_SG")], "lb_SH": x[idx(0, "lb_SH")], "lb_SG": x[idx(0, "lb_SG")],
                         "feed_SH2SG": x[idx(0, "f12")], "feed_SG2SH": x[idx(0, "f21")]}
    return first, res.fun

def mpc(H=12, forecast_rs=None):
    """Re-solve each week with expected demand; the Red Sea / Hormuz states are assumed to stay as they are now
    (persistence forecast) unless `forecast_rs` provides another assumption."""
    def pol(env):
        p = env.p; t = env.t
        D = {k: [p["LAM"][k]] * H for k in PORTS}; B = [p["BACK"]] * H
        rs = [env.rs[t]] * H; hz = [env.hz[t]] * H
        a, _ = plan_lp(env, D, B, rs, hz, H)
        return a or {}
    return pol

def perfect_info_bound(env):
    env.reset(); T = env.T; H = T
    D = {k: list(env.D[k]) for k in PORTS}; B = list(env.B)
    _, obj = plan_lp(env, D, B, list(env.rs), list(env.hz), H)
    return obj


def mpc_oracle(H=12):
    """MPC that knows the true Red Sea and Hormuz states over its horizon (disruption foresight), expected demand."""
    def pol(env):
        p = env.p; t = env.t
        D = {k: [p["LAM"][k]] * H for k in PORTS}; B = [p["BACK"]] * H
        rs = [env.rs[min(t + h, env.T - 1)] for h in range(H)]; hz = [env.hz[min(t + h, env.T - 1)] for h in range(H)]
        a, _ = plan_lp(env, D, B, rs, hz, H)
        return a or {}
    return pol


def forecast_demand(env, k, H, use_ar=True):
    """Expected demand for weeks t..t+H-1: lambda x leave-one-year-out seasonal profile x AR(1) correction of the last
    observed deviation (only past demand is used)."""
    from ecr_demand import PROF, RHO
    p = env.p; t = env.t; lam = p["LAM"][k]; prof = PROF[k]; T = len(prof)
    dev = 0.0
    if use_ar and t > 0: dev = env.D[k][t - 1] / (lam * prof[min(t - 1, T - 1)]) - 1.0
    return [lam * prof[min(t + h, T - 1)] * (1 + (RHO[k] ** (h + 1)) * dev) for h in range(H)]

def dual_index_seasonal(sf, ss, feed_gap=0.3, use_ar=False):
    """Dual-index rule whose targets follow the forecast demand over each lead time (seasonal, optionally AR)."""
    def pol(env):
        p = env.p; Ls = env.sea_lead(env.t); a = {}
        for k in PORTS:
            f = forecast_demand(env, k, Ls + 2, use_ar)
            lf = np.mean(f[:p["L_LB"] + 1]); ls = np.mean(f[:Ls + 1])
            ipf = env.position(k, p["L_LB"] + 1); a[f"lb_{k}"] = max(0.0, sf * lf - ipf)
            ips = env.position(k, Ls + 1) + a[f"lb_{k}"]; a[f"sea_{k}"] = max(0.0, ss * ls - ips)
        gap = {k: env.inv[k] - sf * p["LAM"][k] for k in PORTS}
        if gap["SH"] > feed_gap * p["LAM"]["SH"] and gap["SG"] < 0: a["feed_SH2SG"] = min(gap["SH"], -gap["SG"])
        if gap["SG"] > feed_gap * p["LAM"]["SG"] and gap["SH"] < 0: a["feed_SG2SH"] = min(gap["SG"], -gap["SH"])
        return a
    return pol

def mpc_seasonal(H=12, use_ar=True, safety=1.0):
    """MPC with seasonal (+AR) demand forecasts; `safety` inflates forecast demand (tuned on validation)."""
    def pol(env):
        p = env.p; t = env.t
        D = {k: [safety * x for x in forecast_demand(env, k, H, use_ar)] for k in PORTS}; B = [p["BACK"]] * H
        a, _ = plan_lp(env, D, B, [env.rs[t]] * H, [env.hz[t]] * H, H)
        return a or {}
    return pol
