"""Stochastic MPC for the empty-container network (review round 2, item 4): every week, N scenarios over H weeks are
sampled (Poisson demand around the mean or the forecast; Red Sea disruption continuation from the Kaplan-Meier curve of
library v3 given the elapsed duration, onsets with the library rate when open). One LP over all scenarios with common
first-week decisions (non-anticipativity) is solved; the first week is applied."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, block_diag, vstack, hstack, csr_matrix
from ecr import PORTS
from ecr_policies import VARS
from survival import km
L3 = pd.read_csv(ROOT + "/lb_v3/event_library_v3.csv")
_t, _S = km(L3.days.values.astype(float), L3.censored.values.astype(bool))
SG = np.array([_S[_t <= g][-1] if (_t <= g).any() else 1.0 for g in range(3000)])

def build(env, D, B, rs, hz, H):
    p = env.p; nv = len(VARS); idx = lambda h, v: h * nv + VARS.index(v); n = H * nv
    c = np.zeros(n); ub = [None] * n; lead = [p["L_CAPE"] if rs[h] else p["L_SUEZ"] for h in range(H)]
    for h in range(H):
        m = p["CAPE_MULT"] if rs[h] else 1.0
        c[idx(h, "sea_SH")] = c[idx(h, "sea_SG")] = p["SEA"] * m; c[idx(h, "lb_SH")] = c[idx(h, "lb_SG")] = p["LB"]
        c[idx(h, "f12")] = c[idx(h, "f21")] = p["FEEDER"]; c[idx(h, "lost_SH")] = c[idx(h, "lost_SG")] = p["LOST"]
        for k in ("inv_SH", "inv_SG", "inv_EU"): c[idx(h, k)] = p["HOLD"]
        ub[idx(h, "back")] = B[h]; ub[idx(h, "lb_SH")] = ub[idx(h, "lb_SG")] = 0.0 if hz[h] else None
    rows = []; rhs = []; A = lil_matrix((7 * H, n)); r = 0; t0 = env.t
    for h in range(H):
        for k, fo, fi in (("SH", "f12", "f21"), ("SG", "f21", "f12")):
            A[r, idx(h, f"inv_{k}")] = 1; A[r, idx(h, f"srv_{k}")] = 1; A[r, idx(h, fo)] = 1
            if h > 0: A[r, idx(h - 1, f"inv_{k}")] = -1
            if h - p["L_FEED"] >= 0: A[r, idx(h - p["L_FEED"], fi)] = -1
            if h - p["L_LB"] >= 0: A[r, idx(h - p["L_LB"], f"lb_{k}")] = -1
            for g in range(h):
                if g + lead[g] == h: A[r, idx(g, f"sea_{k}")] = -1; A[r, idx(g, "back")] = -(0.6 if k == "SH" else 0.4)
            rhs.append((env.inv[k] if h == 0 else 0.0) + env.pipe[k][t0 + h]); r += 1
            A[r, idx(h, f"srv_{k}")] = 1; A[r, idx(h, f"lost_{k}")] = 1; rhs.append(D[k][h]); r += 1
        A[r, idx(h, "inv_EU")] = 1
        if h > 0: A[r, idx(h - 1, "inv_EU")] = -1
        for v in ("sea_SH", "sea_SG", "lb_SH", "lb_SG", "back"): A[r, idx(h, v)] = 1
        for g in range(h):
            if g + lead[g] == h: A[r, idx(g, "srv_SH")] = -1; A[r, idx(g, "srv_SG")] = -1
        rhs.append((env.inv["EU"] if h == 0 else 0.0) + env.pipe["EU"][t0 + h]); r += 1
    A_ub = lil_matrix((H, n)); b_ub = []
    for h in range(H): A_ub[h, idx(h, "lb_SH")] = 1; A_ub[h, idx(h, "lb_SG")] = 1; b_ub.append(env.p["LB_CAP"])
    return c, A[:r].tocsr(), np.array(rhs), A_ub.tocsr(), np.array(b_ub), ub, idx

def sample_state_path(env, rng, H, el_days):
    """Red Sea path over H weeks given the current state; Hormuz held as now."""
    t = env.t; rs = []; on = bool(env.rs[t]); e = el_days
    rate_w = 2 / (2883 / 7)                                   # library rate of Red Sea onsets per week
    for h in range(H):
        rs.append(on)
        if on:
            p_end = 1 - SG[min(e + 7, 2999)] / max(SG[min(e, 2999)], 1e-9); on = rng.random() > p_end; e += 7
        else:
            on = rng.random() < rate_w; e = 0
    return rs

def smpc(H=12, N=8, use_forecast=False, seed=0):
    rng = np.random.default_rng(seed); state = {"el": 0}
    def pol(env):
        t = env.t; state["el"] = state["el"] + 7 if env.rs[t] else 0
        blocks = []; rhs_eq = []; Aubs = []; bubs = []; ubs = []; cs = []
        for s in range(N):
            if use_forecast:
                from ecr_policies import forecast_demand
                mean = {k: forecast_demand(env, k, H, True) for k in PORTS}
            else:
                mean = {k: [env.p["LAM"][k]] * H for k in PORTS}
            D = {k: rng.poisson(np.maximum(mean[k], 0)).astype(float).tolist() for k in PORTS}; B = rng.poisson(env.p["BACK"], H).astype(float).tolist()
            rs = sample_state_path(env, rng, H, state["el"]); hz = [env.hz[t]] * H
            c, Aeq, beq, Aub, bub, ub, idx = build(env, D, B, rs, hz, H)
            cs.append(c / N); blocks.append(Aeq); rhs_eq.append(beq); Aubs.append(Aub); bubs.append(bub); ubs += ub
        n1 = len(cs[0]); first = [idx(0, v) for v in ("sea_SH", "sea_SG", "lb_SH", "lb_SG", "f12", "f21")]
        link = lil_matrix(((N - 1) * len(first), N * n1)); r = 0
        for s in range(1, N):
            for j in first: link[r, j] = 1; link[r, s * n1 + j] = -1; r += 1
        Aeq = vstack([block_diag(blocks), link.tocsr()]); beq = np.concatenate(rhs_eq + [np.zeros(r)])
        res = linprog(np.concatenate(cs), A_ub=block_diag(Aubs), b_ub=np.concatenate(bubs), A_eq=Aeq, b_eq=beq,
                      bounds=[(0, u) for u in ubs], method="highs")
        if res.status != 0: return {}
        x = res.x
        return {"sea_SH": x[idx(0, "sea_SH")], "sea_SG": x[idx(0, "sea_SG")], "lb_SH": x[idx(0, "lb_SH")], "lb_SG": x[idx(0, "lb_SG")],
                "feed_SH2SG": x[idx(0, "f12")], "feed_SG2SH": x[idx(0, "f21")]}
    return pol
