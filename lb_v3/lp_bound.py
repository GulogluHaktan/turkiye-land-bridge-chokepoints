"""Perfect-information lower bound for the single-service liner model (LP relaxation, HiGHS).
For a known calendar, each vessel arriving during a Red Sea disruption splits its load into: Cape (c), land bridge on
arrival day (l; only if Hormuz is open), or waiting until the reopening day (w, cost = remaining days x WAIT_DAY; if the
disruption outlasts the horizon, waiting ends with a Cape diversion at the horizon). Rail queue and empty stock follow
the environment's daily dynamics (service s_t <= cap/7, queue cost per load-day VOT+STORE; empties: free return
EMPTY_FREE/7 per day, paid repositioning of the stock above 1.0 at EMPTY_COST). Waiting at intermediate days is not
needed in a perfect-information plan (a vessel either waits to the reopening or leaves at once), so the LP is a valid
lower bound on any non-anticipative policy of the environment."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import liner_env as LE

def bound(st, params):
    p = dict(LE.P, **params); RS, HZ = st["RS"], st["HZ"]; T = len(RS)
    arr = [t for t in range(0, T, 7) if RS[t]]                     # vessels that face a disruption at arrival
    rem = []
    for t in arr:
        r = 0
        while t + r < T and RS[t + r]: r += 1
        rem.append(r if t + r < T else None)
    nV = len(arr); iv = lambda k, j: 3 * k + j                    # c, l, w per vessel
    base = 3 * nV; Q = base; Sv = base + T; Em = base + 2 * T; Rt = base + 3 * T; Pd = base + 4 * T; nX = base + 5 * T
    cost = np.zeros(nX); ub = [None] * nX
    for k, t in enumerate(arr):
        cost[iv(k, 0)] = p["CAPE_EXTRA"]; cost[iv(k, 1)] = p["LB_EXTRA"]
        cost[iv(k, 2)] = (rem[k] * p["WAIT_DAY"]) if rem[k] is not None else ((T - t) * p["WAIT_DAY"] + p["CAPE_EXTRA"])
        if HZ[t]: ub[iv(k, 1)] = 0.0
    for t in range(T):
        cost[Q + t] = p["VOT"] + p["STORE"]; cost[Pd + t] = p["EMPTY_COST"]
        ub[Sv + t] = p["RAIL_CAP"] / 7.0; ub[Rt + t] = p["EMPTY_FREE"] / 7.0; ub[Em + t] = 1.0
    A = lil_matrix((nV + 2 * T, nX)); b = np.zeros(nV + 2 * T)
    for k in range(nV):
        for j in range(3): A[k, iv(k, j)] = 1.0
        b[k] = 1.0
    lb_arr = {t: k for k, t in enumerate(arr)}
    for t in range(T):                                           # queue: Q_t = Q_{t-1} + l_arrivals_t - s_t
        r = nV + t; A[r, Q + t] = 1.0; A[r, Sv + t] = 1.0
        if t > 0: A[r, Q + t - 1] = -1.0
        if t in lb_arr: A[r, iv(lb_arr[t], 1)] = -1.0
        r2 = nV + T + t; A[r2, Em + t] = 1.0; A[r2, Sv + t] = -1.0; A[r2, Rt + t] = 1.0; A[r2, Pd + t] = 1.0
        if t > 0: A[r2, Em + t - 1] = -1.0
    bounds = [(0, u) for u in ub]
    res = linprog(cost, A_eq=A.tocsr(), b_eq=b, bounds=bounds, method="highs")
    return res.fun if res.status == 0 else np.nan

if __name__ == "__main__":
    import liner_fix as LF, itertools
    test = LF.calendars(60, 0); val = LF.calendars(30, 5000)
    for cap in (0.25, 0.5, 1.0):
        params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); fo, to, hs = LF.rules(params)
        qs = (0.0, 0.25, 0.5, 1.0, 2.0, np.inf)
        kq = min(itertools.product((0, 3, 7, 14), qs), key=lambda x: LF.run(params, to(*x), val).mean())
        rule = LF.run(params, to(*kq), test); cape = LF.run(params, lambda e, o: 1, test)
        lb = np.array([bound(st, params) for st in test])
        print(f"cap {cap}: always Cape {cape.mean():.2f} | tuned rule {rule.mean():.2f} | perfect-information LP bound {lb.mean():.2f} | headroom of the rule over the bound {100*(rule.mean()-lb.mean())/rule.mean():.1f}%", flush=True)
