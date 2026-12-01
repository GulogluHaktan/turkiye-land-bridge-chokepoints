"""Perfect-information lower bound, version 2 (review round 2, item 3). Per vessel arriving during a Red Sea disruption:
Cape now (c), wait until the reopening (w), or land bridge on any day d from arrival until the reopening (l_d; only on
days when the land bridge is available), paying (d - t) waiting days + land-bridge extra cost. A plan that waits and
then diverts via the Cape is never better than diverting at once, so it is not needed. Rail queue and empty stock as in
the environment. Valid lower bound on any non-anticipative policy of the simulator (fractional splits allowed)."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import liner_env as LE

def bound(st, params, maxwait=120, allow_wait=True):
    p = dict(LE.P, **params); RS, HZ = st["RS"], st["HZ"]; T = len(RS); needs = p.get("LB_NEEDS_HZ", True)
    avail = (~HZ) if needs else np.ones(T, bool)
    vessels = []
    for t in range(0, T, 7):
        if not RS[t]: continue
        r = 0
        while t + r < T and RS[t + r]: r += 1
        rem = r if t + r < T else None
        days = [d for d in range(t, min(T, t + (r if rem is not None else T - t), t + maxwait)) if avail[d]]
        if not allow_wait: days = [d for d in days if d == t]
        vessels.append((t, rem, days))
    cols = []; cost = []
    for i, (t, rem, days) in enumerate(vessels):
        cols.append(("c", i, None)); cost.append(p["CAPE_EXTRA"])
        if allow_wait: cols.append(("w", i, None)); cost.append(rem * p["WAIT_DAY"] if rem is not None else (T - t) * p["WAIT_DAY"] + p["CAPE_EXTRA"])
        for d in days: cols.append(("l", i, d)); cost.append((d - t) * p["WAIT_DAY"] + p["LB_EXTRA"])
    nv = len(cols); Q = nv; S = nv + T; Em = nv + 2 * T; Rt = nv + 3 * T; Pd = nv + 4 * T; n = nv + 5 * T
    c = np.zeros(n); c[:nv] = cost; ub = [None] * n
    for t in range(T):
        c[Q + t] = p["VOT"] + p["STORE"]; c[Pd + t] = p["EMPTY_COST"]; ub[S + t] = p["RAIL_CAP"] / 7.0; ub[Rt + t] = p["EMPTY_FREE"] / 7.0; ub[Em + t] = 1.0
    A = lil_matrix((len(vessels) + 2 * T, n)); b = np.zeros(len(vessels) + 2 * T)
    for j, (kind, i, d) in enumerate(cols):
        A[i, j] = 1.0
        if kind == "l": A[len(vessels) + d, j] = -1.0
    b[:len(vessels)] = 1.0
    for t in range(T):
        r = len(vessels) + t; A[r, Q + t] = 1.0; A[r, S + t] = 1.0
        if t > 0: A[r, Q + t - 1] = -1.0
        r2 = len(vessels) + T + t; A[r2, Em + t] = 1.0; A[r2, S + t] = -1.0; A[r2, Rt + t] = 1.0; A[r2, Pd + t] = 1.0
        if t > 0: A[r2, Em + t - 1] = -1.0
    res = linprog(c, A_eq=A.tocsr(), b_eq=b, bounds=[(0, u) for u in ub], method="highs")
    return res.fun if res.status == 0 else np.nan
