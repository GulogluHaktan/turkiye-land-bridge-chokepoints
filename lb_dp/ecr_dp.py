"""Exact DP on a small empty-container instance (review round 3): one Asian port, weekly; empties shipped from Europe by sea
(lead 2 weeks open, 3 weeks via the Cape while the Red Sea is disrupted; cost 0.10, x1.6 via the Cape) or over the land
bridge (lead 1 week, at most 2 boxes/week, cost 0.25); Poisson demand (mean 3), lost sales 1.0, holding 0.01 per box-week.
Red Sea state: Markov (open->disrupted 0.02/week, disrupted->open 0.05/week). Discount 0.995. Optimal policy by value
iteration; the tuned dual-index rule and deterministic MPC (8-week fluid LP, persistence of the disruption state) are
evaluated exactly on the same chain. Reported: discounted cost from the stationary distribution of the optimal policy and
long-run average cost."""
import itertools, os, numpy as np
from scipy.stats import poisson
from scipy.optimize import linprog
from multiprocessing import Pool
IM, PM, QM, LBM, DM = 20, 8, 6, 2, 12; LAM = 3.0; G = 0.995
SEA, CAPE, LOST, HOLD = 0.10, 1.6, 1.0, 0.01; LB = float(os.environ.get('LBC', '0.25')); P01, P10 = 0.02, 0.05
pd_ = poisson.pmf(np.arange(DM + 1), LAM); pd_[-1] += 1 - pd_.sum()
S = [(i, a1, a2, a3, z) for i in range(IM + 1) for a1 in range(PM + 1) for a2 in range(PM + 1) for a3 in range(PM + 1) for z in (0, 1)]
NS = len(S); IDX = {s: k for k, s in enumerate(S)}; A = [(q, l) for q in range(QM + 1) for l in range(LBM + 1)]; NA = len(A)
PZ = np.array([[1 - P01, P01], [P10, 1 - P10]])
NX = np.zeros((NS, NA, DM + 1), np.int64); C = np.zeros((NS, NA, DM + 1)); OK = np.ones((NS, NA), bool)
for k, (i, a1, a2, a3, z) in enumerate(S):
    I1 = min(IM, i + a1)
    for j, (q, l) in enumerate(A):
        n1, n2, n3 = a2 + l, a3 + (q if z == 0 else 0), (q if z == 1 else 0)
        if max(n1, n2, n3) > PM: OK[k, j] = False; C[k, j] = 1e6; NX[k, j] = k - z; continue
        for d in range(DM + 1):
            srv = min(I1, d); NX[k, j, d] = IDX[(I1 - srv, n1, n2, n3, 0)]
            C[k, j, d] = SEA * (CAPE if z else 1.0) * q + LB * l + LOST * (d - srv) + HOLD * (I1 - srv)
EC = (C * pd_).sum(2); ZS = np.array([s[4] for s in S])
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
def Pmat(pol):
    r = np.arange(NS); nx = NX[r, pol]; pz1 = PZ[ZS, 1]
    w = pd_[None, :] * np.ones((NS, 1)); rows = np.repeat(r, DM + 1)
    data = np.r_[(w * (1 - pz1)[:, None]).ravel(), (w * pz1[:, None]).ravel()]
    cols = np.r_[nx.ravel(), nx.ravel() + 1]
    return sp.csr_matrix((data, (np.r_[rows, rows], cols)), shape=(NS, NS))
def evaluate(pol):
    return spsolve((sp.identity(NS, format="csc") - G * Pmat(pol)).tocsc(), EC[np.arange(NS), pol])
def cont(V):
    pz1 = PZ[ZS, 1][:, None, None]
    return ((1 - pz1) * V[NX] + pz1 * V[NX + 1]) @ pd_
def vi():
    pol = dual_index(1.5, 4.0)
    for it in range(100):
        V = evaluate(pol); Q = EC + G * cont(V); new = Q.argmin(1)
        new = np.where(Q[np.arange(NS), new] < Q[np.arange(NS), pol] - 1e-10, new, pol)
        if (new == pol).all(): break
        pol = new
    print("policy iteration steps", it, flush=True); return V, pol
def stationary(pol, iters=3000):
    PT = Pmat(pol).T.tocsr(); x = np.zeros(NS); x[IDX[(10, 3, 3, 0, 0)]] = 1.0
    for _ in range(iters): x = PT @ x
    return x
def avg_cost(pol, pi): return float(pi @ EC[np.arange(NS), pol])
def dual_index(sf, ss):
    pol = np.zeros(NS, np.int64)
    for k, (i, a1, a2, a3, z) in enumerate(S):
        l = int(min(LBM, max(0, round(sf * LAM - (i + a1)))))
        q = int(min(QM, max(0, round(ss * LAM - (i + a1 + a2 + a3 + l)))))
        j = A.index((q, l))
        while not OK[k, j] and q > 0: q -= 1; j = A.index((q, l))
        while not OK[k, j] and l > 0: l -= 1; j = A.index((q, l))
        pol[k] = j
    return pol
H = 8
def mpc_action(arg):
    k, sf = arg; i, a1, a2, a3, z = S[k]; L = 3 if z else 2; m = CAPE if z else 1.0
    # vars per week h: q, l, srv, lost, inv  (5H)
    n = 5 * H; c = np.zeros(n); Aeq = []; beq = []; bnd = []
    for h in range(H):
        c[5 * h:5 * h + 5] = [SEA * m * G ** h, LB * G ** h, 0, LOST * G ** h, HOLD * G ** h]
        bnd += [(0, QM), (0, LBM), (0, None), (0, None), (0, IM)]
    fixed = [a1, a2, a3] + [0] * H
    for h in range(H):
        row = np.zeros(n); row[5 * h + 4] = 1; row[5 * h + 2] = 1
        if h > 0: row[5 * (h - 1) + 4] = -1
        if h - 1 >= 0: row[5 * (h - 1) + 1] = -1
        if h - L >= 0: row[5 * (h - L)] = -1
        Aeq.append(row); beq.append((i if h == 0 else 0) + fixed[h])
        row = np.zeros(n); row[5 * h + 2] = 1; row[5 * h + 3] = 1; Aeq.append(row); beq.append(LAM * sf)
    # timing: arrivals at week h are available at h; orders at h arrive at h+1 (LB) or h+L (sea), state a1 arrives now
    res = linprog(c, A_eq=np.array(Aeq), b_eq=beq, bounds=bnd, method="highs")
    q, l = (int(round(res.x[0])), int(round(res.x[1]))) if res.status == 0 else (0, 0)
    j = A.index((q, l))
    while not OK[k, j] and q > 0: q -= 1; j = A.index((q, l))
    while not OK[k, j] and l > 0: l -= 1; j = A.index((q, l))
    return j
if __name__ == "__main__":
    print(f"states {NS}, actions {NA}", flush=True)
    Vs, pol_opt = vi(); pi = stationary(pol_opt); print("optimal done", flush=True)
    grid = list(itertools.product(np.arange(0.0, 3.01, 0.25), np.arange(1.0, 9.01, 0.25)))
    def score(pol): return float(pi @ evaluate(pol))
    best = min(grid, key=lambda g: score(dual_index(*g))); pol_di = dual_index(*best); print("rule tuned", best, flush=True)
    mp = {}
    with Pool(12) as p:
        for sf in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5):
            pol = np.array(p.map(mpc_action, [(k, sf) for k in range(NS)], chunksize=500)); mp[sf] = (score(pol), pol); print("MPC safety", sf, mp[sf][0], flush=True)
    sbest = min(mp, key=lambda x: mp[x][0]); pol_mpc = mp[sbest][1]; print("MPC safety tuned", sbest, flush=True)
    res = {}
    for nm, pol in (("optimal", pol_opt), ("tuned dual-index rule", pol_di), ("MPC (8-week fluid LP, tuned safety)", pol_mpc)):
        res[nm] = (score(pol), avg_cost(pol, stationary(pol)))
    o, r = res["optimal"], res["tuned dual-index rule"]
    for nm, (dv, ac) in res.items():
        print(f"{nm:38s} discounted {dv:9.3f} ({100*(dv-o[0])/o[0]:+.2f}% vs optimal) | average/week {ac:.4f} ({100*(ac-o[1])/o[1]:+.2f}%)")
    for nm, pol in (("optimal", pol_opt), ("rule", pol_di), ("MPC", pol_mpc)):
        st = stationary(pol); lbuse = np.array([A[j][1] for j in pol]); print(f"{nm}: share of time using the land bridge {100*st[lbuse > 0].sum():.1f}%, mean LB boxes/week {st @ lbuse:.3f}, in disrupted weeks {100*st[(lbuse > 0) & (ZS == 1)].sum() / st[ZS == 1].sum():.1f}%")
    print("LB cost", LB)
    m = res["MPC (8-week fluid LP, tuned safety)"]
    print(f"share of the rule-optimal gap closed by MPC: discounted {100*(r[0]-m[0])/(r[0]-o[0]):.0f}%, average {100*(r[1]-m[1])/(r[1]-o[1]):.0f}%")
