"""Single shipment, review round 1 items 1 and 3: library v2 (event_library_main.csv), leave-one-event-out.
Policies: always divert, always wait, tuned timeout K (K chosen on the training events), KM stopping (elapsed time),
Weibull stopping, stratified KM stopping (strata = pre-onset traffic level below/above the training median),
hindsight. Results weighted per event and per shipment (one shipment per day of disruption); cluster bootstrap by chokepoint."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
from scipy.optimize import minimize
from survival import km
from shipment_replay import costs
END = pd.Timestamp("2026-11-22"); H = 400

def surv_km(days, cens):
    t, S = km(np.asarray(days, float), np.asarray(cens, bool))
    return np.array([S[t <= g][-1] if (t <= g).any() else 1.0 for g in range(H + 2)])

def surv_weibull(days, cens):
    d = np.asarray(days, float); c = np.asarray(cens, bool)
    def nll(p):
        k, lam = np.exp(p); z = (d / lam) ** k
        return -(np.sum((~c) * (np.log(k / lam) + (k - 1) * np.log(d / lam))) - np.sum(z))
    k, lam = np.exp(minimize(nll, [0.0, np.log(d.mean())], method="Nelder-Mead").x)
    g = np.arange(H + 2); return np.exp(-(g / lam) ** k)

def stop_rule(Sg, C):
    V = np.zeros(H + 2); wait = np.zeros(H + 1, bool); V[H + 1] = C["divert"]
    for e in range(H, -1, -1):
        pc = Sg[e + 1] / Sg[e] if Sg[e] > 1e-12 else 1.0
        cw = C["wait_day"] + pc * V[e + 1]; wait[e] = cw < C["divert"]; V[e] = min(cw, C["divert"])
    return wait

def ep_costs(total, cens, n_arr, rule, C):
    out = []
    for a in range(n_arr):
        el, cost = a, 0.0
        while True:
            rem = (total - el) if not cens else 10**6
            if rem <= 0: break
            if el - a >= H: cost += C["divert"]; break
            w = rule(el, rem)
            if not w: cost += C["divert"]; break
            cost += C["wait_day"]; el += 1
        out.append(cost)
    return np.array(out)

def timeout_rule(K): return lambda el, rem, a=None: el < K

def tune_K(tr, C, weight):
    best = None
    for K in [0, 1, 2, 3, 4, 5, 7, 10, 14, 21, 28, 42, 60]:
        tot = 0.0; n = 0
        for r in tr.itertuples():
            n_arr = int(r.days) if not r.censored else (END - pd.Timestamp(r.start)).days
            cs = ep_costs(int(r.days), bool(r.censored), max(1, n_arr), lambda el, rem: el < K, C)
            tot += cs.sum() if weight == "shipment" else cs.mean(); n += len(cs) if weight == "shipment" else 1
        if best is None or tot / n < best[0]: best = (tot / n, K)
    return best[1]

def run(lib, C):
    rows = []
    for k, r in lib.iterrows():
        tr = lib.drop(index=k)
        n_arr = int(r.days) if not r.censored else (END - pd.Timestamp(r.start)).days
        med = tr.pre.median(); strat = tr[(tr.pre < med) == (r.pre < med)]
        rules = {"always divert": lambda el, rem: False, "always wait": lambda el, rem: True,
                 "timeout (K tuned, event weight)": None, "timeout (K tuned, shipment weight)": None,
                 "KM stopping": stop_rule(surv_km(tr.days, tr.censored), C),
                 "Weibull stopping": stop_rule(surv_weibull(tr.days, tr.censored), C),
                 "stratified KM stopping (pre-onset level)": stop_rule(surv_km(strat.days, strat.censored), C),
                 "hindsight": lambda el, rem: rem * C["wait_day"] < C["divert"]}
        Ke = tune_K(tr, C, "event"); Ks = tune_K(tr, C, "shipment")
        rules["timeout (K tuned, event weight)"] = lambda el, rem, K=Ke: el < K
        rules["timeout (K tuned, shipment weight)"] = lambda el, rem, K=Ks: el < K
        for nm, f in rules.items():
            g = (lambda el, rem, w=f: bool(w[min(el, H)])) if isinstance(f, np.ndarray) else f
            cs = np.minimum(ep_costs(int(r.days), bool(r.censored), max(1, n_arr), g, C), 50.0)
            rows.append(dict(event=k, chokepoint=r.chokepoint, policy=nm, mean=cs.mean(), total=cs.sum(), n=len(cs)))
    return pd.DataFrame(rows)

def summarise(df, B=2000, seed=0):
    rng = np.random.default_rng(seed); cps = df.chokepoint.unique(); pol = df.policy.unique()
    ev = df.pivot_table(index="event", columns="policy", values="mean"); sh_t = df.pivot_table(index="event", columns="policy", values="total")
    sh_n = df.pivot_table(index="event", columns="policy", values="n"); cp_of = df.drop_duplicates("event").set_index("event").chokepoint
    res = {}
    boots = {p: ([], []) for p in pol}
    for _ in range(B):
        pick = rng.choice(cps, len(cps)); idx = np.concatenate([cp_of.index[cp_of == c].values for c in pick])
        for p in pol:
            boots[p][0].append(ev.loc[idx, p].mean()); boots[p][1].append(sh_t.loc[idx, p].sum() / sh_n.loc[idx, p].sum())
    for p in pol:
        res[p] = dict(event=ev[p].mean(), event_ci=np.percentile(boots[p][0], [2.5, 97.5]),
                      shipment=sh_t[p].sum() / sh_n[p].sum(), shipment_ci=np.percentile(boots[p][1], [2.5, 97.5]))
    return res

if __name__ == "__main__":
    lib = pd.read_csv(ROOT + "/lb_v3/event_library_main.csv")
    C = costs(); df = run(lib, C); df.to_csv("single2_results.csv", index=False); res = summarise(df)
    print(f"library v2: {len(lib)} episodes; cluster bootstrap over {lib.chokepoint.nunique()} chokepoints")
    for p, v in res.items():
        print(f"  {p:42s} event-weighted {v['event']:.3f} [{v['event_ci'][0]:.3f},{v['event_ci'][1]:.3f}] | shipment-weighted {v['shipment']:.3f} [{v['shipment_ci'][0]:.3f},{v['shipment_ci'][1]:.3f}]")
