"""Leave-one-event-out test on all 72 chokepoint episodes with the same normalised cost structure (generic chokepoint
with a detour): for each episode, policies are fitted on the other 71 episodes; a shipment arrives on every day of the
episode (censored episodes: until the end of the data). Reports mean extra cost and regret against hindsight."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
from shipment_replay import costs, dp_policy, mean_policy
END = pd.Timestamp("2026-11-22")

def episode_costs(total, cens, n_arr, rule, C):
    out = []
    for a in range(n_arr):
        el, cost = a, 0.0
        while True:
            rem = (total - el) if not cens else 10**6
            if rem <= 0: break
            if el - a >= 400: cost += C["divert"]; break        # horizon: after 400 waiting days the shipment is diverted
            w = rule[min(el, len(rule) - 1)] if isinstance(rule, np.ndarray) else rule(el, rem)
            if not w: cost += C["divert"]; break
            cost += C["wait_day"]; el += 1
        out.append(cost)
    return np.array(out)

def evaluate(lib, C, weight="event"):
    names = ["always wait", "always divert", "constant-residual", "elapsed-time stopping", "hindsight"]
    rows = []
    for k, r in lib.iterrows():
        tr = lib.drop(index=k)
        rules = {"always wait": np.ones(401, bool), "always divert": np.zeros(401, bool),
                 "constant-residual": mean_policy(tr.days, tr.censored, C),
                 "elapsed-time stopping": dp_policy(tr.days, tr.censored, C),
                 "hindsight": (lambda el, rem: rem * C["wait_day"] < C["divert"])}
        n_arr = int(r.days) if not r.censored else (END - pd.Timestamp(r.start)).days
        for nm in names:
            cs = episode_costs(int(r.days), bool(r.censored), max(1, n_arr), rules[nm], C)
            cs = np.minimum(cs, 50.0)          # cap the cost of waiting through a censored (unended) episode
            rows.append(dict(event=k, chokepoint=r.chokepoint, days=r.days, policy=nm, cost=cs.mean(), n=len(cs)))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    lib = pd.read_csv(ROOT + "/lb_v3/event_library_drop70.csv")
    for ts in (0.15, 0.30, 0.50):
        C = costs(time_share=ts); df = evaluate(lib, C)
        piv = df.pivot_table(index="event", columns="policy", values="cost")
        reg = piv.sub(piv["hindsight"], axis=0)
        rng = np.random.default_rng(0); B = rng.integers(0, len(piv), (2000, len(piv)))
        print(f"\ntime share {ts}: mean extra cost per event (equal weight per event), regret vs hindsight [95% bootstrap over events]")
        for nm in ["always wait", "always divert", "constant-residual", "elapsed-time stopping", "hindsight"]:
            v = reg[nm].values; lo, hi = np.percentile(v[B].mean(1), [2.5, 97.5])
            print(f"  {nm:24s} cost {piv[nm].mean():6.3f}  regret {v.mean():6.3f} [{lo:.3f}, {hi:.3f}]  events where it is the best non-hindsight: {(piv.drop(columns='hindsight').idxmin(axis=1) == nm).sum()}")
