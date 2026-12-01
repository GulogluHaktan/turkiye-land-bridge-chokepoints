"""Single-shipment validation case on REAL chokepoint data: wait for the Suez route to reopen or divert via the Cape.

A shipment reaches the decision point (before Bab el-Mandeb) on day t. If the Suez route is disrupted (an episode of
the event library at Suez Canal or Bab el-Mandeb is running), the operator decides every day: wait one more day, or
divert via the Cape. Realised cost uses the real end date of the episode (right-censored episodes count as still
closed until the end of the data). Costs are per TEU, normalised so that the undisturbed Suez voyage costs 1.0.

Parameters (sources; the others are assumptions varied in the sensitivity runs):
- T_SUEZ = 30 days: average Shanghai-Europe sea time via Suez (Cipriani et al. 2026, Research Square preprint).
- D_CAPE = 9 days extra via the Cape (Cipriani et al. 2026 citing Deandreis et al. 2015); varied 9..14.
- OP_CAPE = +60 % operating cost of a normal-speed reroute (lower end of the 60-245 % range, Strukov 2026, TR-A).
- TIME_SHARE = 0.30: share of time cost in the Suez generalised cost (assumption; varied 0.15..0.50).
- IDLE: operating cost of one waiting day, set so that the break-even waiting time equals 25 days, the transition
  point reported by Strukov (2026). This is a calibration to a published value, not a free choice.
"""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
from survival import km

T_SUEZ, D_CAPE, OP_CAPE, TIME_SHARE, BREAK_EVEN = 30.0, 9.0, 0.60, 0.30, 25.0

def costs(time_share=TIME_SHARE, d_cape=D_CAPE, op_cape=OP_CAPE, break_even=BREAK_EVEN):
    op = 1.0 - time_share                      # operating part of the Suez generalised cost
    vot = time_share / T_SUEZ                  # time cost per day
    divert = op * op_cape + vot * d_cape       # extra cost of diverting (beyond the Suez voyage)
    idle = divert / break_even - vot           # operating cost per waiting day so that waiting `break_even` days = divert
    return dict(vot=vot, divert=divert, wait_day=vot + idle)

def disrupted_intervals(lib, cps=("Suez Canal", "Bab el-Mandeb Strait")):
    iv = [(pd.Timestamp(r.start), pd.Timestamp(r.end), bool(r.censored)) for r in lib.itertuples() if r.chokepoint in cps]
    iv.sort(); merged = []
    for s, e, c in iv:
        if merged and s <= merged[-1][1]:
            ps, pe, pc = merged[-1]; merged[-1] = (ps, max(pe, e), pc or c)
        else: merged.append((s, e, c))
    return merged

def dp_policy(train_days, train_cens, C, H=400):
    """Optimal stopping on the Kaplan-Meier curve of the training episodes: wait at elapsed e iff the expected cost of
    waiting one more day and continuing optimally is below the divert cost. Returns wait[e] for e = 0..H."""
    t, S = km(np.asarray(train_days, float), np.asarray(train_cens, bool))
    Sg = np.array([S[t <= g][-1] if (t <= g).any() else 1.0 for g in range(H + 2)])
    V = np.zeros(H + 2); wait = np.zeros(H + 1, bool); V[H + 1] = C["divert"]
    for e in range(H, -1, -1):
        p_cont = Sg[e + 1] / Sg[e] if Sg[e] > 0 else 1.0          # P(still disrupted tomorrow | disrupted at e)
        cw = C["wait_day"] + p_cont * V[e + 1]
        wait[e] = cw < C["divert"]; V[e] = min(cw, C["divert"])
    return wait

def mean_policy(train_days, train_cens, C, H=400):
    """Constant-residual rule (memoryless view): wait iff the pooled mean remaining duration x wait cost < divert cost."""
    t, S = km(np.asarray(train_days, float), np.asarray(train_cens, bool))
    m = sum(S[t <= g][-1] if (t <= g).any() else 1.0 for g in range(1, H + 1))
    return np.full(H + 1, m * C["wait_day"] < C["divert"])

def run(lib, C, policy_name, wait_rule_for_event):
    """Every day of every disruption interval a shipment arrives; returns the mean extra cost per affected shipment."""
    iv = disrupted_intervals(lib); out = []
    for k, (s, e, cens) in enumerate(iv):
        total = (e - s).days if not cens else 10**6           # censored: never reopens within the horizon
        rule = wait_rule_for_event(k)
        for a in range((e - s).days if not cens else (pd.Timestamp("2026-11-22") - s).days):
            el = a; cost = 0.0
            while True:
                rem = total - el
                if rem <= 0: break                              # reopened: sail via Suez
                w = rule[min(el, len(rule) - 1)] if isinstance(rule, np.ndarray) else rule(el, rem)
                if not w: cost += C["divert"]; break
                cost += C["wait_day"]; el += 1
            out.append((k, cost))
    df = pd.DataFrame(out, columns=["event", "cost"])
    return df

if __name__ == "__main__":
    lib = pd.read_csv(ROOT + "/lb_v3/event_library_drop70.csv")
    C = costs()
    print(f"cost units (Suez voyage = 1.0): divert {C['divert']:.3f}, waiting day {C['wait_day']:.4f}, break-even {C['divert']/C['wait_day']:.1f} days")
    iv = disrupted_intervals(lib); print("Suez-route disruption intervals:", [(str(s.date()), (e - s).days, 'censored' if c else '') for s, e, c in iv])
    allcp = lib  # training pool: all chokepoint episodes; leave the tested interval's own episodes out
    def loo(k):
        s, e, _ = iv[k]
        m = ~((lib.chokepoint.isin(["Suez Canal", "Bab el-Mandeb Strait"])) & (pd.to_datetime(lib.start) >= s) & (pd.to_datetime(lib.start) <= e))
        return lib[m]
    pols = {
        "always wait": lambda k: np.ones(401, bool),
        "always divert": lambda k: np.zeros(401, bool),
        "constant-residual rule": lambda k: mean_policy(loo(k).days, loo(k).censored, C),
        "elapsed-time optimal stopping (KM, leave-event-out)": lambda k: dp_policy(loo(k).days, loo(k).censored, C),
        "hindsight (knows remaining duration)": lambda k: (lambda el, rem: rem * C["wait_day"] < C["divert"]),
    }
    res = {}
    for name, f in pols.items():
        df = run(lib, C, name, f); res[name] = df
        per = df.groupby("event").cost.mean()
        print(f"{name:52s} mean extra cost {df.cost.mean():.3f} | per interval: " + ", ".join(f"{v:.3f}" for v in per.values))
