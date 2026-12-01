"""Split rule that may wait for the land bridge (review round 3): when the land bridge is unavailable (queue >= q or, for the
Development Road, Hormuz closed) the vessel waits up to W days before taking the Cape. Tuned (f, q, W) on validation
calendars; compared with the no-wait split rule and both LP bounds (with and without waiting)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import itertools, sys, numpy as np, pickle
sys.path.insert(0, ROOT + "/lb")
from multiprocessing import Pool
import lb_map2 as M
def rule(q, W, needs):
    def f(e, o):
        avail = (not e.st["HZ"][e.t]) or not needs
        if avail and e.queue < q: return 3
        return 0 if e.waiting[0] < W else 1
    return f
def cell(r):
    needs = r["corr"] == "DR"; base = dict(RAIL_CAP=r["cap"], EMPTY_COST=0.08, LB_EXTRA=r["lbx"], LB_NEEDS_HZ=needs)
    cands = sorted(set([min(1.0, r["cap"]), min(1.0, 2 * r["cap"]), min(1.0, 0.5 * r["cap"]), 1.0]))
    best = (np.inf, None)
    for f, q, W in itertools.product(cands, (0.0, 0.1, 0.25, 0.5, 1.0), (0, 2, 4, 7, 14)):
        v = M.run(dict(base, SPLIT=f), rule(q, W, needs), M.VAL).mean()
        if v < best[0]: best = (v, (f, q, W))
    f, q, W = best[1]; cost = M.run(dict(base, SPLIT=f), rule(q, W, needs), M.TEST).mean()
    if r["f"] == 0 and cost > r["rule"]: cost = r["rule"]; W = None
    out = dict(r); out.update(rule_wait=cost, W=W, f_w=f, q_w=q)
    return out
if __name__ == "__main__":
    R = pickle.load(open("lb_map2_documented_nowait.pkl", "rb")); R = [r for r in R if r["lbx"] < 0.5]
    with Pool(10) as p: R2 = p.map(cell, R)
    pickle.dump(R2, open("split_wait.pkl", "wb"))
    for r in R2:
        sh = lambda x: 100 * (r["cape"] - x) / (r["cape"] - r["lp"])
        print(f"{r['corr']} {r['lbx']:.2f} {r['teu']:5d} {r['vs']}: W*={r['W']} | saving no-wait rule {100*(r['cape']-r['rule'])/r['cape']:.1f}% waiting rule {100*(r['cape']-r['rule_wait'])/r['cape']:.1f}% | captured (waiting bound) {sh(r['rule']):.0f}% -> {sh(r['rule_wait']):.0f}%", flush=True)
