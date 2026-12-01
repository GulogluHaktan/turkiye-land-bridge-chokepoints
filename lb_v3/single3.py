"""Single shipment on library v3 (review round 2, item 5): all 45 episodes and the subset at major chokepoints; cluster
bootstrap by crisis (episodes at the Suez Canal and Bab el-Mandeb that overlap in time form one crisis)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
from single2 import run as run2
from shipment_replay import costs
MAJOR = {"Suez Canal", "Bab el-Mandeb Strait", "Panama Canal", "Strait of Hormuz", "Bosporus Strait", "Gibraltar Strait", "Malacca Strait", "Dover Strait"}
def crisis_ids(lib):
    lib = lib.copy(); lib["start"] = pd.to_datetime(lib["start"]); lib["end"] = pd.to_datetime(lib["end"]); cid = list(range(len(lib)))
    rs = lib.chokepoint.isin(["Suez Canal", "Bab el-Mandeb Strait"])
    idx = list(lib[rs].index)
    for a in idx:
        for b in idx:
            if a < b and lib.loc[a, "start"] <= lib.loc[b, "end"] and lib.loc[b, "start"] <= lib.loc[a, "end"]: cid[lib.index.get_loc(b)] = cid[lib.index.get_loc(a)]
    return pd.Series(cid, index=lib.index)
def summarise(df, lib, B=2000, seed=0):
    rng = np.random.default_rng(seed); cid = crisis_ids(lib); df = df.copy(); df["crisis"] = df.event.map(cid)
    ev = df.pivot_table(index="event", columns="policy", values="mean"); st = df.pivot_table(index="event", columns="policy", values="total")
    sn = df.pivot_table(index="event", columns="policy", values="n"); cr = df.drop_duplicates("event").set_index("event").crisis; C = cr.unique(); out = {}
    for p in ev.columns:
        be, bs = [], []
        for _ in range(B):
            pick = rng.choice(C, len(C)); ids = np.concatenate([cr.index[cr == c].values for c in pick])
            be.append(ev.loc[ids, p].mean()); bs.append(st.loc[ids, p].sum() / sn.loc[ids, p].sum())
        out[p] = (ev[p].mean(), np.percentile(be, [2.5, 97.5]), st[p].sum() / sn[p].sum(), np.percentile(bs, [2.5, 97.5]))
    return out
if __name__ == "__main__":
    L = pd.read_csv(ROOT + "/lb_v3/event_library_v3.csv"); C = costs()
    for name, lib in (("all v3", L), ("major chokepoints", L[L.chokepoint.isin(MAJOR)].reset_index(drop=True))):
        df = run2(lib, C); df.to_csv(f"single3_{name.replace(' ', '_')}.csv", index=False); res = summarise(df, lib)
        print(f"\n{name}: {len(lib)} episodes, {crisis_ids(lib).nunique()} crises (cluster bootstrap by crisis)")
        for p, (e, eci, s, sci) in res.items(): print(f"  {p:42s} event {e:.3f} [{eci[0]:.3f},{eci[1]:.3f}] | shipment {s:.3f} [{sci[0]:.3f},{sci[1]:.3f}]")
