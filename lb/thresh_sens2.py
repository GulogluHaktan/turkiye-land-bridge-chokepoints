"""Detection-threshold sensitivity (review round 3): rebuild the library with other drop/recovery thresholds (baseline >= 15,
min 3 days, same artefact filter as v3) and rerun the single-shipment comparison (leave-one-event-out)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb")
from events2 import episodes, DATA
from single2 import run as run2
from single3 import summarise
from shipment_replay import costs
df = pd.read_csv(DATA, parse_dates=["date"]); tot = df.groupby("date").n_total.sum()
def gdip(d):
    prev = tot.loc[d - pd.Timedelta(days=7):d - pd.Timedelta(days=1)].mean(); win = tot.loc[d - pd.Timedelta(days=2):d + pd.Timedelta(days=2)].min(); return win <= 0.9 * prev
def lib(drop, rec):
    rows = []
    for cp, g in df.groupby("portname"):
        s = g.set_index("date")["n_total"].asfreq("D").fillna(0.0)
        for e in episodes(s, drop=drop, rec=rec, minbase=15.0, min_len=3): rows.append(dict(chokepoint=cp, **e))
    L = pd.DataFrame(rows)
    fl = [len(L[(L.chokepoint != r.chokepoint) & ((L.start - r.start).abs() <= pd.Timedelta(days=5))]) >= 3 and gdip(r.start) for r in L.itertuples()]
    return L[~np.array(fl)].reset_index(drop=True)
C = costs()
for drop, rec in ((0.7, 0.8), (0.6, 0.8), (0.8, 0.8), (0.7, 0.7), (0.7, 0.9), (0.6, 0.7), (0.8, 0.9)):
    L = lib(drop, rec); res = summarise(run2(L, C), L, B=1000)
    g = lambda p, i: res[p][i]; print("ROW", drop, rec, len(L), " ".join(f"{p}={res[p][0]:.3f}|{res[p][2]:.3f}" for p in res), flush=True)
    print(f"drop {drop} rec {rec}: {len(L)} episodes ({int(L.censored.sum())} cens.) | event: divert {g('always divert',0):.3f} timeout {g('timeout (K tuned, event weight)',0):.3f} KM {g('KM stopping',0):.3f} hindsight {g('hindsight',0):.3f} | shipment: divert {g('always divert',2):.3f} timeout {g('timeout (K tuned, shipment weight)',2):.3f} hindsight {g('hindsight',2):.3f} wait {g('always wait',2):.2f}", flush=True)
