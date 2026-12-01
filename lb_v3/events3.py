"""Event library v3 (review round 2, item 5): v2 minus suspected data artefacts. An episode is flagged when (a) episodes
start at >= 3 other chokepoints within 5 days and (b) the all-chokepoint daily transit total on its onset day is >= 10 %
below the mean of the 7 preceding days (a global coverage dip rather than a local disruption)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import pandas as pd, numpy as np
L = pd.read_csv(ROOT + "/lb_v3/event_library_main.csv", parse_dates=["start", "end"])
df = pd.read_csv(ROOT + "/realdata/chokepoints_daily.csv", parse_dates=["date"])
tot = df.groupby("date").n_total.sum()
def global_dip(d):
    prev = tot.loc[d - pd.Timedelta(days=7):d - pd.Timedelta(days=1)].mean()
    win = tot.loc[d - pd.Timedelta(days=2):d + pd.Timedelta(days=2)].min()
    return win <= 0.9 * prev
flag = []
for r in L.itertuples():
    others = L[(L.chokepoint != r.chokepoint) & ((L.start - r.start).abs() <= pd.Timedelta(days=5))]
    flag.append(len(others) >= 3 and global_dip(r.start))
L["artefact"] = flag
print(f"flagged {sum(flag)} of {len(L)}:", list(zip(L[L.artefact].chokepoint, L[L.artefact].start.dt.date.astype(str))))
V3 = L[~L.artefact].drop(columns="artefact"); V3.to_csv(ROOT + "/lb_v3/event_library_v3.csv", index=False)
print(f"library v3: {len(V3)} episodes ({V3.censored.sum()} censored) at {V3.chokepoint.nunique()} chokepoints")
print("Hormuz in v3:", list(zip(V3[V3.chokepoint=='Strait of Hormuz'].start.dt.date.astype(str), V3[V3.chokepoint=='Strait of Hormuz'].days)))
