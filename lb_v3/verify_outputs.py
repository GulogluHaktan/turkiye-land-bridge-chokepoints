"""Stores the outputs behind numbers that the review could not verify from saved files."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd, json
sys.path.insert(0, ROOT + "/lb_v3")
from events2 import false_rate
from ecr_demand import IDX, PROF, RHO
import calendars2 as C2
out = []
out.append(f"false episodes on Poisson noise, per chokepoint-year: v2 settings (min 3 d, base 15) {false_rate(3, 15.0, reps=10):.4f}; v1-like (min 1 d, base 8) {false_rate(1, 8.0, reps=10):.4f}")
df = pd.read_csv(ROOT + "/realdata/ports_daily.csv", parse_dates=["date"])
for code, name in (("SH", "Shanghai"), ("SG", "Singapore")):
    w = df[df.portname == name].set_index("date").export_container.resample("W").sum(); w = w[w.index >= "2019-01-06"].iloc[:411]
    wk = np.minimum(w.index.isocalendar().week.values.astype(int), 52); s = pd.Series(w.values).groupby(wk).mean()
    des = IDX[code] / PROF[code]
    out.append(f"{name}: seasonal index {s.min()/s.mean():.2f}-{s.max()/s.mean():.2f}; deseasonalised CV {np.std(des):.2f}; AR(1) {RHO[code]:.2f}")
rr = C2.real_record("documented"); rr3 = C2.real_record("v3")
out.append(f"Red Sea-Hormuz overlap, real record: documented Hormuz {100*np.sum(rr['RS']&rr['HZ'])/rr['RS'].sum():.1f}%, all v3 Hormuz episodes {100*np.sum(rr3['RS']&rr3['HZ'])/rr3['RS'].sum():.1f}%")
open("verification_outputs.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
