"""Event library of chokepoint disruptions from IMF PortWatch daily transits.

Definition (fixed baseline, so that persistent shocks such as the Red Sea crisis are detected):
- baseline_t = median daily transits over days t-120 .. t-30; it is FROZEN while an episode is running.
- start: the 7-day centred moving average falls below DROP x baseline AND below DROP x the median of the same
  season one year earlier (days t-379 .. t-351), so that recurring seasonal dips are not counted.
- end: the moving average stays at or above REC x baseline for 7 consecutive days (sustained recovery);
  episodes still running at the end of the data are right-censored.
Only chokepoints with a baseline of at least 8 transits per day are used.
"""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
DATA = ROOT + "/realdata/chokepoints_daily.csv"

def episodes(s, drop=0.7, rec=0.8, hold=7, minbase=8.0):
    ma = s.rolling(7, center=True, min_periods=4).mean()
    out = []; run = False; base = np.nan; start = None; ok = 0
    vals = s.values; idx = s.index
    for k in range(len(s)):
        if not run:
            lo, hi = k - 120, k - 30
            if lo < 0: continue
            base = float(np.median(vals[lo:hi]))
            seas = np.nan
            if k - 365 - 14 >= 0:                                  # same season one year earlier (removes recurring seasonal dips)
                seas = float(np.median(vals[k - 365 - 14:k - 365 + 15]))
            seas_ok = np.isnan(seas) or ma.iloc[k] < drop * seas
            if base >= minbase and ma.iloc[k] < drop * base and seas_ok:
                run = True; start = k; ok = 0; frozen = base
        else:
            ok = ok + 1 if ma.iloc[k] >= rec * frozen else 0
            if ok >= hold:
                end = k - hold + 1
                out.append(dict(start=idx[start], end=idx[end], days=end - start, censored=False, base=frozen,
                                depth=1 - float(s.iloc[start:end].mean()) / frozen))
                run = False
    if run:
        out.append(dict(start=idx[start], end=idx[-1], days=len(s) - start, censored=True, base=frozen,
                        depth=1 - float(s.iloc[start:].mean()) / frozen))
    return out

def library(drop=0.7, rec=0.8):
    df = pd.read_csv(DATA, parse_dates=["date"])
    rows = []
    for cp, g in df.groupby("portname"):
        s = g.set_index("date")["n_total"].asfreq("D").fillna(0.0)
        for e in episodes(s, drop, rec): rows.append(dict(chokepoint=cp, **e))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    drop = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
    L = library(drop)
    L.to_csv(f"event_library_drop{int(drop*100)}.csv", index=False)
    print(f"drop={drop}: {len(L)} episodes at {L.chokepoint.nunique()} chokepoints; censored {L.censored.sum()}")
    print("duration (days): " + ", ".join(f"p{q}={np.percentile(L.days, q):.0f}" for q in (25, 50, 75, 90, 99)) + f", max={L.days.max()}")
    big = L[L.days >= 7].sort_values("days", ascending=False)
    print(big[["chokepoint", "start", "days", "censored", "depth"]].head(25).to_string(index=False))
