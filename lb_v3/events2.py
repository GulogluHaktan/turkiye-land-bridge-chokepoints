"""Event library v2 (review round 1, item 2): trailing 7-day moving average (no look-ahead), same baseline/seasonal
rules as v1, plus a minimum length of MIN_LEN days. False-episode rate measured on synthetic Poisson series with no
disruption (rate = the real baseline of each chokepoint)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import sys, numpy as np, pandas as pd
DATA = ROOT + "/realdata/chokepoints_daily.csv"

def episodes(s, drop=0.7, rec=0.8, hold=7, minbase=8.0, min_len=1):
    ma = s.rolling(7, min_periods=4).mean()                     # trailing: uses days t-6..t only
    vals = s.values; idx = s.index; out = []; run = False
    for k in range(len(s)):
        if not run:
            if k - 120 < 0: continue
            base = float(np.median(vals[k - 120:k - 30]))
            seas = float(np.median(vals[k - 379:k - 350])) if k - 379 >= 0 else np.nan
            if base >= minbase and ma.iloc[k] < drop * base and (np.isnan(seas) or ma.iloc[k] < drop * seas):
                run, start, ok, frozen = True, k, 0, base
        else:
            ok = ok + 1 if ma.iloc[k] >= rec * frozen else 0
            if ok >= hold:
                end = k - hold + 1
                if end - start >= min_len:
                    out.append(dict(start=idx[start], end=idx[end], days=end - start, censored=False, base=frozen,
                                    pre=float(s.iloc[max(0, start - 14):start].mean()) / frozen))
                run = False
    if run and len(s) - start >= min_len:
        out.append(dict(start=idx[start], end=idx[-1], days=len(s) - start, censored=True, base=frozen,
                        pre=float(s.iloc[max(0, start - 14):start].mean()) / frozen))
    return out

def library(min_len=1, minbase=8.0):
    df = pd.read_csv(DATA, parse_dates=["date"]); rows = []
    for cp, g in df.groupby("portname"):
        s = g.set_index("date")["n_total"].asfreq("D").fillna(0.0)
        for e in episodes(s, minbase=minbase, min_len=min_len): rows.append(dict(chokepoint=cp, **e))
    return pd.DataFrame(rows)

def false_rate(min_len=1, minbase=8.0, reps=20, seed=0):
    """Episodes detected on pure Poisson noise with each chokepoint's median rate (no disruption): per chokepoint-year."""
    df = pd.read_csv(DATA, parse_dates=["date"]); rng = np.random.default_rng(seed); n = 0; yrs = 0
    for cp, g in df.groupby("portname"):
        lam = float(g.n_total.median())
        if lam < minbase: continue
        for r in range(reps):
            s = pd.Series(rng.poisson(lam, len(g)).astype(float), index=pd.date_range("2019-01-01", periods=len(g)))
            n += len(episodes(s, minbase=minbase, min_len=min_len)); yrs += len(g) / 365.25
    return n / yrs

if __name__ == "__main__":
    for ml, mb in ((1, 8.0), (3, 8.0), (3, 15.0), (7, 8.0)):
        L = library(ml, mb); fr = false_rate(ml, mb, reps=5)
        print(f"min_len={ml} minbase={mb}: {len(L)} episodes ({L.censored.sum()} censored) at {L.chokepoint.nunique()} chokepoints; "
              f"false episodes on Poisson noise: {fr:.3f} per chokepoint-year (x {L.chokepoint.nunique()} chokepoints x 7.9 y = {fr*L.chokepoint.nunique()*7.9:.1f})")
        L.to_csv(f"event_library_v2_len{ml}_base{int(mb)}.csv", index=False)
