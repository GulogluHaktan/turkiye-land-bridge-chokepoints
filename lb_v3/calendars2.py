"""Joint shifted calendars (review round 2, item 1): each Red Sea interval is shifted together with the Hormuz
intervals that overlap it in the real record (relative offsets kept), so the Red Sea-Hormuz overlap is preserved.
hz_set='documented': Hormuz closure of March 2026 only (documented; Srinivasan et al. 2026);
hz_set='v3': all Hormuz episodes of library v3. Real durations; censored intervals keep their full observed length."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import numpy as np, pandas as pd
T = 2883; D0 = pd.Timestamp("2019-01-01")
L3 = pd.read_csv(ROOT + "/lb_v3/event_library_v3.csv", parse_dates=["start", "end"])
def _iv(names, lib=L3):
    out = []
    for r in lib[lib.chokepoint.isin(names)].itertuples(): out.append(((r.start - D0).days, (r.end - D0).days if not r.censored else T, bool(r.censored)))
    out.sort(); merged = []
    for s, e, c in out:
        if merged and s <= merged[-1][1]: ps, pe, pc = merged[-1]; merged[-1] = (ps, max(pe, e), pc or c)
        else: merged.append((s, e, c))
    return merged
RS = _iv(("Suez Canal", "Bab el-Mandeb Strait"))
HZ_ALL = _iv(("Strait of Hormuz",))
HZ_DOC = [iv for iv in HZ_ALL if iv[0] >= (pd.Timestamp("2026-02-20") - D0).days]
def real_record(hz_set="documented"):
    rs = np.zeros(T, bool); hz = np.zeros(T, bool)
    for s, e, c in RS: rs[s:e] = True
    for s, e, c in (HZ_DOC if hz_set == "documented" else HZ_ALL): hz[s:e] = True
    return {"RS": rs, "HZ": hz}
def calendars(n, seed0=0, hz_set="documented"):
    HZ = HZ_DOC if hz_set == "documented" else HZ_ALL; out = []
    groups = []; used = set()
    for s, e, c in RS:
        members = [(hs - s, he - s) for k, (hs, he, hc) in enumerate(HZ) if hs < e and he > s]
        used |= {k for k, (hs, he, hc) in enumerate(HZ) if hs < e and he > s}
        groups.append((e - s, members))
    lone = [(he - hs) for k, (hs, he, hc) in enumerate(HZ) if k not in used]
    for sd in range(seed0, seed0 + n):
        rng = np.random.default_rng(sd); rs = np.zeros(T, bool); hz = np.zeros(T, bool)
        for L, members in groups:
            for _ in range(5000):
                a = int(rng.integers(0, max(1, T - L)))
                if not rs[a:a + L].any():
                    rs[a:a + L] = True
                    for ds, de in members: hz[max(0, a + ds):min(T, a + de)] = True
                    break
        for L in lone:
            for _ in range(5000):
                a = int(rng.integers(0, max(1, T - L)))
                if not hz[a:a + L].any(): hz[a:a + L] = True; break
        out.append({"RS": rs, "HZ": hz})
    return out
if __name__ == "__main__":
    rr = real_record(); C = calendars(200, 0)
    ov = lambda st: np.sum(st["RS"] & st["HZ"]) / st["RS"].sum()
    print(f"real record (documented Hormuz): RS {rr['RS'].sum()} d, HZ {rr['HZ'].sum()} d, overlap {100*ov(rr):.1f}% of RS days")
    print(f"joint shifted calendars: overlap mean {100*np.mean([ov(c) for c in C]):.1f}% of RS days; RS days mean {np.mean([c['RS'].sum() for c in C]):.0f}")
    rr3 = real_record('v3'); C3 = calendars(200, 0, 'v3')
    print(f"v3 Hormuz set: real overlap {100*ov(rr3):.1f}%, shifted overlap {100*np.mean([ov(c) for c in C3]):.1f}%")
