"""Kaplan-Meier survival of chokepoint disruption episodes (right-censoring handled) and the restricted mean
remaining duration given the elapsed duration: E[min(T, H) - e | T > e], H = horizon cap."""
import numpy as np, pandas as pd


def km(d, c):
    t = np.sort(np.unique(d)); S = []; s = 1.0
    for u in t:
        n = (d >= u).sum(); ev = ((d == u) & ~c).sum()
        s *= 1 - ev / n if n else 1.0; S.append(s)
    return t, np.array(S)


def mrl(t, S, e, H):
    grid = np.arange(e, H + 1); Sg = np.array([S[t <= g][-1] if (t <= g).any() else 1.0 for g in grid])
    Se = Sg[0]
    return float(Sg[1:].sum() / Se) if Se > 0 else np.nan     # discrete restricted mean residual life


if __name__ == "__main__":
    L = pd.read_csv("event_library_drop70.csv")
    d = L.days.values.astype(float); c = L.censored.values.astype(bool)
    t, S = km(d, c)
    print(f"{len(d)} episodes, {c.sum()} censored; KM survival: " + ", ".join(f"S({x})={S[t <= x][-1]:.2f}" for x in (3, 7, 14, 30, 60, 120, 365)))
    H = 365
    print(f"Restricted mean remaining duration (cap {H} days) given elapsed days e:")
    for e in (0, 3, 7, 14, 30, 60, 120):
        n = (d > e).sum(); print(f"  e={e:3d}: {mrl(t, S, e, H):6.1f} days  (episodes still running: {n})")
