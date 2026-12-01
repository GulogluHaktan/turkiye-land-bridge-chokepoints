"""Real demand traces for the empty-container network (IMF PortWatch weekly container exports of Shanghai and Singapore,
2019-2026). index_k[t] = weekly export / mean. Seasonal profile per ISO week estimated leave-one-year-out (no leakage of
the evaluated year). AR(1) coefficient of the deseasonalised index estimated on the same data."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import numpy as np, pandas as pd
df = pd.read_csv(ROOT + "/realdata/ports_daily.csv", parse_dates=["date"])
IDX, YEAR, WEEK = {}, None, None
for code, name in (("SH", "Shanghai"), ("SG", "Singapore")):
    w = df[df.portname == name].set_index("date").export_container.resample("W").sum()
    w = w[(w.index >= "2019-01-06")].iloc[:411]; IDX[code] = (w / w.mean()).values
    YEAR = w.index.year.values; WEEK = np.minimum(w.index.isocalendar().week.values.astype(int), 52)
def profile_loyo(code):
    """seasonal index for week t computed without the year of week t"""
    x = IDX[code]; out = np.zeros(len(x))
    for t in range(len(x)):
        m = (WEEK == WEEK[t]) & (YEAR != YEAR[t]); out[t] = x[m].mean() if m.any() else 1.0
    return out
PROF = {k: profile_loyo(k) for k in IDX}
RHO = {k: float(pd.Series(IDX[k] / PROF[k]).autocorr(1)) for k in IDX}
def bootstrap(rng):
    """training trace: 52-week blocks of the real index taken from random years (and random port swap)"""
    out = {}
    for k in IDX:
        x = IDX[k]; blocks = [x[s:s + 52] for s in range(0, len(x) - 52, 52)]
        seq = np.concatenate([blocks[int(rng.integers(len(blocks)))] for _ in range(9)])[:411]; out[k] = seq
    return out
