"""Robustness of the real-data result: 200 shifted real calendars. Each real disruption interval (RS: Suez/Bab el-Mandeb;
HZ: Hormuz) keeps its real duration, but its start day is moved to a random day in 2019-2026 (intervals of one
chokepoint may not overlap; censored intervals keep running to the end). Trained models are NOT retrained."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
from liner_env import LinerEnv, LIB, replay_states
from shipment_replay import disrupted_intervals
from policies import make_rules
import rl_grid
T = 2883

def shifted(seed):
    rng = np.random.default_rng(seed); out = {}
    for cp, names in (("RS", ("Suez Canal", "Bab el-Mandeb Strait")), ("HZ", ("Strait of Hormuz",))):
        x = np.zeros(T, bool)
        for s, e, c in disrupted_intervals(LIB, names):
            L = (e - s).days if not c else None
            for _ in range(1000):
                st = int(rng.integers(0, T))
                L2 = (T - st) if c else L
                if not x[st:st + L2].any(): x[st:st + L2] = True; break
        out[cp] = x
    return out

def job(a):
    cap, seed = a; params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); R = make_rules(LIB, params); res = {}
    st = shifted(seed)
    for nm in ("always Cape", "stopping + rail-queue aware (forecast)", "hindsight on RS duration (approx. bound)"):
        e = LinerEnv(mode="replay", params=params); e.reset(states=st); res[nm] = e.run(R[nm])
    from stable_baselines3 import PPO
    for s in range(3):
        m = PPO.load(f"{ROOT}/lb_v3/results_grid/cap{cap}_emp0.08_{s}_best", device="cpu")
        env = rl_grid.make(params, 0, "replay"); o, _ = env.reset(states=st); done = env.env.t >= env.env.T
        while not done: o, _, done, _, _ = env.step(int(m.predict(o, deterministic=True)[0]))
        res[f"guided PPO seed {s}"] = env.env.cost
    return cap, seed, res

if __name__ == "__main__":
    import torch; torch.set_num_threads(1)
    jobs = [(c, s) for c in (0.25, 0.5, 1.0) for s in range(200)]
    with Pool(14) as p: out = p.map(job, jobs)
    pickle.dump(out, open(ROOT + "/lb_v3/robust_shifted.pkl", "wb")); print("robust done", flush=True)
