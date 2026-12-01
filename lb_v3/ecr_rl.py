"""RL on the empty-container network. Residual architecture: each week the agent outputs multiplicative adjustments
(range x0.5..x1.5) of the tuned dual-index targets (sf, ss) per Asian port; action 0 means the tuned rule. PPO, 3 seeds,
training on synthetic 2-year scenarios (onsets and durations resampled from the event library), checkpoint on 20
validation calendars (shifted real calendars, seeds 5000-5019), test on 60 shifted real calendars (seeds 0-59)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
import gymnasium as gym
from gymnasium import spaces
from multiprocessing import Pool
OUT = ROOT + "/lb_v3/results_ecr_rl"; os.makedirs(OUT, exist_ok=True)
BEST = (3.5, 5.5, 0.1); STEPS, EV = int(os.environ.get("RL_STEPS", 1500000)), 100000

class ECREnv(gym.Env):
    def __init__(self, seed=0, cal=None, residual=True):
        super().__init__()
        from liner_env import Forecaster, LIB
        import pandas as pd
        self.F = Forecaster(pd.read_csv(ROOT + "/lb_v3/event_library_v3.csv"))
        self.rng = np.random.default_rng(seed); self.cal = cal; self.residual = residual
        self.action_space = spaces.Box(-1, 1, (4,), np.float32); self.observation_space = spaces.Box(-5, 5, (16,), np.float32)
    def _new_cal(self):
        from liner_env import synthetic_states, LIB
        from ecr import weekly
        st = synthetic_states(self.rng, 730, LIB, 1.5); return weekly(st)
    def reset(self, seed=None, options=None):
        from ecr import ECR
        if seed is not None: self.rng = np.random.default_rng(seed)
        rs, hz = self.cal if self.cal is not None else self._new_cal()
        self.env = ECR(rs, hz, int(self.rng.integers(1 << 30))); self.env.reset(); self.el = 0
        return self._obs(), {}
    def _obs(self):
        e = self.env; t = min(e.t, e.T - 1); o = []
        for k in ("SH", "SG"):
            pp = e.pipe[k][e.t:e.t + 9]
            o += [e.inv[k] / 200, pp[:3].sum() / 200, pp[3:6].sum() / 200, pp[6:9].sum() / 200]
        o += [e.inv["EU"] / 600, e.pipe["EU"][e.t:e.t + 8].sum() / 600, float(e.rs[t]), float(e.hz[t]), self.el / 50,
              self.F.mean_remaining(self.el * 7) / 350 if e.rs[t] else 0.0, self.F.p_end_tomorrow(self.el * 7) if e.rs[t] else 1.0, e.t / max(1, e.T)]
        return np.array(o, np.float32)
    def policy_from_action(self, a):
        from ecr_policies import dual_index
        sf, ss, fg = BEST; a = np.clip(np.asarray(a, float), -1, 1); m = 1 + 0.5 * a
        e = self.env; p = e.p; Ls = e.sea_lead(e.t); out = {}
        for j, k in enumerate(("SH", "SG")):
            lam = p["LAM"][k]; ipf = e.position(k, p["L_LB"] + 1); out[f"lb_{k}"] = max(0.0, sf * m[2 * j] * lam - ipf)
            ips = e.position(k, Ls + 1) + out[f"lb_{k}"]; out[f"sea_{k}"] = max(0.0, ss * m[2 * j + 1] * lam - ips)
        gap = {k: e.inv[k] - sf * p["LAM"][k] for k in ("SH", "SG")}
        if gap["SH"] > fg * p["LAM"]["SH"] and gap["SG"] < 0: out["feed_SH2SG"] = min(gap["SH"], -gap["SG"])
        if gap["SG"] > fg * p["LAM"]["SG"] and gap["SH"] < 0: out["feed_SG2SH"] = min(gap["SG"], -gap["SH"])
        return out
    def step(self, a):
        e = self.env; t = e.t; c = e.step(self.policy_from_action(a))
        self.el = self.el + 1 if e.rs[min(t, e.T - 1)] else 0
        return self._obs(), -c / 100.0, e.t >= e.T, False, {"cost": e.cost}

def evaluate(m, cals, seeds):
    out = []
    for (rs, hz), sd in zip(cals, seeds):
        env = ECREnv(cal=(rs, hz)); o, _ = env.reset(seed=sd)
        from ecr import ECR
        env.env = ECR(rs, hz, sd); env.env.reset(); env.el = 0; o = env._obs(); done = False
        while not done: o, _, done, _, _ = env.step(m.predict(o, deterministic=True)[0])
        out.append(env.env.cost)
    return np.array(out)

def job(seed):
    p = f"{OUT}/ppo_{seed}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    import liner_fix as LF
    from ecr import weekly
    val = [weekly(s) for s in LF.calendars(20, 5000)]; test = [weekly(s) for s in LF.calendars(60, 0)]
    m = PPO("MlpPolicy", ECREnv(seed=60000 + seed), learning_rate=1e-4, n_steps=4096, batch_size=256, n_epochs=10, gamma=0.99,
            ent_coef=0.0, policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.5), seed=seed, verbose=0, device="cpu")
    best = evaluate(m, val, range(100, 120)).mean(); m.save(f"{OUT}/ppo_{seed}_best"); hist = [best]; picked = 0
    for k in range(STEPS // EV):
        m.learn(EV, reset_num_timesteps=False); v = evaluate(m, val, range(100, 120)).mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/ppo_{seed}_best"); picked = (k + 1) * EV
    m = PPO.load(f"{OUT}/ppo_{seed}_best", device="cpu")
    pickle.dump(dict(test=evaluate(m, test, range(60)), hist=hist, picked=picked), open(p, "wb"))
    print("done", seed, "picked", picked, "val hist", [round(x, 1) for x in hist], flush=True)

if __name__ == "__main__":
    with Pool(3) as pool: pool.map(job, range(3))
    print("ecr rl done", flush=True)
