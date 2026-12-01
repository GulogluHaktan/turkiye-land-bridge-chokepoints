"""Two-service model: rule-guided PPO (guide = tuned rule; action 0 = follow it) and plain PPO; 3 seeds; 1.2M steps;
checkpoint on validation seeds 2000-2049; test on seeds 1000-1299 and 200 shifted real calendars. Pre-registered cells:
rail capacity 0.25 and 0.5."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import gymnasium as gym
from gymnasium import spaces
OUT = ROOT + "/lb_v3/results_rl2svc"; os.makedirs(OUT, exist_ok=True)
STEPS, EV = int(os.environ.get("RL_STEPS", 1200000)), 100000
TUNED = {0.25: (0.0, 0.25, 0.0), 0.5: (0.0, 0.5, 0.0)}

class Guided(gym.Wrapper):
    def __init__(self, env, rule):
        super().__init__(env); self.rule = rule
        self.observation_space = spaces.Box(-1, 5, (env.observation_space.shape[0] + 5,), np.float32); self.action_space = spaces.Discrete(6)
    def _aug(self, o):
        a = self.rule(self.env, o) if self.env.t < self.env.T and self.env.waiting else 0
        oh = np.zeros(5, np.float32); oh[a] = 1; self._ra = a; return np.concatenate([o, oh])
    def reset(self, **kw): o, i = self.env.reset(**kw); return self._aug(o), i
    def step(self, a):
        a = self._ra if int(a) == 0 else int(a) - 1
        o, r, d, t, i = self.env.step(a); return self._aug(o), r, d, t, i

def make(cap, guided, seed, mode="synthetic"):
    from liner_env2 import LinerEnv2, service_params
    from rules2 import rule2
    e = LinerEnv2(mode=mode, rate_mult=6.0, seed=seed, params=dict(RAIL_CAP=cap))
    return Guided(e, rule2(service_params(), *TUNED[cap])) if guided else e

def run(m, cap, guided, seeds=None, states=None):
    out = []
    for x in (seeds if seeds is not None else states):
        env = make(cap, guided, x if seeds is not None else 0, "synthetic" if seeds is not None else "replay")
        o, _ = env.reset(seed=x) if seeds is not None else env.reset(states=x)
        base = env.env if guided else env; done = base.t >= base.T
        while not done: o, _, done, _, _ = env.step(int(m.predict(o, deterministic=True)[0]))
        out.append(base.cost)
    return np.array(out)

def job(a):
    cap, guided, seed = a; name = f"cap{cap}_{'guided' if guided else 'plain'}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from robust import shifted
    m = PPO("MlpPolicy", make(cap, guided, 50000 + seed), learning_rate=3e-4, n_steps=8192, batch_size=512, n_epochs=10,
            gamma=0.9999, ent_coef=0.01, policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    best = np.inf
    for k in range(STEPS // EV):
        m.learn(EV, reset_num_timesteps=False); v = run(m, cap, guided, seeds=range(2000, 2050)).mean()
        if v < best: best = v; m.save(f"{OUT}/{name}_best")
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    syn = run(m, cap, guided, seeds=range(1000, 1300)); cal = run(m, cap, guided, states=[shifted(s) for s in range(200)])
    pickle.dump(dict(syn=syn, cal=cal, val_best=best), open(p, "wb")); print("done", name, round(float(syn.mean()), 3), round(float(cal.mean()), 2), flush=True)

if __name__ == "__main__":
    with Pool(12) as pool: pool.map(job, [(c, g, s) for s in range(3) for c in (0.25, 0.5) for g in (True, False)])
    print("rl2 done", flush=True)
