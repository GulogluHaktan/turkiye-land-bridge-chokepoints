"""PPO, 5 seeds, 1.2M steps, checkpoint chosen on 50 VALIDATION scenarios (seeds 2000-2049; test seeds 1000-1299 never
used for selection). Variants: plain (wait/Cape/land bridge) and rule-guided (action 0 = follow the forecast +
rail-queue rule, actions 1-3 = wait/Cape/land bridge; the rule's suggestion is part of the observation)."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, time, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import gymnasium as gym
from gymnasium import spaces
OUT = ROOT + "/lb_v3/results_rl5"; os.makedirs(OUT, exist_ok=True)
STEPS = int(os.environ.get("RL_STEPS", 1200000)); EVAL_EVERY = 100000
RULE = "stopping + rail-queue aware (forecast)"

class Guided(gym.Wrapper):
    def __init__(self, env, rule):
        super().__init__(env); self.rule = rule
        n = env.observation_space.shape[0] + 3
        self.observation_space = spaces.Box(-1, 5, (n,), np.float32); self.action_space = spaces.Discrete(4)
    def _aug(self, o):
        a = self.rule(self.env, o) if self.env.t < self.env.T and self.env.waiting else 0
        oh = np.zeros(3, np.float32); oh[a] = 1; self._ra = a; return np.concatenate([o, oh])
    def reset(self, **kw):
        o, i = self.env.reset(**kw); return self._aug(o), i
    def step(self, a):
        a = self._ra if int(a) == 0 else int(a) - 1
        o, r, d, t, i = self.env.step(a); return self._aug(o), r, d, t, i

def make(fc, guided, seed, mode="synthetic"):
    from liner_env import LinerEnv, LIB
    from policies import make_rules
    e = LinerEnv(mode=mode, forecast=fc, rate_mult=6.0, seed=seed)
    return Guided(e, make_rules(LIB)[RULE]) if guided else e

def evaluate(m, fc, guided, seeds, replay=False):
    from liner_env import replay_states
    out = []; logs = []
    for sd in seeds:
        env = make(fc, guided, sd, "replay" if replay else "synthetic")
        if replay: st, _ = replay_states(); o, _ = env.reset(states=st)
        else: o, _ = env.reset(seed=sd)
        base = env.env if guided else env; done = base.t >= base.T
        while not done:
            o, _, done, _, _ = env.step(int(m.predict(o, deterministic=True)[0]))
        out.append(base.cost); logs.append(dict(base.log))
    return np.array(out), logs

def job(a):
    fc, guided, seed = a; name = f"PPO_{'guided' if guided else 'plain'}_{'fc' if fc else 'nofc'}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    env = make(fc, guided, 50000 + seed)
    m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=8192, batch_size=512, n_epochs=10, gamma=0.9999, ent_coef=0.01,
            policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    best, t0, hist = np.inf, time.time(), []
    for k in range(STEPS // EVAL_EVERY):
        m.learn(EVAL_EVERY, reset_num_timesteps=False)
        v = evaluate(m, fc, guided, range(2000, 2050))[0].mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/{name}_best")
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    syn, logs = evaluate(m, fc, guided, range(1000, 1300)); rep, rlog = evaluate(m, fc, guided, [0], replay=True)
    pickle.dump(dict(syn=syn, logs=logs, replay=float(rep[0]), replay_log=rlog[0], val_hist=hist, train_s=time.time() - t0), open(p, "wb"))
    print("done", name, round(float(syn.mean()), 3), round(float(rep[0]), 2), "val", [round(x, 2) for x in hist], flush=True)

if __name__ == "__main__":
    jobs = [(fc, g, s) for s in range(5) for g in (True, False) for fc in (True, False)]
    with Pool(int(os.environ.get("NPROC", 14))) as pool: pool.map(job, jobs)
    print("rl5 done", flush=True)
