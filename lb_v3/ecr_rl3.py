"""RL round 3: empty-container network with REAL demand (PortWatch weekly container exports of Shanghai and Singapore).
Training: shifted real calendars (seeds 10000+) and demand traces resampled from 52-week blocks of the real series;
validation: calendars 5000-5019 with the real demand path; test: calendars 0-59 with the real 2019-2026 demand path.
Residual over MPC (best classical policy with real demand). PPO, 3 seeds, 900k steps."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import ecr_rl2 as R2
OUT = ROOT + "/lb_v3/results_ecr_rl3"; os.makedirs(OUT, exist_ok=True)

class RealDemandEnv(R2.RealCalEnv):
    def __init__(self, seed=0, cal=None, index=None):
        super().__init__(seed=seed, base="mpc", cal=cal); self.fixed_index = index
    def reset(self, seed=None, options=None):
        from ecr import ECR
        from ecr_demand import bootstrap
        if seed is not None: self.rng = np.random.default_rng(seed)
        rs, hz = self.cal if self.cal is not None else self._new_cal()
        idx = self.fixed_index if self.fixed_index is not None else bootstrap(self.rng)
        self.env = ECR(rs, hz, int(self.rng.integers(1 << 30)), index=idx); self.env.reset(); self.el = 0
        return self._obs(), {}

def evaluate(m, cals, seeds):
    from ecr import ECR
    from ecr_demand import IDX
    out = []
    for (rs, hz), sd in zip(cals, seeds):
        env = RealDemandEnv(cal=(rs, hz), index=IDX); env.reset(seed=sd); env.env = ECR(rs, hz, sd, index=IDX); env.env.reset(); env.el = 0
        o = env._obs(); done = False
        while not done: o, _, done, _, _ = env.step(m.predict(o, deterministic=True)[0])
        out.append(env.env.cost)
    return np.array(out)

def job(seed):
    p = f"{OUT}/mpc_{seed}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import liner_fix as LF
    from ecr import weekly
    val = [weekly(s) for s in LF.calendars(20, 5000)]; test = [weekly(s) for s in LF.calendars(60, 0)]
    venv = VecNormalize(DummyVecEnv([lambda: RealDemandEnv(seed=80000 + seed)]), norm_obs=False, norm_reward=True, gamma=0.99)
    m = PPO("MlpPolicy", venv, learning_rate=5e-5, n_steps=4096, batch_size=512, n_epochs=10, gamma=0.99, ent_coef=0.0,
            policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.5), seed=seed, verbose=0, device="cpu")
    best = evaluate(m, val, range(100, 120)).mean(); m.save(f"{OUT}/mpc_{seed}_best"); hist = [best]; picked = 0
    for k in range(9):
        m.learn(100000, reset_num_timesteps=False); v = evaluate(m, val, range(100, 120)).mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/mpc_{seed}_best"); picked = (k + 1) * 100000
    m = PPO.load(f"{OUT}/mpc_{seed}_best", device="cpu")
    pickle.dump(dict(test=evaluate(m, test, range(60)), hist=hist, picked=picked), open(p, "wb"))
    print("done", seed, "picked", picked, "val", [round(float(x), 1) for x in hist], flush=True)

if __name__ == "__main__":
    with Pool(3) as pool: pool.map(job, range(3), chunksize=1)
    print("ecr rl3 done", flush=True)
