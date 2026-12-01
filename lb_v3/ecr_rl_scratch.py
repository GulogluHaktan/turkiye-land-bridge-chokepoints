"""RL from scratch on the empty-container network (review round 2, item 4): PPO outputs the six weekly flows directly
(sea and land bridge per Asian port, feeder both ways), scaled to [0, 2 x weekly demand] (land bridge [0, LB_CAP]).
Same training (shifted real calendars, other seeds), validation and test calendars as the residual variants."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
from gymnasium import spaces
import ecr_rl2 as R2
OUT = ROOT + "/lb_v3/results_ecr_scratch"; os.makedirs(OUT, exist_ok=True)
class ScratchEnv(R2.RealCalEnv):
    def __init__(self, seed=0, cal=None):
        super().__init__(seed=seed, base="di", cal=cal); self.action_space = spaces.Box(-1, 1, (6,), np.float32)
    def policy_from_action(self, a):
        p = self.env.p; a = (np.clip(np.asarray(a, float), -1, 1) + 1) / 2
        return {"sea_SH": a[0] * 2 * p["LAM"]["SH"], "sea_SG": a[1] * 2 * p["LAM"]["SG"], "lb_SH": a[2] * p["LB_CAP"], "lb_SG": a[3] * p["LB_CAP"],
                "feed_SH2SG": a[4] * p["LAM"]["SG"], "feed_SG2SH": a[5] * p["LAM"]["SH"]}
def evaluate(m, cals, seeds):
    from ecr import ECR
    out = []
    for (rs, hz), sd in zip(cals, seeds):
        env = ScratchEnv(cal=(rs, hz)); env.reset(seed=sd); env.env = ECR(rs, hz, sd); env.env.reset(); env.el = 0
        o = env._obs(); done = False
        while not done: o, _, done, _, _ = env.step(m.predict(o, deterministic=True)[0])
        out.append(env.env.cost)
    return np.array(out)
def job(seed):
    p = f"{OUT}/scratch_{seed}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import liner_fix as LF
    from ecr import weekly
    val = [weekly(s) for s in LF.calendars(20, 5000)]; test = [weekly(s) for s in LF.calendars(60, 0)]
    venv = VecNormalize(DummyVecEnv([lambda: ScratchEnv(seed=90000 + seed)]), norm_obs=False, norm_reward=True, gamma=0.99)
    m = PPO("MlpPolicy", venv, learning_rate=1e-4, n_steps=4096, batch_size=512, n_epochs=10, gamma=0.99, ent_coef=0.0,
            policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.5), seed=seed, verbose=0, device="cpu")
    best = np.inf; hist = []
    for k in range(20):
        m.learn(150000, reset_num_timesteps=False); v = evaluate(m, val, range(100, 120)).mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/scratch_{seed}_best")
    m = PPO.load(f"{OUT}/scratch_{seed}_best", device="cpu")
    pickle.dump(dict(test=evaluate(m, test, range(60)), hist=hist), open(p, "wb")); print("done", seed, [round(float(x), 0) for x in hist], flush=True)
if __name__ == "__main__":
    with Pool(3) as pool: pool.map(job, range(3), chunksize=1)
    print("scratch done", flush=True)
