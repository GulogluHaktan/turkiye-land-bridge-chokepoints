"""RL round 2 on the empty-container network: training on shifted REAL calendars (seeds 10000+, different timings from
the validation 5000-5019 and test 0-59 calendars; same real durations), full 411-week episodes, reward normalisation.
Variants: residual over the tuned dual-index rule ('di'), residual over MPC ('mpc': multiplicative adjustments of the
MPC's first-week flows per port and mode). 3M steps (di) / 1M steps (mpc, slower), checkpoint on validation calendars."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import ecr_rl as R1
OUT = ROOT + "/lb_v3/results_ecr_rl2"; os.makedirs(OUT, exist_ok=True)

class RealCalEnv(R1.ECREnv):
    def __init__(self, seed=0, base="di", cal=None):
        super().__init__(seed=seed, cal=cal); self.base = base; self.k = 0
        if base == "mpc":
            from ecr_policies import mpc
            self.mpc = mpc(12)
    def _new_cal(self):
        import liner_fix as LF
        from ecr import weekly
        self.k += 1; return weekly(LF.calendars(1, 10000 + int(self.rng.integers(0, 100000)))[0])
    def policy_from_action(self, a):
        if self.base == "di": return super().policy_from_action(a)
        a = np.clip(np.asarray(a, float), -1, 1); m = 1 + 0.5 * a; plan = self.mpc(self.env) or {}
        out = dict(plan)
        for j, k in enumerate(("SH", "SG")):
            out[f"lb_{k}"] = plan.get(f"lb_{k}", 0.0) * m[2 * j]; out[f"sea_{k}"] = plan.get(f"sea_{k}", 0.0) * m[2 * j + 1]
        return out

def evaluate(m, cals, seeds, base, norm=None):
    from ecr import ECR
    out = []
    for (rs, hz), sd in zip(cals, seeds):
        env = RealCalEnv(cal=(rs, hz), base=base); env.reset(seed=sd); env.env = ECR(rs, hz, sd); env.env.reset(); env.el = 0
        o = env._obs(); done = False
        while not done:
            oo = norm.normalize_obs(o) if norm is not None else o
            o, _, done, _, _ = env.step(m.predict(oo, deterministic=True)[0])
        out.append(env.env.cost)
    return np.array(out)

def job(a):
    base, seed = a; name = f"{base}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import liner_fix as LF
    from ecr import weekly
    val = [weekly(s) for s in LF.calendars(20, 5000)]; test = [weekly(s) for s in LF.calendars(60, 0)]
    venv = VecNormalize(DummyVecEnv([lambda: RealCalEnv(seed=70000 + seed, base=base)]), norm_obs=False, norm_reward=True, gamma=0.99)
    m = PPO("MlpPolicy", venv, learning_rate=5e-5, n_steps=4096, batch_size=512, n_epochs=10, gamma=0.99, ent_coef=0.0,
            policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.5), seed=seed, verbose=0, device="cpu")
    steps, ev = (3000000, 150000) if base == "di" else (900000, 100000)
    best = evaluate(m, val, range(100, 120), base).mean(); m.save(f"{OUT}/{name}_best"); hist = [best]; picked = 0
    for k in range(steps // ev):
        m.learn(ev, reset_num_timesteps=False); v = evaluate(m, val, range(100, 120), base).mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/{name}_best"); picked = (k + 1) * ev
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    pickle.dump(dict(test=evaluate(m, test, range(60), base), hist=hist, picked=picked), open(p, "wb"))
    print("done", name, "picked", picked, "val", [round(float(x), 1) for x in hist], flush=True)

if __name__ == "__main__":
    with Pool(10) as pool: pool.map(job, [(b, s) for s in range(5) for b in ("di", "mpc")], chunksize=1)
    print("ecr rl2 done", flush=True)
