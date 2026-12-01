"""Rule-guided PPO where the guide is the TUNED rule (queue threshold q* = 0.25, chosen on validation seeds); rail
capacity 0.25 and 0.5, empty cost 0.08, 3 seeds, 1.2M steps, validation checkpoint; test seeds and 200 shifted calendars."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import rl_train5 as R5
from tuned_rule import rule_q
from robust import shifted
OUT = ROOT + "/lb_v3/results_tuned"; os.makedirs(OUT, exist_ok=True)

def make(params, seed, mode="synthetic"):
    from liner_env import LinerEnv
    return R5.Guided(LinerEnv(mode=mode, forecast=False, rate_mult=6.0, seed=seed, params=params), rule_q(params, 0.25))

def run(m, params, seeds=None, states=None):
    out = []
    for x in (seeds if seeds is not None else states):
        env = make(params, x if seeds is not None else 0, "synthetic" if seeds is not None else "replay")
        o, _ = env.reset(seed=x) if seeds is not None else env.reset(states=x)
        done = env.env.t >= env.env.T
        while not done: o, _, done, _, _ = env.step(int(m.predict(o, deterministic=True)[0]))
        out.append(env.env.cost)
    return np.array(out)

def job(a):
    cap, seed = a; params = dict(RAIL_CAP=cap, EMPTY_COST=0.08); name = f"cap{cap}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    m = PPO("MlpPolicy", make(params, 50000 + seed), learning_rate=3e-4, n_steps=8192, batch_size=512, n_epochs=10, gamma=0.9999,
            ent_coef=0.01, policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    best = np.inf
    for k in range(R5.STEPS // R5.EVAL_EVERY):
        m.learn(R5.EVAL_EVERY, reset_num_timesteps=False)
        v = run(m, params, seeds=range(2000, 2050)).mean()
        if v < best: best = v; m.save(f"{OUT}/{name}_best")
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    syn = run(m, params, seeds=range(1000, 1300)); cal = run(m, params, states=[shifted(s) for s in range(200)])
    pickle.dump(dict(syn=syn, cal=cal), open(p, "wb")); print("done", name, round(float(syn.mean()), 3), round(float(cal.mean()), 2), flush=True)

if __name__ == "__main__":
    with Pool(6) as pool: pool.map(job, [(c, s) for c in (0.25, 0.5) for s in range(3)])
    print("tuned done", flush=True)
