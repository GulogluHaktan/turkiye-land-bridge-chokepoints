"""Pre-registered sensitivity grid (fixed before running): rail capacity {0.25, 0.5, 1.0} ship-loads/week x empty-return
cost {0.04, 0.08, 0.16}. In each cell: the forecast + rail-queue rule and rule-guided PPO (no forecast input, 3 seeds,
1.2M steps, checkpoint on validation seeds 2000-2049); test on seeds 1000-1299 and on the real replay. Every cell is reported."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, time, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
import rl_train5 as R5
OUT = ROOT + "/lb_v3/results_grid"; os.makedirs(OUT, exist_ok=True)
CAPS = (0.25, 0.5, 1.0); EMPTY = (0.04, 0.08, 0.16)

def make(params, seed, mode="synthetic"):
    from liner_env import LinerEnv, LIB
    from policies import make_rules
    e = LinerEnv(mode=mode, forecast=False, rate_mult=6.0, seed=seed, params=params)
    return R5.Guided(e, make_rules(LIB, params)[R5.RULE])

def evaluate(m, params, seeds, replay=False):
    from liner_env import replay_states
    out = []
    for sd in seeds:
        env = make(params, sd, "replay" if replay else "synthetic")
        if replay: st, _ = replay_states(); o, _ = env.reset(states=st)
        else: o, _ = env.reset(seed=sd)
        done = env.env.t >= env.env.T
        while not done: o, _, done, _, _ = env.step(int(m.predict(o, deterministic=True)[0]))
        out.append(env.env.cost)
    return np.array(out)

def rule_eval(params):
    from liner_env import LinerEnv, LIB, replay_states
    from policies import make_rules
    f = make_rules(LIB, params)[R5.RULE]; syn = []
    for sd in range(1000, 1300):
        e = LinerEnv(mode="synthetic", rate_mult=6.0, seed=sd, params=params); e.reset(seed=sd); syn.append(e.run(f))
    st, _ = replay_states(); e = LinerEnv(mode="replay", params=params); e.reset(states=st)
    return np.array(syn), e.run(f)

def job(a):
    cap, emp, seed = a; params = dict(RAIL_CAP=cap, EMPTY_COST=emp); name = f"cap{cap}_emp{emp}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    env = make(params, 50000 + seed)
    m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=8192, batch_size=512, n_epochs=10, gamma=0.9999, ent_coef=0.01,
            policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    best = np.inf
    for k in range(R5.STEPS // R5.EVAL_EVERY):
        m.learn(R5.EVAL_EVERY, reset_num_timesteps=False)
        v = evaluate(m, params, range(2000, 2050)).mean()
        if v < best: best = v; m.save(f"{OUT}/{name}_best")
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    syn = evaluate(m, params, range(1000, 1300)); rep = evaluate(m, params, [0], replay=True)[0]
    rsyn, rrep = rule_eval(params)
    pickle.dump(dict(syn=syn, replay=float(rep), rule_syn=rsyn, rule_replay=float(rrep)), open(p, "wb"))
    print("done", name, round(float(syn.mean()), 3), "rule", round(float(rsyn.mean()), 3), "replay", round(float(rep), 1), "rule", round(float(rrep), 1), flush=True)

if __name__ == "__main__":
    jobs = [(c, e, s) for s in range(3) for c in CAPS for e in EMPTY]
    with Pool(int(os.environ.get("NPROC", 14))) as pool: pool.map(job, jobs)
    print("grid done", flush=True)
