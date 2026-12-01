"""Train DQN and PPO on synthetic scenarios (rate x6, 365 days), with and without the residual-duration forecast in
the state; evaluate on 300 synthetic test scenarios (seeds 1000-1299, never used in training) and on the real replay."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, time, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
OUT = ROOT + "/lb_v3/results_rl4"; os.makedirs(OUT, exist_ok=True)
STEPS = int(os.environ.get("RL_STEPS", 300000))

def job(a):
    algo, fc, seed = a; name = f"{algo}_{'fc' if fc else 'nofc'}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import DQN, PPO
    from liner_env import LinerEnv, replay_states
    env = LinerEnv(mode="synthetic", forecast=fc, rate_mult=6.0, seed=50000 + seed)
    if algo == "DQN":
        m = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100000, learning_starts=2000, batch_size=128, gamma=0.9999,
                train_freq=4, target_update_interval=1000, exploration_fraction=0.3, exploration_final_eps=0.02,
                policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    else:
        m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=8192, batch_size=512, n_epochs=10, gamma=0.9999, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    t0 = time.time(); m.learn(STEPS); m.save(f"{OUT}/{name}_model")
    pol = lambda e, o: int(m.predict(o, deterministic=True)[0])
    syn = []; logs = []
    for sd in range(1000, 1300):
        e = LinerEnv(mode="synthetic", forecast=fc, rate_mult=6.0, seed=sd); e.reset(seed=sd); syn.append(e.run(pol)); logs.append(dict(e.log))
    st, _ = replay_states(); e = LinerEnv(mode="replay", forecast=fc); e.reset(states=st); rep = e.run(pol)
    pickle.dump(dict(syn=syn, logs=logs, replay=rep, replay_log=dict(e.log), train_s=time.time() - t0), open(p, "wb"))
    print("done", name, round(float(np.mean(syn)), 3), round(rep, 2), round(time.time() - t0), flush=True)

if __name__ == "__main__":
    jobs = [(al, fc, s) for s in range(3) for al in ("PPO", "DQN") for fc in (True, False)]
    with Pool(int(os.environ.get("NPROC", 12))) as pool: pool.map(job, jobs)
    print("rl done", flush=True)
