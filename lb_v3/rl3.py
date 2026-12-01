"""Two-service model, PPO initialised by behaviour cloning of the tuned rule, then fine-tuned (lr 1e-4, entropy 0.001).
Variants: guided (target of cloning = action 0 'follow the rule') and plain (target = the rule's action). Validation
checkpoint selection includes the cloned policy before fine-tuning. 3 seeds, caps 0.25 and 0.5, 1.2M steps."""
import os as _os; ROOT = _os.environ.get("LB_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import os, sys, pickle, numpy as np
sys.path.insert(0, ROOT + "/lb_v3")
from multiprocessing import Pool
from rl2 import make, run, TUNED
OUT = ROOT + "/lb_v3/results_rl3bc"; os.makedirs(OUT, exist_ok=True)
STEPS, EV = 1200000, 100000

def demos(cap, guided, n_eps=200):
    from liner_env2 import service_params
    from rules2 import rule2
    rule = rule2(service_params(), *TUNED[cap]); X, Y = [], []
    for sd in range(70000, 70000 + n_eps):
        env = make(cap, guided, sd); o, _ = env.reset(seed=sd); base = env.env if guided else env; done = base.t >= base.T
        while not done:
            a = 0 if guided else rule(base, o)
            X.append(o); Y.append(a); o, _, done, _, _ = env.step(a)
    return np.array(X, np.float32), np.array(Y)

def bc(m, X, Y, epochs=30):
    import torch
    pol = m.policy; opt = torch.optim.Adam(pol.parameters(), lr=1e-3); Xt = torch.tensor(X); Yt = torch.tensor(Y)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]; dist = pol.get_distribution(Xt[idx]); loss = -dist.log_prob(Yt[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    acc = (pol.get_distribution(Xt).distribution.probs.argmax(1) == Yt).float().mean().item(); return acc

def job(a):
    cap, guided, seed = a; name = f"cap{cap}_{'guided' if guided else 'plain'}_{seed}"; p = f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    import torch; torch.set_num_threads(1); torch.manual_seed(seed)
    from stable_baselines3 import PPO
    from robust import shifted
    m = PPO("MlpPolicy", make(cap, guided, 50000 + seed), learning_rate=1e-4, n_steps=8192, batch_size=512, n_epochs=5,
            gamma=0.9999, ent_coef=0.001, policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    X, Y = demos(cap, guided); acc = bc(m, X, Y)
    best = run(m, cap, guided, seeds=range(2000, 2050)).mean(); m.save(f"{OUT}/{name}_best"); hist = [best]; picked = 0
    for k in range(STEPS // EV):
        m.learn(EV, reset_num_timesteps=False); v = run(m, cap, guided, seeds=range(2000, 2050)).mean(); hist.append(v)
        if v < best: best = v; m.save(f"{OUT}/{name}_best"); picked = (k + 1) * EV
    m = PPO.load(f"{OUT}/{name}_best", device="cpu")
    syn = run(m, cap, guided, seeds=range(1000, 1300)); cal = run(m, cap, guided, states=[shifted(s) for s in range(200)])
    pickle.dump(dict(syn=syn, cal=cal, bc_acc=acc, val_hist=hist, picked_step=picked), open(p, "wb"))
    print("done", name, "bc_acc", round(acc, 3), "picked", picked, round(float(syn.mean()), 3), round(float(cal.mean()), 2), flush=True)

if __name__ == "__main__":
    with Pool(12) as pool: pool.map(job, [(c, g, s) for s in range(3) for c in (0.25, 0.5) for g in (True, False)])
    print("rl3 done", flush=True)
