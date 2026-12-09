"""最小可运行的 PPO(离散动作版),环境:Gymnasium CartPole-v1。

对应第4课:GAE 优势估计 + clipped surrogate objective + 多epoch复用同一批数据。
刻意写得简单直观,方便对照课程逐行读;不是性能最优实现(没有向量化多环境并行采样)。

运行:
    python ppo_cartpole.py --iterations 50 --seeds 0 1 2
    # 对比实验:
    python ppo_cartpole.py --iterations 50 --no-clip        # 练习4:去掉clip
    python ppo_cartpole.py --iterations 50 --clip-eps 0.05   # 练习2:改ε
    python ppo_cartpole.py --iterations 50 --epochs 30       # 练习3:改K
"""
import argparse
import os

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """和第3课一样:共享底层特征,分策略头(actor)和价值头(critic)。"""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.actor_head = nn.Linear(hidden, n_actions)
        self.critic_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        probs = torch.softmax(self.actor_head(h), dim=-1)
        value = self.critic_head(h).squeeze(-1)
        return probs, value


def collect_rollout(env, net, steps_per_iter, seed_offset):
    """采集一批数据,直到攒够 steps_per_iter 步(可能跨多个回合)。"""
    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
    s, _ = env.reset(seed=seed_offset)
    ep_returns = []
    ep_total = 0.0

    for _ in range(steps_per_iter):
        s_t = torch.tensor(s, dtype=torch.float32)
        with torch.no_grad():
            probs, value = net(s_t)
        dist = Categorical(probs)
        a = dist.sample()

        obs_buf.append(s)
        act_buf.append(a.item())
        logp_buf.append(dist.log_prob(a).item())
        val_buf.append(value.item())

        s, r, terminated, truncated, _ = env.step(int(a.item()))
        done = terminated or truncated
        rew_buf.append(r)
        done_buf.append(float(terminated))  # truncated 不算"真正结束",后面算优势时要用到
        ep_total += r

        if done:
            ep_returns.append(ep_total)
            ep_total = 0.0
            s, _ = env.reset()

    with torch.no_grad():
        _, last_value = net(torch.tensor(s, dtype=torch.float32))

    return (
        np.array(obs_buf, dtype=np.float32),
        np.array(act_buf),
        np.array(logp_buf, dtype=np.float32),
        np.array(rew_buf, dtype=np.float32),
        np.array(val_buf, dtype=np.float32),
        np.array(done_buf, dtype=np.float32),
        last_value.item(),
        ep_returns,
    )


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """GAE:从后往前递推 A_t = delta_t + gamma*lam*A_{t+1}(见第4课第3节)。"""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    next_value = last_value
    next_adv = 0.0
    for t in reversed(range(n)):
        next_value_t = 0.0 if dones[t] else next_value
        delta = rewards[t] + gamma * next_value_t - values[t]
        next_adv = delta + gamma * lam * (0.0 if dones[t] else next_adv)
        advantages[t] = next_adv
        next_value = values[t]
    returns = advantages + values  # V_target = A_t + V(s_t)
    return advantages, returns


def train(
    iterations=50,
    steps_per_iter=1024,
    gamma=0.99,
    lam=0.95,
    clip_eps=0.2,
    epochs=10,
    minibatch_size=64,
    lr=3e-4,
    entropy_coef=0.01,
    value_coef=0.5,
    use_clip=True,
    seed=0,
):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    net = ActorCritic(obs_dim, n_actions)
    optimizer = optim.Adam(net.parameters(), lr=lr)

    all_ep_returns = []

    for it in range(iterations):
        obs, acts, old_logp, rews, vals, dones, last_value, ep_returns = collect_rollout(
            env, net, steps_per_iter, seed_offset=seed * 100000 + it
        )
        advantages, returns = compute_gae(rews, vals, dones, last_value, gamma, lam)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # 归一化,降低尺度敏感性

        obs_t = torch.tensor(obs)
        acts_t = torch.tensor(acts, dtype=torch.int64)
        old_logp_t = torch.tensor(old_logp)
        adv_t = torch.tensor(advantages)
        ret_t = torch.tensor(returns)

        n = len(obs)
        for _epoch in range(epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, minibatch_size):
                mb = idx[start : start + minibatch_size]
                probs, values = net(obs_t[mb])
                dist = Categorical(probs)
                new_logp = dist.log_prob(acts_t[mb])

                ratio = torch.exp(new_logp - old_logp_t[mb])  # r(theta) = pi_new/pi_old,用log做差再exp更数值稳定
                surr1 = ratio * adv_t[mb]
                if use_clip:
                    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t[mb]
                    actor_loss = -torch.min(surr1, surr2).mean()
                else:
                    # 练习4:去掉clip,直接用未裁剪的目标(预期会更不稳定)
                    actor_loss = -surr1.mean()

                critic_loss = nn.functional.mse_loss(values, ret_t[mb])
                entropy = dist.entropy().mean()

                loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        all_ep_returns.extend(ep_returns)
        if ep_returns and (it + 1) % 5 == 0:
            print(
                f"iter {it+1:3d}  episodes_this_iter={len(ep_returns):2d}  "
                f"avg_return={np.mean(ep_returns):6.1f}  last20_avg={np.mean(all_ep_returns[-20:]):.1f}"
            )

    return net, np.array(all_ep_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--steps-per-iter", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10, help="练习3:K,同一批数据重复用几次")
    p.add_argument("--clip-eps", type=float, default=0.2, help="练习2:clip 范围 epsilon")
    p.add_argument("--no-clip", action="store_true", help="练习4:去掉clip")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    plt.figure(figsize=(7, 5))
    for seed in args.seeds:
        _, returns = train(
            iterations=args.iterations,
            steps_per_iter=args.steps_per_iter,
            epochs=args.epochs,
            clip_eps=args.clip_eps,
            use_clip=not args.no_clip,
            seed=seed,
        )
        window = 10
        if len(returns) >= window:
            smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
            plt.plot(range(window - 1, len(returns)), smooth, alpha=0.7, label=f"seed {seed}")
        else:
            plt.plot(returns, alpha=0.7, label=f"seed {seed}")

    plt.axhline(500, color="green", ls="--", lw=1, label="max return 500")
    plt.xlabel("episode (across training)")
    plt.ylabel("return (moving avg)")
    tag = []
    if args.no_clip:
        tag.append("no-clip")
    if args.clip_eps != 0.2:
        tag.append(f"eps{args.clip_eps}")
    if args.epochs != 10:
        tag.append(f"K{args.epochs}")
    title = "PPO on CartPole" + (f" ({', '.join(tag)})" if tag else "")
    plt.title(title)
    plt.legend(fontsize=8)
    os.makedirs("results", exist_ok=True)
    suffix = "_" + "_".join(tag) if tag else ""
    out = f"results/ppo_cartpole{suffix}.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
