"""最小可运行的 Actor-Critic(单步 TD,逐步更新),环境:Gymnasium CartPole-v1。

对应第3课:Actor(策略网络)+ Critic(价值网络),用 TD 误差 delta 当作优势函数的估计。
支持 --no-baseline 对比:两种情况都用整回合回报 G_t(和 REINFORCE 对齐,保证"看向未来"
这部分不变),区别只在于是否减去 Critic 估计的基准 V(s):
    有 baseline:   delta_t = G_t - V(s_t)      (即优势函数的估计)
    无 baseline:   delta_t = G_t                (REINFORCE 本身的做法)
这样才能干净地只测"减去基准"这一件事对训练方差的影响,而不是同时改变了别的东西。

运行:
    python actor_critic_cartpole.py --episodes 500 --seeds 0 1 2
    python actor_critic_cartpole.py --episodes 500 --seeds 0 1 2 --no-baseline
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
    """共享底层特征,分两个头:策略头(actor)和价值头(critic)。"""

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


def discounted_returns(rewards, gamma):
    """从后往前算每一步的 G_t = r_t + gamma*r_{t+1} + gamma^2*r_{t+2} + ...(见第3课)。"""
    returns = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def train(episodes=500, gamma=0.99, lr=3e-3, seed=0, use_baseline=True, critic_loss_weight=0.5):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    net = ActorCritic(obs_dim, n_actions)
    optimizer = optim.Adam(net.parameters(), lr=lr)

    all_returns = []

    for ep in range(episodes):
        s, _ = env.reset(seed=seed * 100000 + ep)
        states, actions, log_probs, rewards, values = [], [], [], [], []
        done = False
        while not done:
            s_t = torch.tensor(s, dtype=torch.float32)
            probs, value = net(s_t)
            dist = Categorical(probs)
            a = dist.sample()
            log_probs.append(dist.log_prob(a))
            values.append(value)

            s, r, terminated, truncated, _ = env.step(int(a.item()))
            done = terminated or truncated
            rewards.append(r)

        # 跑完整个回合后,才像 REINFORCE 一样统一算 G_t 和更新——这样两种配置
        # "看向未来"的部分完全一致,只有是否减基准不同
        G = discounted_returns(rewards, gamma)
        G_t = torch.tensor(G, dtype=torch.float32)
        values_t = torch.stack(values)

        if use_baseline:
            # 优势函数估计:这次实际拿到的回报,比 Critic 预期的基准好多少
            delta = G_t - values_t.detach()
            # critic_loss 是平方误差,量级可能比 actor_loss 大得多(G_t 在 CartPole 里可到几百),
            # 而 Actor/Critic 共享底层特征层——不加权重会让 critic_loss 的梯度冲击共享层,
            # 连带把 Actor 依赖的特征表示冲坏。乘一个 < 1 的系数,降低它对共享层的影响。
            critic_loss = critic_loss_weight * nn.functional.mse_loss(values_t, G_t)
        else:
            # 练习2:不减基准,直接用 G_t 本身(= REINFORCE),没有 Critic 的梯度贡献
            delta = G_t
            critic_loss = torch.tensor(0.0)
        actor_loss = -(torch.stack(log_probs) * delta).sum()
        loss = actor_loss + critic_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total = sum(rewards)
        all_returns.append(total)
        if (ep + 1) % 20 == 0:
            print(f"episode {ep+1:4d}  return={total:5.0f}  last20_avg={np.mean(all_returns[-20:]):.1f}")

    return net, np.array(all_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--no-baseline", action="store_true", help="练习2:去掉 Critic baseline,看方差变化")
    p.add_argument("--critic-loss-weight", type=float, default=0.5, help="critic_loss 的权重,避免冲击共享层")
    args = p.parse_args()

    plt.figure(figsize=(7, 5))
    all_runs = []
    for seed in args.seeds:
        _, returns = train(
            episodes=args.episodes, seed=seed, use_baseline=not args.no_baseline,
            critic_loss_weight=args.critic_loss_weight,
        )
        all_runs.append(returns)
        window = 10
        smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(returns)), smooth, alpha=0.6, label=f"seed {seed}")

    plt.axhline(500, color="green", ls="--", lw=1, label="max return 500")
    plt.xlabel("episode")
    plt.ylabel("return (moving avg)")
    tag = "no-baseline" if args.no_baseline else "with-baseline"
    plt.title(f"Actor-Critic on CartPole ({tag}, {len(args.seeds)} seeds)")
    plt.legend(fontsize=8)
    os.makedirs("results", exist_ok=True)
    out = f"results/actor_critic_cartpole_{tag}.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
