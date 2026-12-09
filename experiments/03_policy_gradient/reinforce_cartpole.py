"""最朴素的 REINFORCE,环境:Gymnasium CartPole-v1。

对应第3课:直接学策略 π(a|s;θ),用整回合回报 G_t 做梯度估计,没有 baseline。
刻意写得简单直观,方便对照课程逐行读;不是性能最优实现。

运行:
    python reinforce_cartpole.py --episodes 500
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


class PolicyNet(nn.Module):
    """输入状态,输出每个动作的概率(经过 softmax)。"""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)


def discounted_returns(rewards, gamma):
    """从后往前算每一步的 G_t = r_t + gamma*r_{t+1} + gamma^2*r_{t+2} + ...

    从后往前算是因为 G_t = r_t + gamma * G_{t+1},可以递推,不用每步都重新累加整段。
    """
    returns = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def train(episodes=500, gamma=0.99, lr=3e-3, seed=0, normalize_returns=True):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    policy = PolicyNet(obs_dim, n_actions)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    all_returns = []

    for ep in range(episodes):
        s, _ = env.reset(seed=seed * 100000 + ep)
        log_probs, rewards = [], []
        done = False
        while not done:
            probs = policy(torch.tensor(s, dtype=torch.float32))
            dist = Categorical(probs)
            a = dist.sample()
            log_probs.append(dist.log_prob(a))

            s, r, terminated, truncated, _ = env.step(int(a.item()))
            done = terminated or truncated
            rewards.append(r)

        G = discounted_returns(rewards, gamma)
        if normalize_returns:
            # 把 G 标准化(减均值除标准差),是一种简单的方差缩减手段,
            # 不等于真正的 baseline(state-dependent),但能让不同回合的数值尺度一致,训练更稳。
            G = (G - G.mean()) / (G.std() + 1e-8)
        G = torch.tensor(G, dtype=torch.float32)

        # loss = -log pi(a|s) * G,对每一步求和;加负号是因为优化器做的是"下降",
        # 而我们想要"上升"(让好动作的概率变大)
        loss = -(torch.stack(log_probs) * G).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total = sum(rewards)
        all_returns.append(total)
        if (ep + 1) % 20 == 0:
            print(f"episode {ep+1:4d}  return={total:5.0f}  last20_avg={np.mean(all_returns[-20:]):.1f}")

    return policy, np.array(all_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    _, returns = train(episodes=args.episodes, seed=args.seed)

    window = 10
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    plt.plot(returns, alpha=0.3, label="raw")
    plt.plot(range(window - 1, len(returns)), smooth, label=f"moving avg ({window})")
    plt.axhline(500, color="green", ls="--", lw=1, label="max return 500")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.title("REINFORCE on CartPole")
    plt.legend()
    os.makedirs("results", exist_ok=True)
    out = "results/reinforce_cartpole.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
