"""最小可运行的 DQN,环境:Gymnasium CartPole-v1。

包含:经验回放缓冲区、目标网络、ε 随训练线性衰减。
刻意写得简单直观,方便对照第 2 课的讲解逐行读;不是性能最优实现。

运行:
    python dqn_cartpole.py --episodes 300
    # 对比实验:
    python dqn_cartpole.py --episodes 300 --no-target-network   # 去掉目标网络
    python dqn_cartpole.py --episodes 300 --no-replay           # 去掉经验回放
"""
import argparse
import collections
import os
import random

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNet(nn.Module):
    """输入状态,输出每个动作的 Q 值。"""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """存经验,随机抽样打破样本相关性。"""

    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = zip(*batch)
        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.int64),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(np.array(s2), dtype=torch.float32),
            torch.tensor(done, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buf)


def train(
    episodes=300,
    gamma=0.99,
    lr=1e-3,
    batch_size=64,
    buffer_capacity=10000,
    target_update_every=200,  # 每多少次梯度更新,把 θ 复制给 θ⁻
    eps_start=1.0,
    eps_end=0.02,
    eps_decay_episodes=150,
    use_target_network=True,
    use_replay=True,
    seed=0,
):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    q_net = QNet(obs_dim, n_actions)
    target_net = QNet(obs_dim, n_actions)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = optim.Adam(q_net.parameters(), lr=lr)

    buffer = ReplayBuffer(buffer_capacity if use_replay else batch_size)
    returns = []
    grad_steps = 0

    for ep in range(episodes):
        s, _ = env.reset(seed=seed * 100000 + ep)
        done, total = False, 0.0
        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * ep / eps_decay_episodes)

        while not done:
            if rng.random() < epsilon:
                a = int(rng.integers(n_actions))
            else:
                with torch.no_grad():
                    a = int(q_net(torch.tensor(s, dtype=torch.float32)).argmax())

            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            buffer.push(s, a, r, s2, float(terminated))  # truncated 不算"真正结束"
            s, total = s2, total + r

            if not use_replay:
                # 练习3:不用回放,只用刚发生的这一条经验更新(batch_size=1,不打乱时间顺序)
                last_s, last_a, last_r, last_s2, last_done = buffer.buf[-1]
                bs = torch.tensor(np.array([last_s]), dtype=torch.float32)
                ba = torch.tensor([last_a], dtype=torch.int64)
                br = torch.tensor([last_r], dtype=torch.float32)
                bs2 = torch.tensor(np.array([last_s2]), dtype=torch.float32)
                bdone = torch.tensor([last_done], dtype=torch.float32)
            elif len(buffer) >= batch_size:
                bs, ba, br, bs2, bdone = buffer.sample(batch_size)
            else:
                continue

            q_sa = q_net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                net_for_target = target_net if use_target_network else q_net
                max_q_next = net_for_target(bs2).max(dim=1).values
                target = br + gamma * (1 - bdone) * max_q_next
            loss = nn.functional.mse_loss(q_sa, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            grad_steps += 1

            if use_target_network and grad_steps % target_update_every == 0:
                target_net.load_state_dict(q_net.state_dict())

        returns.append(total)
        if (ep + 1) % 20 == 0:
            print(f"episode {ep+1:4d}  return={total:5.0f}  eps={epsilon:.2f}  last20_avg={np.mean(returns[-20:]):.1f}")

    return q_net, np.array(returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--buffer-capacity", type=int, default=10000, help="练习4:回放缓冲区大小")
    p.add_argument("--no-target-network", action="store_true", help="练习2:去掉目标网络")
    p.add_argument("--no-replay", action="store_true", help="练习3:去掉经验回放")
    args = p.parse_args()

    _, returns = train(
        episodes=args.episodes,
        seed=args.seed,
        buffer_capacity=args.buffer_capacity,
        use_target_network=not args.no_target_network,
        use_replay=not args.no_replay,
    )

    window = 10
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    plt.plot(returns, alpha=0.3, label="raw")
    plt.plot(range(window - 1, len(returns)), smooth, label=f"moving avg ({window})")
    plt.axhline(500, color="green", ls="--", lw=1, label="max return 500")
    plt.xlabel("episode")
    plt.ylabel("return")
    tag = []
    if args.no_target_network:
        tag.append("no-target-net")
    if args.buffer_capacity != 10000:
        tag.append(f"buf{args.buffer_capacity}")
    if args.no_replay:
        tag.append("no-replay")
    title = "DQN on CartPole" + (f" ({', '.join(tag)})" if tag else "")
    plt.title(title)
    plt.legend()
    os.makedirs("results", exist_ok=True)
    suffix = "_" + "_".join(tag) if tag else ""
    out = f"results/dqn_cartpole{suffix}.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
