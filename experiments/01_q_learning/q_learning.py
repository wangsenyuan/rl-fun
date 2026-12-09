"""表格型 Q-learning,环境:Gymnasium CliffWalking-v1。

运行:
    python q_learning.py --epsilon 0.1 --gamma 0.99 --seeds 0 1 2
"""
import argparse
import os

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENV_ID = "CliffWalking-v1"


def train(seed, episodes=500, alpha=0.5, gamma=0.99, epsilon=0.1):
    env = gym.make(ENV_ID)
    rng = np.random.default_rng(seed)
    n_s, n_a = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_s, n_a))
    returns = []

    for ep in range(episodes):
        s, _ = env.reset(seed=int(seed * 100000 + ep))
        done, total = False, 0.0
        while not done:
            # ε-greedy 行为策略
            if rng.random() < epsilon:
                a = int(rng.integers(n_a))
            else:
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))  # 平局随机
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            # TD 目标:终止状态没有后续价值
            target = r + (0.0 if terminated else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])  # Q-learning 更新
            s, total = s2, total + r
        returns.append(total)
    return Q, np.array(returns)


def greedy_path(Q, max_steps=100):
    env = gym.make(ENV_ID)
    s, _ = env.reset(seed=0)
    path = [s]
    for _ in range(max_steps):
        s, _, terminated, truncated, _ = env.step(int(Q[s].argmax()))
        path.append(s)
        if terminated or truncated:
            break
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    all_returns = []
    for seed in args.seeds:
        Q, rets = train(seed, args.episodes, args.alpha, args.gamma, args.epsilon)
        all_returns.append(rets)
        print(f"seed={seed} 最后50回合平均回报={rets[-50:].mean():.1f} 贪心路径长度={len(greedy_path(Q)) - 1}")

    arr = np.stack(all_returns)
    mean, std = arr.mean(0), arr.std(0)
    plt.plot(mean, label=f"eps={args.epsilon}, gamma={args.gamma}")
    plt.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.2)
    plt.ylim(-200, 0)
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.legend()
    os.makedirs("results", exist_ok=True)
    out = f"results/q_eps{args.epsilon}_gamma{args.gamma}.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
