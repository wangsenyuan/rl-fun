"""对比 Q-learning(off-policy)和 SARSA(on-policy)在 CliffWalking 上的差异。

核心区别只有一行:
    Q-learning: target = r + gamma * max_a' Q(s', a')      # 假设下一步会走最优动作
    SARSA:      target = r + gamma * Q(s', a'_actual)       # 用实际选出的下一个动作(也可能是探索)

运行:
    python sarsa_vs_qlearning.py --epsilon 0.1 --seeds 0 1 2
"""
import argparse
import os

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENV_ID = "CliffWalking-v1"


def choose_action(Q, s, epsilon, rng):
    n_a = Q.shape[1]
    if rng.random() < epsilon:
        return int(rng.integers(n_a))
    return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))


def train(seed, algo, episodes=500, alpha=0.5, gamma=0.99, epsilon=0.1):
    """algo: 'qlearning' 或 'sarsa'"""
    env = gym.make(ENV_ID)
    rng = np.random.default_rng(seed)
    n_s, n_a = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_s, n_a))
    returns = []

    for ep in range(episodes):
        s, _ = env.reset(seed=int(seed * 100000 + ep))
        a = choose_action(Q, s, epsilon, rng)  # SARSA 需要提前选好下一步动作
        done, total = False, 0.0
        while not done:
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated

            if algo == "qlearning":
                # off-policy: 假设下一步走最优动作(不管实际会不会探索)
                next_value = 0.0 if terminated else Q[s2].max()
                a2 = choose_action(Q, s2, epsilon, rng)  # 实际要走的下一步(用于继续循环)
            else:  # sarsa
                a2 = choose_action(Q, s2, epsilon, rng)  # 先选出实际的下一步动作
                # on-policy: 用实际选出的 a2(可能是探索动作)的价值
                next_value = 0.0 if terminated else Q[s2, a2]

            target = r + gamma * next_value
            Q[s, a] += alpha * (target - Q[s, a])
            s, a, total = s2, a2, total + r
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


def path_to_grid(path, nrows=4, ncols=12):
    """把路径画成字符网格,方便直接在终端看出'贴着悬崖走'还是'绕开悬崖走'。"""
    grid = [["." for _ in range(ncols)] for _ in range(nrows)]
    for c in range(1, ncols - 1):
        grid[nrows - 1][c] = "C"  # 悬崖
    grid[nrows - 1][0] = "S"
    grid[nrows - 1][ncols - 1] = "G"
    for s in path:
        r, c = divmod(s, ncols)
        if grid[r][c] in (".",):
            grid[r][c] = "*"
    return "\n".join("".join(row) for row in grid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    plt.figure(figsize=(7, 5))
    for algo in ["qlearning", "sarsa"]:
        all_returns = []
        last_Q = None
        for seed in args.seeds:
            Q, rets = train(seed, algo, args.episodes, args.alpha, args.gamma, args.epsilon)
            all_returns.append(rets)
            last_Q = Q
            print(
                f"[{algo:9s}] seed={seed} 最后50回合平均回报={rets[-50:].mean():7.1f} "
                f"贪心路径长度={len(greedy_path(Q)) - 1}"
            )
        print(f"[{algo}] 贪心路径(最后一个种子):")
        print(path_to_grid(greedy_path(last_Q)))
        print()

        arr = np.stack(all_returns)
        mean = arr.mean(0)
        # 用滑动平均让曲线更好看
        window = 20
        smooth = np.convolve(mean, np.ones(window) / window, mode="valid")
        plt.plot(smooth, label=algo)

    plt.axhline(-13, color="green", ls="--", lw=1, label="optimal -13")
    plt.ylim(-150, 0)
    plt.xlabel("episode")
    plt.ylabel(f"return (moving avg, window={20})")
    plt.title(f"Q-learning vs SARSA (epsilon={args.epsilon}, {len(args.seeds)} seeds)")
    plt.legend()
    os.makedirs("results", exist_ok=True)
    out = f"results/sarsa_vs_qlearning_eps{args.epsilon}.png"
    plt.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
