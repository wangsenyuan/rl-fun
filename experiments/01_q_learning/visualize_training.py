"""可视化 Q-learning 训练过程:生成一个 GIF 动画,展示棋盘价值/动作随训练的演变,以及训练曲线。

不依赖 gym,直接手写 CliffWalking 的转移逻辑(4x12 格子,起点左下,终点右下,中间底部一排悬崖)。

运行:
    python visualize_training.py
    # 输出: results/q_learning_training.gif
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt

NROWS, NCOLS = 4, 12
N_S, N_A = NROWS * NCOLS, 4  # 0=up,1=right,2=down,3=left
START, GOAL = (3, 0), (3, 11)
CLIFF = {(3, c) for c in range(1, 11)}
ARROWS = {0: (0, 0.35), 1: (0.35, 0), 2: (0, -0.35), 3: (-0.35, 0)}


def to_s(r, c):
    return r * NCOLS + c


def step(r, c, a):
    if a == 0:
        nr, nc = max(r - 1, 0), c
    elif a == 1:
        nr, nc = r, min(c + 1, NCOLS - 1)
    elif a == 2:
        nr, nc = min(r + 1, NROWS - 1), c
    else:
        nr, nc = r, max(c - 1, 0)
    if (nr, nc) in CLIFF:
        return START, -100.0, False
    if (nr, nc) == GOAL:
        return (nr, nc), -1.0, True
    return (nr, nc), -1.0, False


def train_with_snapshots(seed, episodes=300, alpha=0.5, gamma=0.99, epsilon=0.1, snap_every=3):
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_S, N_A))
    snaps_ep, snaps_Q, returns = [], [], []
    for ep in range(episodes):
        r, c = START
        total, done, steps = 0.0, False, 0
        while not done and steps < 200:
            s = to_s(r, c)
            if rng.random() < epsilon:
                a = int(rng.integers(N_A))
            else:
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            (nr, nc), rew, done = step(r, c, a)
            s2 = to_s(nr, nc)
            target = rew + (0.0 if done else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
            r, c = nr, nc
            total += rew
            steps += 1
        returns.append(total)
        if ep % snap_every == 0 or ep == episodes - 1:
            snaps_ep.append(ep)
            snaps_Q.append(Q.copy())
    return np.array(snaps_ep), np.array(snaps_Q), np.array(returns)


def main():
    snaps_ep, snaps_Q, returns = train_with_snapshots(seed=1)
    vmin = snaps_Q.max(axis=1).min()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})

    def render(i):
        ax.clear()
        ax2.clear()
        Q = snaps_Q[i]
        V = Q.max(axis=1).reshape(NROWS, NCOLS)
        A = Q.argmax(axis=1).reshape(NROWS, NCOLS)
        ax.imshow(V, cmap="viridis", vmin=vmin, vmax=0)
        for r in range(NROWS):
            for c in range(NCOLS):
                if (r, c) in CLIFF:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="red", alpha=0.5))
                elif (r, c) == START:
                    ax.text(c, r, "S", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
                elif (r, c) == GOAL:
                    ax.text(c, r, "G", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
                else:
                    dx, dy = ARROWS[A[r, c]]
                    ax.arrow(c, r, dx, -dy, head_width=0.15, head_length=0.12, color="white")
        ax.set_title(f"Episode {snaps_ep[i]} | color=max_a Q(s,a) | arrow=best action | red=cliff")
        ax.set_xticks([])
        ax.set_yticks([])

        ax2.plot(returns[: snaps_ep[i] + 1], color="tab:blue", lw=1)
        ax2.axhline(-13, color="green", ls="--", lw=1, label="optimal return -13")
        ax2.set_xlim(0, len(returns))
        ax2.set_ylim(-250, 0)
        ax2.set_xlabel("episode")
        ax2.set_ylabel("episode return")
        ax2.set_title("training curve")
        ax2.legend(loc="lower right", fontsize=8)
        return []

    ani = animation.FuncAnimation(fig, render, frames=len(snaps_ep), interval=120)
    os.makedirs("results", exist_ok=True)
    out = "results/q_learning_training.gif"
    ani.save(out, writer="pillow", fps=10)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
