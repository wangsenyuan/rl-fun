"""PPO 连续动作版(高斯策略),环境:Gymnasium Pendulum-v1。对应第4课练习5。

和 ppo_cartpole.py 的区别:
1. 策略输出不再是 softmax 概率,而是高斯分布的均值 mu(s);标准差 std 是一个可学习参数(与状态无关)。
2. Actor 和 Critic 用两个独立的网络、两个优化器——吸取第3课"共享层被 critic_loss 冲坏"的教训。
3. 正确区分 terminated(真正结束,后续价值=0)和 truncated(被时间截断,后续价值=V(s_final))。
   Pendulum 每回合固定 200 步,永远是 truncated,所以这一点在这里非常关键。

运行:
    python ppo_pendulum.py --iterations 100 --seeds 0 1 2
    # 对比实验:
    python ppo_pendulum.py --iterations 100 --gamma 0.99
    python ppo_pendulum.py --iterations 100 --no-clip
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
from torch.distributions import Normal


class Actor(nn.Module):
    """输入状态,输出高斯分布 N(mu(s), std^2)。"""

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.mu = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        # log_std 而不是 std:保证 std = exp(log_std) 永远为正,优化时不用管约束
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        mu = self.mu(obs)
        std = self.log_std.exp().expand_as(mu)
        return Normal(mu, std)


class Critic(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def collect_rollout(env, actor, critic, n_steps, reward_scale, seed):
    """采集 n_steps 步。每一步都显式记录 next_value 和 episode 是否结束:
    - next_value:terminated 时为 0;truncated 或普通一步时为 V(s')
    - end:这一步之后 episode 是否结束(用来阻止 GAE 跨回合"串"到下一个 episode)
    """
    obs_buf, act_buf, logp_buf, rew_buf, val_buf, next_val_buf, end_buf = [], [], [], [], [], [], []
    s, _ = env.reset(seed=seed)
    ep_returns, ep_total = [], 0.0
    low, high = env.action_space.low, env.action_space.high

    for _ in range(n_steps):
        s_t = torch.as_tensor(s, dtype=torch.float32)
        with torch.no_grad():
            dist = actor.dist(s_t)
            a = dist.sample()
            logp = dist.log_prob(a).sum(-1)  # 多维动作各维独立,log 概率相加
            v = critic(s_t)

        # 送进环境前裁剪到合法范围 [-2, 2];但存下来的是未裁剪的 a,保证 log_prob 前后一致
        a_env = np.clip(a.numpy(), low, high)
        s2, r, terminated, truncated, _ = env.step(a_env)
        ep_total += r

        with torch.no_grad():
            v_next = 0.0 if terminated else critic(torch.as_tensor(s2, dtype=torch.float32)).item()
        ended = terminated or truncated

        obs_buf.append(s)
        act_buf.append(a.numpy())
        logp_buf.append(logp.item())
        rew_buf.append(r * reward_scale)
        val_buf.append(v.item())
        next_val_buf.append(v_next)
        end_buf.append(float(ended))

        if ended:
            ep_returns.append(ep_total)
            ep_total = 0.0
            s, _ = env.reset()
        else:
            s = s2

    # rollout 在回合中途被截断:最后一步的 next_value 已经是 V(s'),只需阻止 GAE 继续往后串
    end_buf[-1] = 1.0

    return (
        np.array(obs_buf, dtype=np.float32),
        np.array(act_buf, dtype=np.float32),
        np.array(logp_buf, dtype=np.float32),
        np.array(rew_buf, dtype=np.float32),
        np.array(val_buf, dtype=np.float32),
        np.array(next_val_buf, dtype=np.float32),
        np.array(end_buf, dtype=np.float32),
        ep_returns,
    )


def compute_gae(rewards, values, next_values, ends, gamma, lam):
    """delta_t = r_t + gamma*V(s_{t+1}) - V(s_t);A_t = delta_t + gamma*lam*(1-end_t)*A_{t+1}"""
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * (1.0 - ends[t]) * last
        adv[t] = last
    return adv, adv + values


def train(
    iterations=100,
    steps_per_iter=2000,  # = 10 个完整回合(每回合 200 步)
    gamma=0.9,
    lam=0.95,
    clip_eps=0.2,
    epochs=10,
    minibatch_size=64,
    actor_lr=3e-4,
    critic_lr=1e-3,
    reward_scale=0.1,  # 每步奖励在 [-16, 0],缩小 10 倍让 Critic 的回归目标尺度更温和
    use_clip=True,
    seed=0,
):
    env = gym.make("Pendulum-v1")
    torch.manual_seed(seed)
    np.random.seed(seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    actor, critic = Actor(obs_dim, act_dim), Critic(obs_dim)
    actor_opt = optim.Adam(actor.parameters(), lr=actor_lr)
    critic_opt = optim.Adam(critic.parameters(), lr=critic_lr)

    all_ep_returns, std_history = [], []

    for it in range(iterations):
        obs, acts, old_logp, rews, vals, next_vals, ends, ep_returns = collect_rollout(
            env, actor, critic, steps_per_iter, reward_scale, seed=seed * 100000 + it
        )
        adv, ret = compute_gae(rews, vals, next_vals, ends, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t, acts_t = torch.as_tensor(obs), torch.as_tensor(acts)
        old_logp_t, adv_t, ret_t = torch.as_tensor(old_logp), torch.as_tensor(adv), torch.as_tensor(ret)

        n = len(obs)
        for _ in range(epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, minibatch_size):
                mb = idx[start : start + minibatch_size]

                dist = actor.dist(obs_t[mb])
                new_logp = dist.log_prob(acts_t[mb]).sum(-1)
                ratio = torch.exp(new_logp - old_logp_t[mb])
                surr1 = ratio * adv_t[mb]
                if use_clip:
                    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t[mb]
                    actor_loss = -torch.min(surr1, surr2).mean()
                else:
                    actor_loss = -surr1.mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()

                critic_loss = nn.functional.mse_loss(critic(obs_t[mb]), ret_t[mb])
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

        std = actor.log_std.exp().mean().item()
        std_history.append(std)
        all_ep_returns.extend(ep_returns)
        if (it + 1) % 5 == 0:
            print(f"iter {it+1:3d}  avg_return={np.mean(ep_returns):8.1f}  std={std:.3f}")

    return np.array(all_ep_returns), np.array(std_history)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for seed in args.seeds:
        returns, stds = train(
            iterations=args.iterations,
            gamma=args.gamma,
            clip_eps=args.clip_eps,
            use_clip=not args.no_clip,
            seed=seed,
        )
        window = 10
        smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
        ax1.plot(range(window - 1, len(returns)), smooth, alpha=0.8, label=f"seed {seed}")
        ax2.plot(stds, alpha=0.8, label=f"seed {seed}")

    ax1.axhline(-200, color="green", ls="--", lw=1, label="reference -200")
    ax1.set_xlabel("episode (200 steps each)")
    ax1.set_ylabel("return (moving avg)")
    ax1.set_title("return")
    ax1.legend(fontsize=8)
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("policy std")
    ax2.set_title("exploration: policy std")
    ax2.legend(fontsize=8)

    tag = []
    if args.no_clip:
        tag.append("no-clip")
    if args.gamma != 0.9:
        tag.append(f"gamma{args.gamma}")
    if args.clip_eps != 0.2:
        tag.append(f"eps{args.clip_eps}")
    fig.suptitle("PPO on Pendulum" + (f" ({', '.join(tag)})" if tag else ""))
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/ppo_pendulum" + ("_" + "_".join(tag) if tag else "") + ".png"
    fig.savefig(out, dpi=120)
    print("已保存", out)


if __name__ == "__main__":
    main()
