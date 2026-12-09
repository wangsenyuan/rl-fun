# 机器学习 / 强化学习 学习计划(16 周)

**目标**:能独立做训练、做对比实验,并理解背后的原理。
**假设**:每周投入约 8–10 小时,会基础 Python。Mac 本机做阶段 1–3,阶段 4 的 GPU 训练需要 Linux + NVIDIA 机器或云服务器。
**你的项目**(`~/git/github/rl`):`unitree_mujoco`、`unitree_rl_gym`、`unitree_rl_lab`、`unitree_rl_mjlab`

---

## 阶段 0:基础(第 1–2 周)

| 周 | 内容 | 产出 |
|---|---|---|
| 1 | Python / NumPy / Matplotlib;线性代数、概率、微积分复习(梯度、链式法则、期望) | 用 NumPy 手写线性回归和梯度下降 |
| 2 | PyTorch:Tensor、autograd、`nn.Module`、优化器;监督学习(MLP、过拟合、正则化) | 用 PyTorch 训练 MNIST 分类器 |

**资料**:吴恩达《机器学习》、李沐《动手学深度学习》(d2l.ai)、3Blue1Brown 神经网络系列。

## 阶段 1:RL 核心原理(第 3–6 周)

| 周 | 内容 | 练习 |
|---|---|---|
| 3 | MDP、回报、策略、价值函数、Bellman 方程 | 在 GridWorld / FrozenLake 上手写价值迭代 |
| 4 | 蒙特卡洛、TD、Q-learning、SARSA;探索与利用 | 表格型 Q-learning 解 CliffWalking |
| 5 | DQN:经验回放、目标网络 | 手写 DQN 解 CartPole,画奖励曲线 |
| 6 | 策略梯度、REINFORCE、Actor-Critic、GAE | 手写 REINFORCE 和 A2C |

**资料**:Sutton & Barto《Reinforcement Learning》第 3–6、13 章;David Silver RL 课程;OpenAI Spinning Up;Hugging Face Deep RL Course。

## 阶段 2:PPO 与连续控制(第 7–10 周)

| 周 | 内容 | 练习 |
|---|---|---|
| 7 | TRPO 思想、**PPO**(clip 目标、GAE、minibatch) | 读 CleanRL 的 `ppo_continuous_action.py` |
| 8 | 手写 PPO | 从零实现,在 Pendulum 上跑通 |
| 9 | MuJoCo + Gymnasium:HalfCheetah、Ant、Humanoid | 用 Stable-Baselines3 / CleanRL 训练,保存视频 |
| 10 | 调参与实验方法:多随机种子、学习率、网络大小、奖励缩放、观测归一化 | **对比实验报告**:至少 3 个超参数 × 3 个种子 |

**要掌握的原理**:为什么 clip 能稳定训练;优势函数为何要归一化;策略熵的作用;连续动作为什么用高斯策略。

## 阶段 3:机器人 RL 基础与仿真(第 11–13 周)

| 周 | 内容 | 对应项目 |
|---|---|---|
| 11 | 跑通 MuJoCo 仿真:模型(MJCF)、关节、执行器、PD 控制 | `unitree_mujoco`(`simulate_python`、`example`) |
| 12 | 足式机器人 RL 设计:观测、动作(目标关节位置 + PD)、奖励项、终止条件 | 读 `unitree_rl_gym/legged_gym` 的 env 和 config |
| 13 | 域随机化、课程学习、非对称 Actor-Critic、大规模并行仿真 | 读 `unitree_rl_mjlab/src` 的任务定义 |

**读代码清单**:
1. 奖励函数:每一项在鼓励 / 惩罚什么,权重如何设置。
2. 观测空间:包含哪些量,哪些带噪声。
3. 动作空间:动作缩放、PD 增益。
4. PPO 配置:`num_envs`、`num_steps_per_env`、学习率调度。

## 阶段 4:真正训练(第 14–16 周)

| 周 | 内容 |
|---|---|
| 14 | 搭建 GPU 环境(云服务器或 Linux 机器),跑通 `unitree_rl_mjlab` 的 Go2 速度跟踪训练 |
| 15 | 修改奖励权重、地形、随机化范围,对比训练曲线和行走效果 |
| 16 | Sim2Sim:把策略放到 `unitree_mujoco` 验证;总结报告,选读 `unitree_rl_lab`(Isaac Lab)的差异 |

**Sim2Real** 涉及真机安全,暂不在计划内,有机器人后再做。

---

## 每周节奏建议
- 2–3 小时看理论(书 / 课程)
- 4–5 小时写代码和做实验
- 1 小时写笔记:每周一页,记录"这周搞懂了什么、还没懂什么"

## 里程碑检查
- [ ] 第 6 周:不看参考,手写 DQN 和 REINFORCE
- [ ] 第 8 周:从零实现 PPO 并收敛
- [ ] 第 10 周:完成多种子对比实验报告
- [ ] 第 13 周:能讲清一个足式机器人任务的观测 / 动作 / 奖励设计
- [ ] 第 16 周:完成一次完整的 训练 → 回放 → Sim2Sim 流程

## 常见坑
- 只跑一个随机种子就下结论,RL 方差很大,要多种子。
- 奖励设计有漏洞,机器人学会"作弊"姿势,要看回放视频,不能只看曲线。
- 一上来就读大型项目,卡在工程细节里,先在小环境里搞懂原理。
- 不做对照实验,每次只改一个变量。
