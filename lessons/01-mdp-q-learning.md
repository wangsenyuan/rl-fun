# 第 1 课:MDP 与 Q-learning

## 1. 强化学习在做什么
智能体(agent)在环境中每一步观察状态 `s`,选动作 `a`,得到奖励 `r` 和下一个状态 `s'`。目标:学一个策略 π(a|s),使**累计折扣回报**最大:

    G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...

γ∈[0,1) 是折扣因子:越小越短视。

## 2. MDP
五元组 (S, A, P, R, γ)。P(s'|s,a) 是转移概率。**马尔可夫性**:未来只依赖当前状态,不依赖历史。

## 3. 价值函数
- 状态价值 V^π(s) = E[G_t | s_t = s]
- 动作价值 Q^π(s,a) = E[G_t | s_t = s, a_t = a]

**Bellman 最优方程**:

    Q*(s,a) = E[ r + γ · max_a' Q*(s',a') ]

意思是:当前动作的价值 = 即时奖励 + 折扣后的"下一状态的最好价值"。

## 4. Q-learning(表格型)
用采样去逼近 Bellman 最优方程,每走一步更新:

    Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a') − Q(s,a) ]

方括号里是 **TD 误差**:目标值减当前估计。
- α:学习率
- ε-greedy:以概率 ε 随机探索,否则选 argmax Q。探索与利用的平衡是 RL 的核心矛盾。
- Q-learning 是 **off-policy**:行为策略(ε-greedy)和被学习的策略(greedy)不同。SARSA 是 on-policy,用实际选的 a' 而不是 max。

## 5. 直观理解(一个找餐馆的例子)

想象你在一个陌生城市找餐馆。你每天选一家吃,吃完打个分(奖励),想找到**长期最好吃**的那家——不是一次最好,而是整个旅程总分最高。

- **状态 s**:你现在在哪个路口
- **动作 a**:往哪走
- **奖励 r**:走一步的即时反馈
- 你不知道地图,只能边走边试,从结果中学会"在哪个路口该往哪走"。

**Q 表**就是一张记事本:每个路口 × 每个方向,记一个数字,表示"我在这个路口往这个方向走,估计以后总共能拿到多少分"。一开始全是 0,随着尝试慢慢变准。

**数字怎么变准**——核心就一句话:**用新经验修正旧估计。**

走一步后,你有两个"对未来的估计":
- 旧估计:走之前记事本上写的数字 `Q(s,a)`
- 新估计:`r + γ · max Q(s',·)`,即"这一步的奖励 + 新路口里最好选择的价值"

如果新估计比旧估计高,说明之前低估了,就把旧数字往上调一点;反之往下调。调多少由 α(学习率)决定。这就是更新公式的来源,公式只是把这段话写成了符号。

两个旋钮:
- **γ(折扣)**:未来奖励打几折。越大越有远见。
- **ε(探索)**:留一点概率随机走,否则可能一直吃着还不错的第一家,发现不了更好的。

## 6. 对着代码逐行讲(`experiments/01_q_learning/q_learning.py`)

### `train` 函数

```python
env = gym.make(ENV_ID)
rng = np.random.default_rng(seed)
n_s, n_a = env.observation_space.n, env.action_space.n
Q = np.zeros((n_s, n_a))
returns = []
```
创建环境(4×12 的悬崖世界,48 个状态、4 个动作);`Q` 就是"记事本",形状是 `(状态数, 动作数)` = `(48, 4)`,一开始全 0;`returns` 用来记录每回合的总分。

```python
for ep in range(episodes):          # 外层:跑很多回合
    s, _ = env.reset(...)
    while not done:                  # 内层:一回合内一步步走
        if rng.random() < epsilon:
            a = 随机动作              # 探索
        else:
            a = Q[s] 里最大值对应的动作  # 利用(平局随机选一个)
        s2, r, terminated, truncated, _ = env.step(a)
        target = r + (0 if terminated else gamma * Q[s2].max())
        Q[s, a] += alpha * (target - Q[s, a])   # 核心更新
        s, total = s2, total + r
    returns.append(total)
```
- 外层循环是"练很多次",内层循环是"每次一步步走、一步步修正 Q 表"。
- `target` 就是"新估计":这一步奖励 + 折扣后下一状态的最好价值;如果 `terminated`(真正结束,到终点或掉悬崖),就没有"以后"了,后面那项是 0。
- `total` 在**一回合内部按步骤累加**奖励,但只有回合**结束**时才把累加好的 `total` 整体存进 `returns` 一次——所以 `returns`(也就是训练曲线)画的是**按回合**的总回报,不是按每一步的值。曲线上往下戳的毛刺,是某一回合探索时掉进了悬崖(-100),不是某一步的值变差。

### `greedy_path` 函数

```python
def greedy_path(Q, max_steps=100):
    env = gym.make(ENV_ID)
    s, _ = env.reset(seed=0)
    for _ in range(max_steps):
        s, _, terminated, truncated, _ = env.step(int(Q[s].argmax()))  # 永远选最大值,不探索
        ...
```
和 `train` 的关键区别:**没有 ε-greedy,永远选 `argmax`**。这是训练**之后**用来检验"学到的策略到底是什么"——不带探索噪声地走一遍。

这也解释了为什么训练时的回报(-27 到 -64)比贪心路径的回报(-13)差很多:
- `train` 里走的是带 10% 随机探索的路,时不时会掉悬崖;
- `greedy_path` 里走的是纯粹"记事本上最好的那条路",也就是学到的最优策略本身。

小提醒:如果两个动作 Q 值打平(常见于刚开始训练,或者还没收敛的格子),`argmax` 永远选第一个,没有随机打破平局;这和 `train` 里"平局随机选"不一样,通常无害,但如果 `greedy_path` 偶尔卡住或绕圈,可以从这里查。

## 7. 训练动画

为了直观看到 Q 表随训练变化的过程,生成了一个动画(脚本见 `experiments/01_q_learning/visualize_training.py`,输出到 `results/q_learning_training.gif`):

![Q-learning 训练动画](../experiments/01_q_learning/results/q_learning_training.gif)

- **左边棋盘**:颜色深浅 = 该格子的最优价值估计 `max_a Q(s,a)`(越亮越接近 0);白色箭头 = 该格子当前 Q 值最大的动作;红色 = 悬崖,S/G = 起点/终点。
- **右边曲线**:训练曲线(按回合的总回报),绿色虚线是理论最优值 -13。

**能看到的规律**:
1. 一开始棋盘颜色均匀、箭头杂乱——Q 表全 0,什么都不知道。
2. 价值信息从终点附近向外"扩散":离终点近的格子先变亮(因为它们的更新直接用到终点奖励),远处的格子要等好多步间接传递过去——这是 Bellman 方程"价值从后往前传播"的直观体现。
3. 悬崖边的箭头逐渐指向"贴着悬崖走"(最短路径),但训练曲线一直有毛刺往下跳,是探索时偶尔掉下悬崖的结果。

## 7b. 练习 4 参考答案:Q-learning vs SARSA

用 `experiments/01_q_learning/sarsa_vs_qlearning.py` 实际跑出来的结果(ε=0.1,3 个种子):

```
[qlearning] seed=0 最后50回合平均回报=  -46.8 贪心路径长度=13
[qlearning] seed=1 最后50回合平均回报=  -59.9 贪心路径长度=13
[qlearning] seed=2 最后50回合平均回报=  -50.9 贪心路径长度=13

[sarsa    ] seed=0 最后50回合平均回报=  -28.8 贪心路径长度=100 (*)
[sarsa    ] seed=1 最后50回合平均回报=  -24.9 贪心路径长度=17
[sarsa    ] seed=2 最后50回合平均回报=  -27.8 贪心路径长度=17
```

(*) seed=0 的 SARSA 卡在了死循环,100 步内没走到终点,见下面"异常情况"说明。

**训练曲线**:

![Q-learning vs SARSA 训练曲线](../experiments/01_q_learning/results/sarsa_vs_qlearning_eps0.1.png)

橙色(SARSA)全程在蓝色(Q-learning)上方——SARSA 训练期回报更好、更稳定。

**学到的策略对比(seed=2)**:

![Q-learning vs SARSA 路径对比](../experiments/01_q_learning/results/sarsa_vs_qlearning_paths.png)

- **Q-learning**(左):贴着悬崖边走,13 步,最短路径。它学的是"假设下一步走最优动作"的价值,所以胆子最大。
- **SARSA**(右):绕到最上面一排,17 步,离悬崖整整两格远。它把"自己有 10% 概率乱走"算进了价值估计,宁可多走几步也要安全。

**结论**(回答练习 4 的问题):Q-learning 是 off-policy,学的是最优贪心策略本身的价值,不管实际执行时会不会探索,所以敢走风险最高的最短路径;训练时用 ε-greedy 实际执行,就会经常探索着掉下悬崖,导致训练期回报很差。SARSA 是 on-policy,学的是"实际会执行的 ε-greedy 策略"的价值,探索的风险已经被算进了 Q 值里,所以学出来的策略本身就会主动远离悬崖,牺牲路径长度换取安全性和更稳定的训练期表现。

**异常情况:SARSA 某个种子贪心路径长度 = 100**

`greedy_path` 用 `Q[s].argmax()`,永远选第一个最大值,不会在平局时随机选择。如果某个格子的 Q 值出现平局(比如"上"和"左"相等),贪心评估就可能在两个格子之间来回走,永远走不到终点,被 `max_steps=100` 截断。

这不是训练失败,只是贪心评估阶段的一个边界情况,而且更容易出现在 SARSA 上——因为它的更新用的是实际选的下一步动作而不是 max,收敛通常比 Q-learning 慢,某些格子的 Q 值更容易没有完全分出高低。解决办法:增加训练回合数(比如到 1000~2000),或者给 `greedy_path` 加平局随机打破(和 `train` 里一样)。

## 8. 练习(见 `experiments/01_q_learning/`)
1. 运行 `q_learning.py`,在 CliffWalking 上训练,观察奖励曲线和学到的路径。
2. 改 ε(0.01 / 0.1 / 0.3),比较收敛速度,每组 3 个种子。
3. 改 γ(0.5 / 0.9 / 0.99),观察路径变化,并解释原因。
4. 实现 SARSA,和 Q-learning 对比:为什么 SARSA 会走离悬崖更远的安全路径?
5. 思考:状态空间变大(如图像)时,Q 表为什么不可行?(为第 5 周 DQN 做铺垫)

## 9. 阅读
- Sutton & Barto 第 3 章(MDP)、第 6.4–6.5 节(Q-learning、SARSA)
- David Silver 课程第 1–2 讲
