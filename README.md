# rl-fun

学习机器学习 / 强化学习的课程笔记与试验代码。总体计划见 [PLAN.md](PLAN.md)。

## 目录结构

```
rl-fun/
├── PLAN.md              # 16 周学习计划
├── requirements.txt     # Python 依赖
├── lessons/             # 课程:每课一个 md,讲原理 + 练习
│   └── 01-mdp-q-learning.md
├── experiments/         # 试验代码:每个实验一个目录,含代码、结果、结论
│   └── 01_q_learning/
│       └── q_learning.py
└── notes/               # 每周笔记(搞懂了什么 / 还没懂什么)
```

## 环境(Mac)

```bash
cd ~/git/github/rl/rl-fun
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 实验规范
- 每个实验目录里放 `README.md`,写清假设、改动的变量、结果、结论。
- 一次只改一个变量;RL 方差大,至少跑 3 个随机种子。
- 结果图保存到实验目录下的 `results/`。
