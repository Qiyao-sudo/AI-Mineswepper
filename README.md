# DQN 玩扫雷（GPU 加速 · 纯仿真）

用深度 Q 网络（DQN）+ 逻辑推理辅助训练 AI 玩扫雷。全程在 Python 仿真的 Gymnasium 环境中训练，GPU 加速，不与真实游戏交互。

## 效果

| 版本 | 算法 | 胜率（1000 局评估） | 说明 |
|------|------|---------------------|------|
| v1 | Vanilla DQN | 67.8% | 基线 |
| **v2** | **Double DQN + reward clipping + 软更新** | **71.9%** | 训练稳定，不发散 |

> Beginner 模式（9×9 / 10 雷）的理论胜率上限约 80-85%，因为部分局面必须猜测。

## 快速开始

### 1. 安装依赖

需要 NVIDIA GPU（支持 Blackwell sm_120 需 cu128 构建）。

```bash
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

验证 GPU：

```bash
python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
```

### 2. 运行测试

```bash
python -m minesweeper_rl.tests.test_env
python -m minesweeper_rl.tests.test_logic
python -m minesweeper_rl.tests.test_dqn
```

### 3. 训练

```bash
# 默认 30000 episode，输出到 models_v2/ 和 logs_v2/
python -m minesweeper_rl.train --episodes 30000

# 自定义参数
python -m minesweeper_rl.train --episodes 50000 --lr 5e-5 --gamma 0.9
```

训练日志写入 `logs_v2/train_log.csv`，可用 TensorBoard 查看：

```bash
tensorboard --logdir logs_v2
```

### 4. 观看对局

```bash
# 加载最优模型，跑 5 局终端动画
python -m minesweeper_rl.play --model models_v2/dqn_best.pt --episodes 5

# 调整动画速度
python -m minesweeper_rl.play --model models_v2/dqn_best.pt --delay 0.1
```

## 工程结构

```
minesweeper_rl/
  __init__.py
  env.py        # Gymnasium 扫雷环境（11通道观察、首点安全、泛洪展开）
  logic.py      # 单步约束逻辑推理（标 safe / mine）
  dqn.py        # Double DQN：CNN Q网络 + 经验回放 + 软更新
  train.py      # 训练主循环（ε-greedy + mask + logic 辅助）
  play.py       # 仿真观看训好 agent 对局（终端动画）
  tests/        # 单元测试（env / logic / dqn）
requirements.txt
```

## 技术细节

### 环境（env.py）
- **棋盘**：9×9 / 10 雷（Beginner），可配置
- **观察**：`(H, W, 11)` one-hot，通道 `[0-8=数字, 9=未揭, 10=旗]`
- **动作**：`Discrete(H*W)`，揭开某格
- **首点安全**：第一步后再生雷，排除首格及 8 邻
- **奖励**：揭安全格 `+1/总安全格`，踩雷 `-1`，胜利 `+1`，非法 `-0.01`

### 逻辑推理（logic.py）
对每个已揭数字格：
- `数字 == 已标雷邻居数` → 其余未揭邻居标 **safe**
- `数字 - 已标雷 == 未揭邻居数` → 所有未揭邻居标 **mine**

训练时作为额外 mask（避开已知雷），对局时确定 safe 直接点。

### DQN（dqn.py）
- **网络**：3 层 Conv2d → Linear，输出 H*W 个 Q 值
- **Double DQN**：policy_net 选动作，target_net 估值
- **Reward clipping**：[-1, 1]，防止 Q 值发散
- **Huber loss** + 梯度裁剪（clip=1.0）
- **Polyak 软更新**（tau=0.005）
- **lr 线性衰减**

### 训练（train.py）
- ε-greedy（1.0 → 0.05 衰减）+ 动作掩码 + 逻辑 safe 优先
- 固定首点中心（信息量最大）
- 周期评估 + 最优 checkpoint 保存
- CSV + TensorBoard 日志

## 硬件

- 开发环境：RTX 5070 Laptop GPU（8GB，Blackwell sm_120）
- torch 2.11.0+cu128，训练速度约 200 step/s（含逻辑推理开销）
