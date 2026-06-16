# 训练 DQN 玩扫雷（GPU 加速 · 纯仿真）

## Context（背景与目标）
用户要用"奖惩 + 试错迭代"（强化学习）训练一个 AI 玩扫雷。
在 Python 自实现的扫雷 Gym 环境里训练 DQN（每秒可跑数百~上千局，能真正收敛）。
**不做真机部署**（不与 Minesweeper.exe 交互），训练全程在**仿真环境**完成。
**算法**：DQN + 逻辑推理辅助。**硬件**：用 **RTX 5070 Laptop GPU** 加速训练。

### 环境现状（需修复）
- Python 3.12.9；cv2 4.13 已装；GPU = **RTX 5070 Laptop（8GB，Blackwell sm_120）**。
- ⚠️ 现装 `torch 2.2.0+cu118`：① 不支持 Blackwell（cu118 最高只到 sm_90），GPU 跑不了；
  ② 与 numpy 2.4.5 冲突。**必须升级到 cu128 构建的较新 torch**（cu128 才含 sm_120 支持）。
- 缺 `gymnasium`。工作目录 `d:\Project\AI Mineswepper\` 当前为空（绿地项目）。

---

## 工程结构
```
d:\Project\AI Mineswepper\
  requirements.txt
  minesweeper_rl\
    __init__.py
    env.py              # Gymnasium 扫雷环境（核心）
    logic.py            # 单步约束逻辑推理（标 safe / mine）
    dqn.py              # Q 网络 + 经验回放 + 训练逻辑
    train.py            # 训练主循环、日志、存档
    play.py             # 在仿真环境里观看训好 agent 对局（终端动画）
    models\             # 训练 checkpoint（.pt）
    logs\               # csv/tensorboard 训练曲线
  README.md
```

---

## 1. 环境依赖修复（让 RTX 5070 GPU 可用于训练）
- 升级 torch 到支持 Blackwell（sm_120）的 **cu128** 构建（替代当前不支持的 cu118）：
  `pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`
- 新版 torch（2.7/2.8）兼容 numpy 2.x，**无需降级 numpy**。
- 安装 `gymnasium`、`tensorboard`（训练曲线）。
- **GPU 验收脚本**：
  `python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0));x=torch.randn(4,4).cuda();print((x@x).sum().item())"`
  → 必须输出 `True` + `NVIDIA GeForce RTX 5070 Laptop GPU`，且 GPU 矩阵乘法不报错。
- 之后 `dqn.py` / `train.py` 统一把网络与张量搬到 `cuda`（`device = 'cuda' if torch.cuda.is_available() else 'cpu'`）。

## 2. `env.py` — Gymnasium 扫雷环境
- **棋盘**：默认 9×9 / 10 雷（Beginner），可配置（rows, cols, n_mines）。
- **观察空间**：`Box` 形状 `(H, W, 11)`，每格 one-hot 11 通道：
  `[0..8=已揭开的数字, 9=未揭开(hidden), 10=旗]`。归一化到 float32。
- **动作空间**：`Discrete(H*W)`，每个动作 = 揭开某格（仅左键；不插旗也能赢）。
- **非法动作掩码**：已揭开/已插旗的格子在 Q 值里置 `-inf`（mask）。
- **首步安全**：第一步动作后再生雷，排除首格及其 8 邻（经典扫雷"首点必开"），稳定早期训练。
- **奖励 shaping**：
  - 每新揭开一格安全格：`+1 / 总安全格数`（鼓励推进）
  - 踩雷：`-1.0`，episode 结束（输）
  - 揭完所有安全格：`+1.0`，episode 结束（赢）
  - 非法动作（选了已揭开格）：`-0.01` 小罚，不结束
- **终止**：踩雷 / 胜利 / 步数上限。
- 实现 `reset(seed)`、`step(action)`、`get_action_mask()`，遵循 Gymnasium API。

## 3. `logic.py` — 逻辑推理辅助
- 输入当前观察，对每个数字格统计未揭邻居数 vs 已知雷数：
  - 若 `数字 == 已标雷邻居数` → 其余未揭邻居标 **safe**
  - 若 `数字 - 已标雷 == 未揭邻居数` → 所有未揭邻居标 **mine**
- 输出 `{safe_cells, mine_cells}`。用途：
  - **训练时**：作为额外的动作 mask（把"已被证明是雷"的格子 mask 掉），加速收敛。
  - **对局时**：确定 safe 直接点，DQN 只在不确定时决策 → 大幅提高胜率（标准扫雷求解器做法）。

## 4. `dqn.py` — DQN Agent
- **网络**：小型 CNN — 输入 `(H,W,11)` → 2~3 个 Conv2d → Flatten → Linear → 输出 `H*W` 个 Q 值。
- **组件**：经验回放池（容量 ~50k）、target 网络（每 N 步硬同步）、epsilon-greedy（1.0→0.05 衰减）。
- **超参**：`gamma=0.9, lr=1e-4(Adam), batch=128, target_sync=500 步`。
- **TD 目标**：`r + gamma * max_a' Q_target(s', a')`，对 mask 后的 Q 取 max；非法动作不参与。
- 损失 MSE；**网络与张量在 `cuda` 上**（GPU 加速）。

## 5. `train.py` — 训练主循环
- 循环 ~30k episode（可调），每步：选动作（ε-greedy + mask + logic-safe）→ step → 存回放 → 学习。
- 日志：每 500 episode 打印胜率 / 平均奖励 / epsilon，写 csv + tensorboard。
- 周期性存 checkpoint 到 `models/dqn_epXXXX.pt`，存最优（按评估胜率）。
- **训练在后台运行**（耗时数十分钟到 1-2 小时）。

## 6. `play.py` — 仿真观看
- 加载最优模型，在环境里跑若干局，终端打印棋盘动画 + 标注 agent 选择，直观验证。

---

## 验证（Verification）
1. **GPU 可用**：跑上面的 GPU 验收脚本，确认 RTX 5070 被识别且 cuda 张量运算正常。
2. **环境单测**：`python -c "from minesweeper_rl.env import MinesweeperEnv; ..."` 验证 reset/step/mask、首点安全、输赢判定。
3. **逻辑模块单测**：构造已知局面，断言 safe/mine 标注正确。
4. **训练收敛**：训练曲线胜率应从 ~10% 升到 Beginner 实际可达上限（纯 RL 无随机猜测约 70-85%）；GPU 下每秒上千步。
5. **仿真观看**：`python -m minesweeper_rl.play` 肉眼确认 agent 合理推进、能赢。

## 实施顺序（每步可独立验证）
1. 升级 torch 到 cu128 + 装 gymnasium/tensorboard → GPU 验收脚本通过。
2. `env.py` + 单测。
3. `logic.py` + 单测。
4. `dqn.py`（CUDA 版）。
5. `train.py`，后台启动 GPU 训练。
6. `play.py` 验证收敛。
