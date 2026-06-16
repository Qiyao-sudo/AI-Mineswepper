"""DQN 玩扫雷（纯仿真训练）。

子模块：
- env:    Gymnasium 扫雷环境
- logic:  单步约束逻辑推理
- dqn:    Q 网络 + 经验回放 + 训练
- train:  训练主循环
- play:   仿真观看训好 agent 对局
"""

from .env import MinesweeperEnv

__all__ = ["MinesweeperEnv"]
