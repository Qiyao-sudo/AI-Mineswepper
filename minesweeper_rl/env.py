"""Gymnasium 扫雷环境（核心）。

棋盘 H×W，n_mines 颗雷。观察 = (H, W, 11) one-hot 11 通道：
    [0..8]=已揭开的数字, 9=未揭开(hidden), 10=旗。
动作 = Discrete(H*W)，每个动作 = 揭开某格（仅左键；不插旗也能赢）。
首步安全：第一次 step 后再生雷，排除首格及其 8 邻（经典扫雷"首点必开"）。
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# 通道语义
NUM_CHANNELS = 11
HIDDEN = 9
FLAG = 10


class MinesweeperEnv(gym.Env):
    """扫雷 Gymnasium 环境。

    参数:
        rows, cols: 棋盘大小
        n_mines:    雷数（必须 < rows*cols - 9，保证首点安全有空间）
        max_steps:  单局步数上限（防止无限循环）
    """

    metadata = {"render_modes": []}

    def __init__(self, rows: int = 9, cols: int = 9, n_mines: int = 10, max_steps: int | None = None):
        super().__init__()
        if n_mines >= rows * cols - 9:
            raise ValueError("雷数过多，无法保证首点安全区域")
        self.rows = rows
        self.cols = cols
        self.n_mines = n_mines
        self.n_cells = rows * cols
        self.n_safe = self.n_cells - n_mines  # 安全格总数，用于奖励归一化
        self.max_steps = max_steps if max_steps is not None else self.n_safe * 3

        # 状态
        self._mines: np.ndarray = np.zeros((rows, cols), dtype=bool)      # 真实雷布局
        self._numbers: np.ndarray = np.zeros((rows, cols), dtype=np.int8) # 每格周围雷数
        self._revealed: np.ndarray = np.zeros((rows, cols), dtype=bool)   # 是否已揭开
        self._flagged: np.ndarray = np.zeros((rows, cols), dtype=bool)    # 是否已插旗
        self._first_click: bool = True
        self._steps: int = 0
        self._revealed_safe: int = 0

        # 空间
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(rows, cols, NUM_CHANNELS), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_cells)

    # ---------- Gymnasium API ----------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._mines.fill(False)
        self._numbers.fill(0)
        self._revealed.fill(False)
        self._flagged.fill(False)
        self._first_click = True
        self._steps = 0
        self._revealed_safe = 0
        return self._observe(), self._info()

    def step(self, action: int):
        self._steps += 1
        r, c = divmod(int(action), self.cols)

        # 首步：先生雷（排除首格及 8 邻），保证首点必开一片安全
        if self._first_click:
            self._place_mines_excluding(r, c)
            self._first_click = False

        # 非法动作：已揭开 或 已插旗
        if self._revealed[r, c] or self._flagged[r, c]:
            return self._observe(), -0.01, False, False, self._info()

        # 踩雷
        if self._mines[r, c]:
            self._revealed[r, c] = True  # 揭开雷
            return self._observe(), -1.0, True, False, self._info()

        # 安全揭开（含泛洪展开 0 格）
        newly = self._flood_reveal(r, c)
        reward = newly / self.n_safe  # 每新揭一格安全格：+1/总安全格数

        # 胜利判定：所有安全格都揭开
        terminated = self._revealed_safe >= self.n_safe
        if terminated:
            reward = 1.0
        truncated = self._steps >= self.max_steps and not terminated
        return self._observe(), float(reward), terminated, truncated, self._info()

    def get_action_mask(self) -> np.ndarray:
        """返回 bool 掩码：True = 合法可点（未揭开且未插旗）。"""
        return (~self._revealed) & (~self._flagged)

    # ---------- 内部 ----------
    def _place_mines_excluding(self, r: int, c: int):
        """随机布雷，排除 (r,c) 及其 8 邻。"""
        forbidden = set()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    forbidden.add(nr * self.cols + nc)
        all_idx = np.arange(self.n_cells)
        allowed = all_idx[~np.isin(all_idx, np.fromiter(forbidden, dtype=np.int64))]
        chosen = self.np_random.choice(allowed, size=self.n_mines, replace=False)
        for idx in chosen:
            self._mines[idx // self.cols, idx % self.cols] = True
        # 计算每格周围雷数
        self._numbers = self._compute_numbers()

    def _compute_numbers(self) -> np.ndarray:
        nums = np.zeros((self.rows, self.cols), dtype=np.int8)
        for r in range(self.rows):
            for c in range(self.cols):
                if self._mines[r, c]:
                    continue
                cnt = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols and self._mines[nr, nc]:
                            cnt += 1
                nums[r, c] = cnt
        return nums

    def _flood_reveal(self, r: int, c: int) -> int:
        """从 (r,c) 开始泛洪揭开（扫雷标准 0 展开）。返回新揭开的安全格数。"""
        stack = [(r, c)]
        newly = 0
        while stack:
            cr, cc = stack.pop()
            if not (0 <= cr < self.rows and 0 <= cc < self.cols):
                continue
            if self._revealed[cr, cc] or self._flagged[cr, cc]:
                continue
            if self._mines[cr, cc]:
                continue
            self._revealed[cr, cc] = True
            self._revealed_safe += 1
            newly += 1
            # 数字为 0 → 继续展开邻居
            if self._numbers[cr, cc] == 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        stack.append((cr + dr, cc + dc))
        return newly

    def _observe(self) -> np.ndarray:
        obs = np.zeros((self.rows, self.cols, NUM_CHANNELS), dtype=np.float32)
        hidden_mask = ~self._revealed
        # 已揭开的格子：填对应数字通道
        for num in range(9):
            mask = self._revealed & (self._numbers == num)
            obs[mask, num] = 1.0
        # 未揭开 → 通道 9
        obs[hidden_mask, HIDDEN] = 1.0
        # 插旗 → 通道 10（注：插旗格未揭开，所以 hidden 通道也为 1，这里覆盖为 flag）
        flag_mask = self._flagged & ~self._revealed
        obs[flag_mask, HIDDEN] = 0.0
        obs[flag_mask, FLAG] = 1.0
        return obs

    def _info(self) -> dict:
        return {
            "revealed_safe": self._revealed_safe,
            "n_safe": self.n_safe,
            "steps": self._steps,
        }

    # ---------- 逻辑推理模块使用的访问器 ----------
    @property
    def revealed(self) -> np.ndarray:
        return self._revealed

    @property
    def flagged(self) -> np.ndarray:
        return self._flagged

    @property
    def numbers(self) -> np.ndarray:
        return self._numbers

    @property
    def mines(self) -> np.ndarray:
        return self._mines
