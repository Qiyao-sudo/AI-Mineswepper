"""单步约束逻辑推理（标 safe / mine）。

对每个已揭开的数字格统计：
  - 若 数字 == 已标雷邻居数      → 其余未揭邻居标 safe
  - 若 数字 - 已标雷 == 未揭邻居数 → 所有未揭邻居标 mine
返回 {safe_cells, mine_cells}，均为 set[(r,c)]。

注意：本模块仅依赖 env 的 revealed / flagged / numbers（已知信息），
不使用真实雷布局 mines（那是作弊）。
"""

from __future__ import annotations

from collections import namedtuple
from typing import Iterable

import numpy as np


LogicResult = namedtuple("LogicResult", ["safe_cells", "mine_cells"])


def _neighbors(r: int, c: int, rows: int, cols: int) -> Iterable[tuple[int, int]]:
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                yield nr, nc


def infer(revealed: np.ndarray, flagged: np.ndarray, numbers: np.ndarray) -> LogicResult:
    """根据当前已知信息推断 safe / mine。

    参数:
        revealed: (H,W) bool，是否已揭开
        flagged:  (H,W) bool，是否已插旗（视为已知雷）
        numbers:  (H,W) int，已揭开格的周围雷数（未揭开格的值无意义）

    返回:
        LogicResult(safe_cells, mine_cells)，均为 set[(r,c)]，
        且与 revealed/flagged 互斥（只标未揭未旗的格）。
    """
    rows, cols = revealed.shape
    safe_cells: set[tuple[int, int]] = set()
    mine_cells: set[tuple[int, int]] = set()

    for r in range(rows):
        for c in range(cols):
            # 只对已揭开的数字格（数字 > 0）做约束
            if not revealed[r, c]:
                continue
            n = int(numbers[r, c])
            if n == 0:
                continue

            unrevealed_neighbors: list[tuple[int, int]] = []
            flagged_count = 0
            for nr, nc in _neighbors(r, c, rows, cols):
                if flagged[nr, nc]:
                    flagged_count += 1
                elif not revealed[nr, nc]:
                    unrevealed_neighbors.append((nr, nc))

            # 规则 1：数字 == 已标雷邻居数 → 其余未揭邻居标 safe
            if n == flagged_count and unrevealed_neighbors:
                for cell in unrevealed_neighbors:
                    safe_cells.add(cell)
            # 规则 2：剩余雷数 == 未揭邻居数 → 所有未揭邻居标 mine
            elif n - flagged_count == len(unrevealed_neighbors) and unrevealed_neighbors:
                for cell in unrevealed_neighbors:
                    mine_cells.add(cell)

    # 去掉冲突：同时被标 safe 和 mine 的格（理论上不该出现，保守丢弃）
    conflict = safe_cells & mine_cells
    if conflict:
        safe_cells -= conflict
        mine_cells -= conflict

    return LogicResult(safe_cells=safe_cells, mine_cells=mine_cells)
