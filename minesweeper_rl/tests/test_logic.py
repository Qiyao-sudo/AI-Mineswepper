"""logic.py 单元测试：构造已知局面，断言 safe/mine 标注正确。

运行：python -m minesweeper_rl.tests.test_logic
"""

import numpy as np

from ..logic import infer


def _make(revealed, flagged, numbers):
    return (
        np.array(revealed, dtype=bool),
        np.array(flagged, dtype=bool),
        np.array(numbers, dtype=np.int8),
    )


def test_simple_safe_rule():
    """数字 1 旁边已有 1 颗旗 → 其余未揭邻居 safe。"""
    # 3x3：中心格(1,1) 数字=1，左上(0,0) 插旗，其余邻居未揭
    revealed = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    flagged = [
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    numbers = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    # (1,1) 的邻居中未揭未旗的：(0,1)(1,0)(1,2)(2,0)(2,1)(2,2) 应全 safe
    expected_safe = {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)}
    assert res.safe_cells == expected_safe, f"safe={res.safe_cells} expected={expected_safe}"
    assert res.mine_cells == set(), res.mine_cells
    print("[OK] 规则1：数字==旗数 → 其余邻居 safe")


def test_simple_mine_rule():
    """数字 2，已有 1 颗旗，2 个未揭邻居 → 剩余雷数=1，邻居数=2 不等，不触发；
    改造：数字 2，0 颗旗，2 个未揭邻居 → 剩余雷数=2 == 邻居数 → 全 mine。"""
    revealed = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    flagged = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    numbers = [
        [0, 0, 0],
        [0, 2, 0],
        [0, 0, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    # (1,1) 邻居 8 个全未揭，但只 2 颗雷 → 不触发 mine 规则（n-0 != 8）
    # 改成：只让 2 个邻居未揭，其余已揭开
    revealed = [
        [1, 1, 1],
        [1, 1, 0],
        [1, 1, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    expected_mine = {(1, 2), (2, 2)}
    assert res.mine_cells == expected_mine, f"mine={res.mine_cells} expected={expected_mine}"
    assert res.safe_cells == set(), res.safe_cells
    print("[OK] 规则2：剩余雷数==未揭邻居数 → 全 mine")


def test_no_constraint():
    """数字格约束不满足任一规则 → 不标任何格。"""
    revealed = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    flagged = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    numbers = [
        [0, 0, 0],
        [0, 2, 0],
        [0, 0, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    assert res.safe_cells == set() and res.mine_cells == set()
    print("[OK] 无约束时不标注")


def test_zero_number_ignored():
    """数字 0 的格不产生约束（0 展开已由 env 泛洪处理）。"""
    revealed = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    flagged = [[0] * 3 for _ in range(3)]
    numbers = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    assert res.safe_cells == set() and res.mine_cells == set()
    print("[OK] 数字 0 不产生约束")


def test_multi_cell_propagation():
    """多个数字格联合：一个格被标 mine 后，应影响相邻数字格的 safe 判定。
    注：本模块是单步推理，不做多轮传播，仅验证单步结果。
    """
    # 构造：左上数字1（0,1），其邻居(0,0)未揭；(0,1)右邻(0,2)未揭并已知是雷
    # 右上数字1（1,2）已揭，邻居(0,2)未揭且是雷 → 右上格其余邻居 safe
    revealed = [
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ]
    flagged = [[0] * 3 for _ in range(3)]
    numbers = [
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ]
    rev, flg, num = _make(revealed, flagged, numbers)
    res = infer(rev, flg, num)
    # 单步无旗，无法推断；该用例验证不崩溃
    print(f"[OK] 多格单步推理（safe={len(res.safe_cells)} mine={len(res.mine_cells)}）")


def main():
    test_simple_safe_rule()
    test_simple_mine_rule()
    test_no_constraint()
    test_zero_number_ignored()
    test_multi_cell_propagation()
    print("\n所有 logic 测试通过 [OK]")


if __name__ == "__main__":
    main()
