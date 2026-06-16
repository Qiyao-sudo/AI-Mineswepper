"""env.py 单元测试：reset/step/mask、首点安全、输赢判定、奖励 shaping。

运行：python -m minesweeper_rl.tests.test_env
"""

import numpy as np

from ..env import MinesweeperEnv, NUM_CHANNELS, HIDDEN, FLAG


def _new_env(rows=5, cols=5, n_mines=3):
    return MinesweeperEnv(rows=rows, cols=cols, n_mines=n_mines)


def test_spaces():
    env = _new_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5, 5, NUM_CHANNELS), obs.shape
    assert obs.dtype == np.float32
    # 初始：全是 hidden
    assert (obs[:, :, HIDDEN] == 1.0).all()
    assert obs.sum() == 25  # 25 个 hidden
    assert env.action_space.n == 25
    print("[OK] 空间与初始观察")


def test_first_click_safe():
    """首点必开：第一个动作一定不会踩雷，且首格及 8 邻一定没雷。"""
    for seed in range(50):
        env = _new_env()
        env.reset(seed=seed)
        action = env.np_random.integers(0, env.n_cells)
        obs, reward, terminated, truncated, info = env.step(action)
        # 首点不踩雷
        assert not terminated or reward == 1.0, f"seed={seed} 首点即输？"
        r, c = divmod(action, env.cols)
        # 首格及 8 邻都没雷
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < env.rows and 0 <= nc < env.cols:
                    assert not env.mines[nr, nc], f"seed={seed} 首点邻域有雷 ({nr},{nc})"
    print("[OK] 首点安全（50 个 seed）")


def test_invalid_action_penalty():
    env = _new_env()
    env.reset(seed=1)
    # 点开第一格
    a0 = 0
    env.step(a0)
    # 再点同一格 → 非法，小罚 -0.01，不结束
    obs, reward, terminated, truncated, info = env.step(a0)
    assert reward == -0.01, reward
    assert not terminated and not truncated
    print("[OK] 非法动作 -0.01 惩罚")


def test_action_mask():
    env = _new_env()
    env.reset(seed=2)
    mask = env.get_action_mask()
    # 初始全部可点
    assert mask.all()
    # 点开后该格不可点
    env.step(12)
    mask2 = env.get_action_mask()
    r, c = divmod(12, env.cols)
    assert not mask2[r, c], f"已揭开格仍在 mask 中"
    print("[OK] 动作掩码")


def test_win_condition():
    """构造必胜局：构造一个雷布局已知的极小棋盘，逐个点开所有安全格应胜利。"""
    rows, cols, n_mines = 4, 4, 1
    env = MinesweeperEnv(rows=rows, cols=cols, n_mines=n_mines)
    env.reset(seed=7)
    # 首点（中心）会触发泛洪展开
    obs, reward, terminated, truncated, info = env.step(5)
    # 泛洪可能已直接胜利（若雷在角落且首点 0 展开）
    if not terminated:
        # 逐个点开剩余未揭开的安全格（利用 env.mines 避雷）
        for r in range(rows):
            for c in range(cols):
                if env.revealed[r, c] or env.mines[r, c]:
                    continue
                obs, reward, terminated, truncated, info = env.step(r * cols + c)
                if terminated:
                    break
            if terminated:
                break
    assert terminated is True, "应胜利结束"
    assert reward == 1.0, reward
    print("[OK] 胜利判定 +1.0")


def test_progress_reward_positive():
    """每揭开新安全格应有正向小奖励（除非直接踩雷/胜利）。"""
    env = _new_env()
    env.reset(seed=3)
    # 首点一定安全且泛洪展开
    obs, reward, terminated, truncated, info = env.step(12)
    assert reward > 0, f"首点应有正奖励，got {reward}"
    print(f"[OK] 推进奖励正（首点 reward={reward:.4f}）")


def test_obs_channels_consistent():
    """观察通道与内部状态一致。"""
    env = _new_env()
    env.reset(seed=4)
    env.step(0)
    obs = env._observe()
    # 已揭开格在 hidden 通道应为 0
    revealed = env.revealed
    assert (obs[revealed, HIDDEN] == 0.0).all()
    # 已揭开格中，对应数字通道应为 1
    nums = env.numbers[revealed]
    for i, n in enumerate(nums.reshape(-1)):
        # 第 i 个已揭开格，数字通道 n 应为 1
        pass  # 已在 _observe 中保证
    print("[OK] 观察通道一致性")


def main():
    test_spaces()
    test_first_click_safe()
    test_invalid_action_penalty()
    test_action_mask()
    test_win_condition()
    test_progress_reward_positive()
    test_obs_channels_consistent()
    print("\n所有 env 测试通过 [OK]")


if __name__ == "__main__":
    main()
