"""dqn.py 冒烟测试：网络前向、选动作、learn() 在 CUDA 上跑通。

运行：python -m minesweeper_rl.tests.test_dqn
"""

import numpy as np
import torch

from ..dqn import DQNAgent, QNetwork, get_device
from ..env import MinesweeperEnv, NUM_CHANNELS


def test_network_forward():
    net = QNetwork(9, 9).to(get_device())
    x = torch.randn(8, NUM_CHANNELS, 9, 9, device=get_device())
    out = net(x)
    assert out.shape == (8, 81), out.shape
    print("[OK] QNetwork 前向 (B=8 -> 81 actions)")


def test_agent_on_cuda():
    device = get_device()
    agent = DQNAgent(9, 9, device=device)
    # 确认网络在 GPU 上
    assert next(agent.policy_net.parameters()).is_cuda, "policy_net 不在 GPU"
    print(f"[OK] Agent 网络在 {device}")


def test_select_action_respects_mask():
    env = MinesweeperEnv()
    agent = DQNAgent(9, 9)
    obs, _ = env.reset(seed=0)
    mask = env.get_action_mask()
    # greedy 模式 + 全 mask，应返回合法动作
    a = agent.select_action(obs, mask, greedy=True)
    assert 0 <= a < 81
    assert mask.reshape(-1)[a], f"选了非法动作 {a}"
    print(f"[OK] 选动作遵守 mask（greedy action={a}）")


def test_logic_safe_priority():
    """有 logic_safe 时优先点 safe 格。"""
    env = MinesweeperEnv()
    agent = DQNAgent(9, 9)
    obs, _ = env.reset(seed=0)
    mask = env.get_action_mask()
    safe = {(0, 0), (3, 3)}
    for _ in range(20):
        a = agent.select_action(obs, mask, logic_safe=safe, greedy=True)
        assert a in {0, 3 * 9 + 3}, a
    print("[OK] logic_safe 优先")


def test_learn_runs():
    """填满 buffer 后 learn() 应返回正 loss，且在 GPU 上不报错。"""
    env = MinesweeperEnv()
    agent = DQNAgent(9, 9, batch_size=32)
    obs, _ = env.reset(seed=1)
    # 随机交互填 buffer
    for _ in range(200):
        mask = env.get_action_mask()
        if not mask.any():
            obs, _ = env.reset(seed=np.random.randint(0, 1000))
            mask = env.get_action_mask()
            continue
        a = agent.select_action(obs, mask, greedy=False)
        next_obs, r, term, trunc, _ = env.step(a)
        next_mask = env.get_action_mask()
        done = term or trunc
        agent.store(obs, a, r, next_obs, done, next_mask.reshape(-1))
        obs = next_obs
        if done:
            obs, _ = env.reset(seed=np.random.randint(0, 1000))
    loss = agent.learn()
    assert loss is not None and loss > 0, loss
    print(f"[OK] learn() 在 GPU 运行，loss={loss:.4f}")


def test_save_load_roundtrip(tmp_path=None):
    import tempfile, os
    agent = DQNAgent(9, 9)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        agent.save(p)
        agent2 = DQNAgent(9, 9)
        agent2.load(p)
        assert agent2.steps_done == agent.steps_done
    print("[OK] save/load 往返")


def main():
    test_network_forward()
    test_agent_on_cuda()
    test_select_action_respects_mask()
    test_logic_safe_priority()
    test_learn_runs()
    test_save_load_roundtrip()
    print("\n所有 dqn 冒烟测试通过 [OK]")


if __name__ == "__main__":
    main()
