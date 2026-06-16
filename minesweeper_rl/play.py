"""仿真观看训好 agent 对局（终端动画）。

加载最优模型，在环境里跑若干局，终端打印棋盘动画 + 标注 agent 选择。

用法：
    python -m minesweeper_rl.play                    # 默认加载 models/dqn_best.pt，跑 5 局
    python -m minesweeper_rl.play --model models/dqn_ep010000.pt --episodes 3 --delay 0.3
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from . import logic
from .dqn import DQNAgent
from .env import MinesweeperEnv


# 终端显示用字符
HIDDEN_CH = "."
MINE_CH = "*"
FLAG_CH = "F"


def render_board(env: MinesweeperEnv, last_action: int | None = None) -> str:
    """渲染当前棋盘为字符串。last_action 高亮（用方括号）。"""
    lines = []
    # 列号头
    header = "    " + " ".join(f"{c}" for c in range(env.cols))
    lines.append(header)
    lines.append("   +" + "--" * env.cols + "-+")
    for r in range(env.rows):
        row_str = f"{r:>2} |"
        for c in range(env.cols):
            idx = r * env.cols + c
            is_last = (last_action == idx)
            if env.revealed[r, c]:
                if env.mines[r, c]:
                    ch = MINE_CH
                else:
                    n = int(env.numbers[r, c])
                    ch = " " if n == 0 else str(n)
            elif env.flagged[r, c]:
                ch = FLAG_CH
            else:
                ch = HIDDEN_CH
            if is_last:
                row_str += f"[{ch}]"
            else:
                row_str += f" {ch} "
        row_str += "|"
        lines.append(row_str)
    lines.append("   +" + "--" * env.cols + "-+")
    return "\n".join(lines)


def play_one(env: MinesweeperEnv, agent: DQNAgent, seed: int, delay: float = 0.2, use_logic: bool = True, first_move_center: bool = True) -> tuple[bool, float, int]:
    """跑一局，终端动画。返回 (是否胜利, 总奖励, 步数)。"""
    obs, _ = env.reset(seed=seed)
    done = False
    total_r = 0.0
    steps = 0
    won = False
    last_action = None

    print(f"\n========== 第 {seed} 局开始 ==========")
    # 固定首点中心（与训练一致）
    if first_move_center:
        center = (env.rows // 2) * env.cols + (env.cols // 2)
        print(f"步 1: 固定首点中心 ({env.rows//2},{env.cols//2})")
        obs, reward, term, trunc, info = env.step(center)
        total_r += reward
        steps = 1
        last_action = center
        done = term or trunc
        print(render_board(env, last_action=last_action))
        print(f"  reward={reward:+.3f}  累计={total_r:+.3f}  已揭安全={info['revealed_safe']}/{info['n_safe']}")
        time.sleep(delay)
    else:
        print(render_board(env))
        time.sleep(delay)

    while not done:
        mask = env.get_action_mask()
        if not mask.any():
            print("无合法动作，终止")
            break

        logic_safe = None
        if use_logic:
            res = logic.infer(env.revealed, env.flagged, env.numbers)
            logic_safe = res.safe_cells if res.safe_cells else None
            if res.mine_cells:
                for (mr, mc) in res.mine_cells:
                    env._flagged[mr, mc] = True
                mask = env.get_action_mask()

        a = agent.select_action(obs, mask, logic_safe=logic_safe, greedy=True)
        r, c = divmod(a, env.cols)
        src = "logic" if logic_safe and (r, c) in logic_safe else "DQN"
        print(f"\n步 {steps+1}: agent 点 ({r},{c})  [来源: {src}]")
        obs, reward, term, trunc, info = env.step(a)
        total_r += reward
        steps += 1
        done = term or trunc
        last_action = a
        print(render_board(env, last_action=last_action))
        print(f"  reward={reward:+.3f}  累计={total_r:+.3f}  已揭安全={info['revealed_safe']}/{info['n_safe']}")
        time.sleep(delay)
        if done:
            break

    if term and reward == 1.0:
        won = True
        print("\n>>> 胜利！")
    elif term:
        print("\n>>> 踩雷，失败")
    else:
        print("\n>>> 步数耗尽，未决")
    return won, total_r, steps


def play(model_path: str, episodes: int = 5, rows: int = 9, cols: int = 9, n_mines: int = 10, delay: float = 0.2, use_logic: bool = True, first_move_center: bool = True, seed_offset: int = 0):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型不存在: {model_path}")

    env = MinesweeperEnv(rows=rows, cols=cols, n_mines=n_mines)
    agent = DQNAgent(rows, cols)
    agent.load(model_path)
    print(f"[play] 加载模型: {model_path}")
    print(f"[play] 棋盘 {rows}x{cols}, 雷数 {n_mines}, use_logic={use_logic}, first_move_center={first_move_center}")

    wins = 0
    total_steps = 0
    for i in range(episodes):
        won, r, steps = play_one(env, agent, seed=seed_offset + i, delay=delay, use_logic=use_logic, first_move_center=first_move_center)
        if won:
            wins += 1
        total_steps += steps
    print(f"\n========== 汇总 ==========")
    print(f"局数 {episodes} | 胜 {wins} | 胜率 {wins/episodes*100:.1f}% | 平均步数 {total_steps/episodes:.1f}")


def main():
    p = argparse.ArgumentParser(description="仿真观看训好 agent 对局")
    p.add_argument("--model", type=str, default="models/dqn_best.pt")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--n_mines", type=int, default=10)
    p.add_argument("--delay", type=float, default=0.2, help="每步动画延迟（秒）")
    p.add_argument("--no_logic", action="store_true")
    p.add_argument("--no_first_move_center", action="store_true")
    p.add_argument("--seed_offset", type=int, default=0)
    args = p.parse_args()

    play(
        model_path=args.model,
        episodes=args.episodes,
        rows=args.rows, cols=args.cols, n_mines=args.n_mines,
        delay=args.delay,
        use_logic=not args.no_logic,
        first_move_center=not args.no_first_move_center,
        seed_offset=args.seed_offset,
    )


if __name__ == "__main__":
    main()
