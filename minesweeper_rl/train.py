"""训练主循环：DQN + 逻辑推理辅助。

每步：选动作（epsilon-greedy + mask + logic-safe）→ step → 存回放 → 学习。
日志：每 log_every episode 打印胜率/平均奖励/epsilon，写 csv + tensorboard。
周期性存 checkpoint，存最优（按评估胜率）。

用法：
    python -m minesweeper_rl.train --episodes 30000
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch

from . import logic
from .dqn import DQNAgent, get_device
from .env import MinesweeperEnv


def evaluate(agent: DQNAgent, env: MinesweeperEnv, n_episodes: int = 100, use_logic: bool = True, first_move_center: bool = True) -> float:
    """评估当前策略胜率（greedy + logic-safe/mine，无探索）。

    与训练循环一致：逻辑推理出的雷格会被临时插旗 mask 掉，
    避免贪心策略踩到逻辑已知的雷。
    """
    rows, cols = env.rows, env.cols
    wins = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        done = False
        # 与训练一致的首点策略
        if first_move_center:
            center = (rows // 2) * cols + (cols // 2)
            obs, r, term, trunc, _ = env.step(center)
            done = term or trunc
            if term and r == 1.0:
                wins += 1
                continue
        while not done:
            mask = env.get_action_mask()
            logic_safe = None
            if use_logic:
                res = logic.infer(env.revealed, env.flagged, env.numbers)
                logic_safe = res.safe_cells if res.safe_cells else None
                if res.mine_cells:
                    for (mr, mc) in res.mine_cells:
                        env._flagged[mr, mc] = True
                    mask = env.get_action_mask()
            a = agent.select_action(obs, mask, logic_safe=logic_safe, greedy=True)
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            if term and r == 1.0:
                wins += 1
    return wins / n_episodes


def train(
    episodes: int = 30_000,
    rows: int = 9,
    cols: int = 9,
    n_mines: int = 10,
    lr: float = 1e-4,
    gamma: float = 0.9,  # 配合 reward clipping，0.9 足够且稳定
    batch_size: int = 128,
    buffer_size: int = 50_000,
    target_sync_steps: int = 500,
    first_move_center: bool = True,  # 固定首点中心，信息量最大、稳定早期训练
    log_every: int = 500,
    eval_every: int = 1000,
    eval_episodes: int = 100,
    use_logic: bool = True,
    out_dir: str = "models",
    log_dir: str = "logs",
    seed: int = 42,
):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    device = get_device()
    print(f"[train] device = {device}")
    print(f"[train] 棋盘 {rows}x{cols}, 雷数 {n_mines}, episodes={episodes}, use_logic={use_logic}")

    env = MinesweeperEnv(rows=rows, cols=cols, n_mines=n_mines)
    agent = DQNAgent(
        rows, cols,
        lr=lr, gamma=gamma, batch_size=batch_size, buffer_size=buffer_size,
        target_sync_steps=target_sync_steps,
        device=device,
    )

    # TensorBoard
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=log_dir)

    # CSV 日志
    csv_path = os.path.join(log_dir, "train_log.csv")
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["episode", "win_rate_recent", "avg_reward_recent", "epsilon", "loss_avg", "eval_win_rate"])

    np.random.seed(seed)
    import random as _random
    _random.seed(seed)
    torch.manual_seed(seed)

    rewards_recent = deque(maxlen=log_every)
    wins_recent = deque(maxlen=log_every)
    losses_recent = deque(maxlen=log_every)
    best_eval_winrate = -1.0
    start_time = time.time()
    global_step = 0

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=np.random.randint(0, 2**31 - 1))
        ep_reward = 0.0
        done = False
        # 固定首点中心：信息量最大，稳定早期训练，避免 agent 浪费探索在首点选择上
        if first_move_center:
            center = (rows // 2) * cols + (cols // 2)
            obs, r, term, trunc, _ = env.step(center)
            ep_reward += r
            done = term or trunc
        while not done:
            mask = env.get_action_mask()
            if not mask.any():
                break
            # 逻辑推理：safe 直接点；mine 作为额外 mask（避免踩已知雷）
            logic_safe = None
            extra_forbid = None
            if use_logic:
                res = logic.infer(env.revealed, env.flagged, env.numbers)
                logic_safe = res.safe_cells if res.safe_cells else None
                if res.mine_cells:
                    # 把逻辑雷 mask 掉（临时插旗）
                    for (mr, mc) in res.mine_cells:
                        env._flagged[mr, mc] = True
                    mask = env.get_action_mask()
                    extra_forbid = res.mine_cells

            a = agent.select_action(obs, mask, logic_safe=logic_safe, greedy=False)
            next_obs, r, term, trunc, _ = env.step(a)
            next_mask = env.get_action_mask()
            done = term or trunc
            # reward clipping：截断到 [-1,1]，从源头限制 Q 值范围，防止发散
            r = max(-1.0, min(1.0, r))
            agent.store(obs, a, r, next_obs, done, next_mask.reshape(-1))

            loss = agent.learn()
            if loss is not None:
                losses_recent.append(loss)

            obs = next_obs
            ep_reward += r
            global_step += 1

        rewards_recent.append(ep_reward)
        wins_recent.append(1.0 if (term and r == 1.0) else 0.0)

        # 周期日志
        if ep % log_every == 0:
            wr = float(np.mean(wins_recent))
            ar = float(np.mean(rewards_recent))
            eps = agent.epsilon()
            loss_avg = float(np.mean(losses_recent)) if losses_recent else 0.0
            elapsed = time.time() - start_time
            sps = global_step / max(1e-6, elapsed)
            print(f"ep {ep:>6d} | win {wr*100:5.1f}% | avgR {ar:+.3f} | eps {eps:.3f} | loss {loss_avg:.4f} | {sps:.0f} step/s")
            csv_writer.writerow([ep, f"{wr:.4f}", f"{ar:.4f}", f"{eps:.4f}", f"{loss_avg:.4f}", ""])
            csv_file.flush()
            writer.add_scalar("train/win_rate_recent", wr, ep)
            writer.add_scalar("train/avg_reward_recent", ar, ep)
            writer.add_scalar("train/epsilon", eps, ep)
            writer.add_scalar("train/loss_avg", loss_avg, ep)

        # 周期评估 + 存档
        if ep % eval_every == 0 or ep == episodes:
            eval_wr = evaluate(agent, env, n_episodes=eval_episodes, use_logic=use_logic, first_move_center=first_move_center)
            print(f"  [eval] episode {ep}: 评估胜率 = {eval_wr*100:.1f}%")
            csv_writer.writerow([ep, "", "", "", "", f"{eval_wr:.4f}"])
            csv_file.flush()
            writer.add_scalar("eval/win_rate", eval_wr, ep)

            # 存周期 checkpoint
            ckpt_path = os.path.join(out_dir, f"dqn_ep{ep:06d}.pt")
            agent.save(ckpt_path)
            # 存最优
            if eval_wr > best_eval_winrate:
                best_eval_winrate = eval_wr
                best_path = os.path.join(out_dir, "dqn_best.pt")
                agent.save(best_path)
                print(f"  [eval] 新最优 {eval_wr*100:.1f}% -> {best_path}")

    csv_file.close()
    writer.close()
    print(f"[train] 完成。最优评估胜率 = {best_eval_winrate*100:.1f}%")
    print(f"[train] 最优模型: {os.path.join(out_dir, 'dqn_best.pt')}")
    return best_eval_winrate


def main():
    p = argparse.ArgumentParser(description="训练 DQN 玩扫雷")
    p.add_argument("--episodes", type=int, default=30_000)
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--n_mines", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--buffer_size", type=int, default=50_000)
    p.add_argument("--target_sync_steps", type=int, default=500)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_episodes", type=int, default=100)
    p.add_argument("--no_logic", action="store_true", help="禁用逻辑推理辅助")
    p.add_argument("--no_first_move_center", action="store_true", help="禁用固定首点中心")
    p.add_argument("--out_dir", type=str, default="models")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train(
        episodes=args.episodes,
        rows=args.rows, cols=args.cols, n_mines=args.n_mines,
        lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
        buffer_size=args.buffer_size, target_sync_steps=args.target_sync_steps,
        log_every=args.log_every, eval_every=args.eval_every, eval_episodes=args.eval_episodes,
        use_logic=not args.no_logic,
        first_move_center=not args.no_first_move_center,
        out_dir=args.out_dir, log_dir=args.log_dir, seed=args.seed,
    )


if __name__ == "__main__":
    main()
