"""DQN Agent（CUDA 加速）。

组件：
- Q 网络：小型 CNN，输入 (B, 11, H, W) → 输出 (B, H*W) 个 Q 值。
- 经验回放池：容量 50k，均匀采样。
- target 网络：每 target_sync 步硬同步。
- epsilon-greedy：1.0 → 0.05 衰减。
- TD 目标：r + gamma * max_a' Q_target(s', a')（对 mask 后的 Q 取 max）。
损失 MSE。网络与张量在 cuda 上（GPU 加速）。
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    """CNN: (B, 11, H, W) -> (B, H*W)。"""

    def __init__(self, rows: int, cols: int, in_channels: int = 11):
        super().__init__()
        self.rows = rows
        self.cols = cols
        # 3 个 Conv2d + BatchNorm，提取局部数字模式
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * rows * cols, 512),
            nn.ReLU(),
            nn.Linear(512, rows * cols),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 11, H, W) float32
        x = self.conv(x)
        return self.head(x)


class ReplayBuffer:
    """均匀经验回放池。存 (s, a, r, s', done, valid_mask')。"""

    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_valid_mask):
        self.buffer.append((state, action, reward, next_state, done, next_valid_mask))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(next_masks, dtype=bool),
        )

    def __len__(self):
        return len(self.buffer)


def state_to_torch(state: np.ndarray, device: torch.device) -> torch.Tensor:
    """(H,W,11) -> (1,11,H,W) tensor on device。"""
    # HWC -> CHW
    t = torch.from_numpy(np.ascontiguousarray(state.transpose(2, 0, 1))).unsqueeze(0)
    return t.to(device, non_blocking=True)


class DQNAgent:
    """DQN Agent：选动作 + 学习。"""

    def __init__(
        self,
        rows: int,
        cols: int,
        lr: float = 1e-4,
        gamma: float = 0.9,
        batch_size: int = 128,
        buffer_size: int = 50_000,
        target_sync_steps: int = 500,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 20_000,
        tau: float = 0.005,  # 软更新系数；>0 时用软更新替代硬同步
        device: torch.device | None = None,
    ):
        self.rows = rows
        self.cols = cols
        self.n_actions = rows * cols
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.tau = tau  # 软更新系数

        self.device = device if device is not None else get_device()
        self.policy_net = QNetwork(rows, cols).to(self.device)
        self.target_net = QNetwork(rows, cols).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        # lr 线性衰减到 1e-5，抑制后期 loss 上升
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: max(0.1, 1.0 - step / 200_000)
        )
        self.buffer = ReplayBuffer(buffer_size)
        self.steps_done = 0  # 用于 epsilon 衰减与 target 同步

    # ---------- 推理 / 选动作 ----------
    def epsilon(self) -> float:
        """当前 epsilon（线性衰减）。"""
        frac = min(1.0, self.steps_done / self.epsilon_decay_steps)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, valid_mask: np.ndarray, logic_safe=None, greedy: bool = False) -> int:
        """epsilon-greedy + mask + logic-safe。

        - valid_mask: (H,W) bool，True=合法可点
        - logic_safe: 可选 set[(r,c)]，逻辑推理出的确定安全格；非空时优先点
        - greedy: True 时纯贪心（评估/对局用），不探索
        """
        valid_flat = valid_mask.reshape(-1)
        # 若有逻辑确定 safe 格，直接从中随机选一个（确定性策略）
        if logic_safe:
            safe_actions = [r * self.cols + c for (r, c) in logic_safe if valid_flat[r * self.cols + c]]
            if safe_actions:
                return int(random.choice(safe_actions))

        eps = 0.0 if greedy else self.epsilon()
        if random.random() < eps:
            # 随机探索：只在合法动作中选
            valid_actions = np.flatnonzero(valid_flat)
            return int(np.random.choice(valid_actions))

        # 贪心：取 mask 后 Q 最大
        t = state_to_torch(state, self.device)
        q = self.policy_net(t).squeeze(0)  # (n_actions,)
        q_masked = q.clone()
        q_masked[~torch.from_numpy(valid_flat).to(self.device)] = float("-inf")
        return int(q_masked.argmax().item())

    # ---------- 学习 ----------
    def store(self, state, action, reward, next_state, done, next_valid_mask):
        self.buffer.push(state, action, reward, next_state, done, next_valid_mask)

    def learn(self) -> float | None:
        """从回放池采样一个 batch 做 TD 更新。返回 loss（无足够样本返回 None）。"""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.buffer.sample(self.batch_size)
        states_t = torch.from_numpy(states).to(self.device)            # (B,11,H,W)? 实际是 (B,H,W,11)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)          # (B,)
        rewards_t = torch.from_numpy(rewards).to(self.device)          # (B,)
        dones_t = torch.from_numpy(dones).to(self.device)              # (B,)
        next_masks_t = torch.from_numpy(next_masks).to(self.device)    # (B, n_actions)

        # HWC -> CHW
        states_t = states_t.permute(0, 3, 1, 2).contiguous()
        next_states_t = next_states_t.permute(0, 3, 1, 2).contiguous()

        # 当前 Q(s, a)
        q_sa = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)  # (B,)

        # Double DQN：用 policy_net 选动作，用 target_net 估值（减少 Q 值过高估计）
        with torch.no_grad():
            # 1) policy_net 选最优动作 a*（受 next_mask 约束）
            q_next_policy = self.policy_net(next_states_t)
            q_next_policy_masked = q_next_policy.masked_fill(~next_masks_t, float("-inf"))
            best_actions = q_next_policy_masked.argmax(dim=1, keepdim=True)  # (B,1)
            # 2) target_net 估值该动作
            q_next_target = self.target_net(next_states_t)  # (B, n_actions)
            max_q_next = q_next_target.gather(1, best_actions).squeeze(1)  # (B,)
            # 终态无后续
            target = rewards_t + self.gamma * (1.0 - dones_t) * max_q_next

        loss = F.smooth_l1_loss(q_sa, target)  # Huber loss，对发散更鲁棒
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)  # 更严格裁剪，抗发散
        self.optimizer.step()
        self.lr_scheduler.step()

        # 软更新 target（每步微调），比硬同步更稳定
        self.steps_done += 1
        if self.tau > 0:
            self.soft_update()
        elif self.steps_done % self.target_sync_steps == 0:
            self.sync_target()
        return float(loss.item())

    def soft_update(self):
        """Polyak 平均：target = tau*policy + (1-tau)*target。"""
        with torch.no_grad():
            for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
                tp.mul_(1.0 - self.tau).add_(self.tau * pp)

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ---------- 存档 / 读档 ----------
    def save(self, path: str):
        torch.save({
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.lr_scheduler.state_dict(),
            "steps_done": self.steps_done,
        }, path)

    def load(self, path: str, map_location=None):
        ckpt = torch.load(path, map_location=map_location or self.device, weights_only=False)
        self.policy_net.load_state_dict(ckpt["policy_state"])
        self.target_net.load_state_dict(ckpt["target_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            self.lr_scheduler.load_state_dict(ckpt["scheduler_state"])
        self.steps_done = ckpt["steps_done"]
