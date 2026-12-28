"""最小可运行的拳击奖励：只保留"打中"和"出拳形态"两件事。

对照 rewards.py 的 30 项，这里只有 2 项，目的不是好用，而是把
"能跑通 + 有可学信号 + 不能靠贴住刷分"这三件事压到最短。

契约（和 mujoco_rewards.terms 完全一致）：
  - 每项签名 fn(env, **params) -> [num_envs] 的 tensor
  - 环境按 weight * fn(...) * 0.02 求和，weight 的量纲是"每秒"
  - 稀疏事件每次只给 1，所以 weight 要放到几十~几百；dense 塑形才用 0.x

接入方式（两处改动）：
  1. mujoco_env.py 第 601 行：把 terms 的来源换成 mindemon.terms
     from holoboxing.training.tasks.combat.mdp.mindemon import (
         reset_min_state, terms,
     )
  2. mujoco_env.py 第 509 行 reset_punch_state(self, ids) 旁边加一行：
     reset_min_state(self, ids)
不接这两处也能单独调用函数做打印验证。
"""

from __future__ import annotations

import torch
from holoboxing.training.envs.entities import SceneEntityCfg

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")


def _state(env, agent: str) -> dict:
    """跨步状态。必须挂在 env 上，函数是无状态调用。"""
    if not hasattr(env, "min_state"):
        env.min_state = {}
    if agent not in env.min_state:
        shape, device = (env.num_envs, 2), env.device
        env.min_state[agent] = {
            # 出拳状态机：0 = 待启动，1 = 拳已出、等收回
            "phase": torch.zeros(shape, device=device, dtype=torch.long),
            "steps": torch.zeros(shape, device=device, dtype=torch.long),
            "max_pos": torch.zeros(shape, device=device),
            # 命中上升沿检测
            "prev_hit": torch.zeros(env.num_envs, device=device, dtype=torch.bool),
        }
    return env.min_state[agent]


def reset_min_state(env, env_ids) -> None:
    """回合重置。不接这个钩子，上一回合打到一半的拳会漏到下一回合。"""
    for state in getattr(env, "min_state", {}).values():
        for value in state.values():
            value[env_ids] = 0


def hit_event(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """我方手腕打到对手躯干，每次命中给 1。

    只给上升沿：否则手贴在对手身上不动就能每步白拿分。
    注意传感器语义是反的——"我打中对手"要读对手身上的传感器。
    """
    ego = asset_cfg.name
    opponent = env.get_opponent_id(ego)
    force = env.scene.sensors[f"contact_sensor_{opponent}_torso"].data.force_matrix_w
    if force.shape[1:] != (1, 2, 3):
        raise ValueError(f"Expected wrist-to-torso forces, got {tuple(force.shape[1:])}")
    # [B, 1, 2, 3] -> 两只手三轴力的模长
    magnitude = force[:, 0].sum(dim=1).norm(dim=-1)

    state = _state(env, ego)
    hit = magnitude > threshold
    event = (hit & ~state["prev_hit"]).float()
    state["prev_hit"] = hit
    return event


def punch_event(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_start_thresh: float = 0.75,
    retract_ratio: float = 0.3,
    max_steps: int = 40,
) -> torch.Tensor:
    """一只手的"捅出去又收回来"算一拳，完成瞬间给 1。

    信号是手腕相对躯干的速度在"躯干->手腕"方向上的投影：
    正 = 出拳，负 = 收回。收回速度要达到本次最大出拳速度的 30%，
    否则慢慢把手垂下来也能刷分。
    """
    agent = env.scene[asset_cfg.name]
    torso_idx = agent.body_names.index("torso_link")
    torso_pos = agent.data.body_pos_w[:, torso_idx, :3]
    torso_vel = agent.data.body_vel_w[:, torso_idx, :3]

    state = _state(env, asset_cfg.name)
    phase, steps, max_pos = state["phase"], state["steps"], state["max_pos"]
    total = torch.zeros(env.num_envs, device=env.device)

    for hand_idx, name in enumerate(HANDS):
        body_idx = agent.body_names.index(name)
        vec_xy = (agent.data.body_pos_w[:, body_idx, :2] - torso_pos[:, :2])
        direction = vec_xy / (vec_xy.norm(dim=-1, keepdim=True) + 1e-6)
        rel_vel_xy = agent.data.body_vel_w[:, body_idx, :2] - torso_vel[:, :2]
        radial_vel = (rel_vel_xy * direction).sum(dim=-1)

        hand_phase, hand_steps, hand_max = (
            phase[:, hand_idx],
            steps[:, hand_idx],
            max_pos[:, hand_idx],
        )

        start = (hand_phase == 0) & (radial_vel > v_start_thresh)
        hand_phase[start] = 1
        hand_steps[start] = 0
        hand_max[start] = radial_vel[start]

        active = hand_phase == 1
        hand_steps[active] += 1
        hand_max[active] = torch.maximum(hand_max[active], radial_vel[active])

        success = (
            active
            & (radial_vel < 0.0)
            & (-radial_vel >= retract_ratio * hand_max)
            & (hand_steps <= max_steps)
        )
        total += success.float()

        # 成功或超时都复位，允许一回合内重复触发
        done = success | (active & (hand_steps > max_steps))
        hand_phase[done] = 0
        hand_steps[done] = 0
        hand_max[done] = 0.0

    return total


def terms(agent: str):
    """和 mujoco_rewards.terms 同构的列表；顺序即求值顺序。"""
    own = SceneEntityCfg(agent)
    return [
        # 每次有效命中 ≈ +2.0 总回报（1 * 100 * 0.02）
        ("hit_event", 100.0, hit_event, dict(asset_cfg=own, threshold=1.0)),
        # 每次完整出拳 ≈ +0.4，约等于 1/5 次命中
        ("punch_event", 20.0, punch_event, dict(asset_cfg=own)),
    ]
