#!/usr/bin/env python3
"""flank_reward / stall_penalty 的离线单测（不需要 GPU、不建 env）。

覆盖 2026-11-18 评审提出的 4 点：
  1. 原点/朝向：默认（torso 原点 + pelvis 朝向）与旧实现逐位一致；
     origin_body_name="pelvis" 在正常姿态下与 torso 原点的差 < 0.01。
  2. 距离：默认硬门限 1.5 与旧一致；edge_m>0 时软过渡，且 1.2 m 处不白付。
  3. 角度：正前 0 / 侧 0.5 / 正背 1.0；angle_cap=0.6 时背身封顶 0.6。
  4. 退化：对手趴地（前向近竖直）/ 骨盆过低时不给分。
另外验证 stall_penalty 优先读 referee 命中（慢压也算命中，不误罚）。

用法: .venv-holoboxing/bin/python tools/check_flank_stall.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "HoloMotion"))

from holoboxing.training.tasks.combat.mdp import rewards  # noqa: E402


def quat_from_yaw(yaw):
    q = torch.zeros(4)
    q[0] = math.cos(yaw / 2)
    q[3] = math.sin(yaw / 2)
    return q


class Agent:
    def __init__(self, pos, yaw, num_envs, torso_offset=(0.0, 0.0, 0.044)):
        self.data = SimpleNamespace(
            root_pos_w=pos.clone(),
            root_quat_w=quat_from_yaw(yaw).repeat(num_envs, 1),
        )
        self.body_names = ["pelvis", "torso_link", "head_link"]
        self.data.body_pos_w = pos[:, None, :].repeat(1, 3, 1)
        self._torso = torso_offset
        self._pos = pos

    def apply(self, pos):
        self._pos = pos
        self.data.root_pos_w = pos.clone()


class FakeEnv:
    """最小 env：scene 里两个 agent，互为对手。"""

    def __init__(self, ego_pos, opp_pos, opp_yaw=0.0, torso_offset=(0.0, 0.0, 0.044)):
        self.num_envs = ego_pos.shape[0]
        self.device = ego_pos.device
        self.scene = {
            "robot": Agent(ego_pos, 0.0, self.num_envs),
            "opponent": Agent(opp_pos, opp_yaw, self.num_envs, torso_offset),
        }
        self.set_opp(opp_pos, opp_yaw)

    def get_opponent(self, name):
        return self.scene["opponent" if name == "robot" else "robot"]

    def get_opponent_id(self, name):
        return "opponent"

    def set_opp(self, pos, yaw=0.0):
        opp = self.scene["opponent"]
        opp.data.root_pos_w = pos.clone()
        opp.data.root_quat_w = quat_from_yaw(yaw).repeat(self.num_envs, 1)
        opp.data.body_pos_w = pos[:, None, :].repeat(1, 3, 1)
        opp.data.body_pos_w[:, 1, 2] += 0.044

    def set_opp_lean_forward(self, feet_pos, forward_m, torso_z=0.044):
        """对手前倾：骨盆在 feet_pos，躯干原点按前倾几何放在 +forward_m。"""
        opp = self.scene["opponent"]
        opp.data.root_pos_w = feet_pos.clone()
        opp.data.body_pos_w = feet_pos[:, None, :].repeat(1, 3, 1)
        opp.data.body_pos_w[:, 1, 0] += forward_m
        opp.data.body_pos_w[:, 1, 2] += torso_z


CFG = dict(asset_cfg=SimpleNamespace(name="robot"))


def legacy_flank(env, min_dist=0.4, max_dist=1.5, bonus=1.0):
    """2026-11-17 原实现（照抄，用于逐位对比）。"""
    ego = env.scene["robot"]
    opp = env.get_opponent("robot")
    ego_pos = ego.data.root_pos_w
    opp_quat = opp.data.root_quat_w
    opp_pos = opp.data.body_pos_w[:, 1]
    fwd = torch.zeros_like(ego_pos)
    fwd[..., 0] = 1.0
    # 与 mujoco quat_apply 等价：用 torch 的公式
    w, x, y, z = opp_quat.unbind(-1)
    opp_forward = torch.stack(
        [
            (1 - 2 * (y * y + z * z)) * fwd[:, 0],
            2 * (x * y + w * z) * fwd[:, 0],
            2 * (x * z - w * y) * fwd[:, 0],
        ],
        -1,
    )
    to_ego = ego_pos - opp_pos
    to_ego[..., 2] = 0.0
    of2 = opp_forward.clone()
    of2[..., 2] = 0.0
    cos = torch.sum(
        torch.nn.functional.normalize(of2, dim=-1)
        * torch.nn.functional.normalize(to_ego, dim=-1),
        -1,
    )
    ang = (1.0 - cos) * 0.5
    dist = torch.norm((ego_pos - opp_pos)[..., :2], dim=-1)
    gate = ((dist >= min_dist) & (dist <= max_dist)).float()
    return ang * gate * bonus


failures = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        failures.append(name)


def main():
    print("A. 几何：正前 / 侧 / 正背")
    pos = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    env = FakeEnv(pos.clone(), torch.zeros(3, 3) + torch.tensor([0.0, 0.0, 0.8]))
    # 三个 env：ego 在对手正前 0.85 / 正侧 0.85 / 正后 0.85
    ego = torch.tensor(
        [[0.85, 0.0, 0.8], [0.0, 0.85, 0.8], [-0.85, 0.0, 0.8]]
    )
    env.scene["robot"].data.root_pos_w = ego
    for d in (0.0, 1.0):
        pass
    # 把 torso 原点放在骨盆原点上，隔离原点效应
    env.set_opp(torch.tensor([[0.0, 0.0, 0.8]] * 3))
    r = rewards.flank_reward(env, **CFG)
    check("正前=0", abs(float(r[0])) < 1e-6, f"{float(r[0]):.4f}")
    check("侧身=0.5", abs(float(r[1]) - 0.5) < 1e-5, f"{float(r[1]):.4f}")
    check("正背=1.0", abs(float(r[2]) - 1.0) < 1e-5, f"{float(r[2]):.4f}")

    print("B. 旧实现逐位一致（默认参数）")
    r_old = legacy_flank(env)
    check("diff < 1e-6", float((r - r_old).abs().max()) < 1e-6,
          f"max={float((r - r_old).abs().max()):.2e}")

    print("C. 原点一致性：torso 原点 vs pelvis 原点")
    env.set_opp_lean_forward(torch.tensor([[0.0, 0.0, 0.8]] * 3), forward_m=0.0)
    r_t = rewards.flank_reward(env, **CFG)
    r_p = rewards.flank_reward(env, origin_body_name="pelvis", **CFG)
    check("站直时两者一致", float((r_t - r_p).abs().max()) < 1e-5,
          f"max={float((r_t - r_p).abs().max()):.2e}")
    # 模拟最坏情况：torso 原点前移 0.34 m（评审假设，实际 FK 做不到）
    env.set_opp_lean_forward(torch.tensor([[0.0, 0.0, 0.8]] * 3), forward_m=0.34)
    r_t = rewards.flank_reward(env, **CFG)
    r_p = rewards.flank_reward(env, origin_body_name="pelvis", **CFG)
    check("极端 0.34m 前移：正前 env 仍不判反（奖励不涨）",
          float(r_t[0]) < 1e-6 and float(r_p[0]) < 1e-6,
          f"torso={float(r_t[0]):.3f} pelvis={float(r_p[0]):.3f}")

    print("D. 距离门控 / 软过渡")
    env2 = FakeEnv(
        torch.tensor([[1.3, 0.0, 0.8], [1.45, 0.0, 0.8], [1.6, 0.0, 0.8]]),
        torch.tensor([[0.0, 0.0, 0.8]] * 3),
        opp_yaw=0.0,
    )
    # ego 在对手侧向 1.3/1.45/1.6 m
    env2.scene["robot"].data.root_pos_w = torch.tensor(
        [[0.0, 1.3, 0.8], [0.0, 1.45, 0.8], [0.0, 1.6, 0.8]]
    )
    old = rewards.flank_reward(env2, **CFG)
    check("旧门限：1.3/1.45 给分，1.6 不给",
          float(old[0]) > 0.4 and float(old[1]) > 0.4 and float(old[2]) == 0.0,
          f"{[round(float(x), 3) for x in old]}")
    new = rewards.flank_reward(env2, max_dist=1.0, edge_m=0.2, **CFG)
    check("max_dist=1.0+edge=0.2：1.3m 及更远全为 0",
          float(new.max()) == 0.0, f"{[round(float(x), 3) for x in new]}")
    env3 = FakeEnv(
        torch.tensor([[0.0, 0.0, 0.8]] * 3), torch.tensor([[0.0, 0.0, 0.8]] * 3)
    )
    env3.scene["robot"].data.root_pos_w = torch.tensor(
        [[0.0, 0.8, 0.8], [0.0, 1.0, 0.8], [0.0, 1.2, 0.8]]
    )
    soft = rewards.flank_reward(env3, max_dist=1.0, edge_m=0.2, **CFG)
    check("软过渡：0.8→满额、1.0→约 50%、1.2→0",
          abs(float(soft[0]) - 0.5) < 0.02
          and abs(float(soft[1]) - 0.25) < 0.02
          and float(soft[2]) < 1e-6,
          f"{[round(float(x), 3) for x in soft]}")

    print("E. 角度封顶")
    env4 = FakeEnv(torch.tensor([[-0.85, 0.0, 0.8]]), torch.tensor([[0.0, 0.0, 0.8]]))
    capped = rewards.flank_reward(env4, angle_cap=0.6, **CFG)
    check("正背身封顶 0.6", abs(float(capped[0]) - 0.6) < 1e-5, f"{float(capped[0]):.3f}")

    print("F. 退化门控（倒地 / 前向竖直）")
    # 对手趴地：骨盆很低、X 轴竖直 → 2D 前向≈0
    env5 = FakeEnv(torch.tensor([[0.85, 0.0, 0.8]]), torch.tensor([[0.0, 0.0, 0.15]]))
    q = torch.tensor([[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]])
    env5.scene["opponent"].data.root_quat_w = q
    env5.scene["opponent"].data.body_pos_w[:, 1] = env5.scene["opponent"].data.root_pos_w
    base = rewards.flank_reward(env5, **CFG)
    check("退化前向：旧实现白送约 0.5", abs(float(base[0]) - 0.5) < 0.05,
          f"{float(base[0]):.3f}")
    gated = rewards.flank_reward(env5, min_forward_2d=0.2, **CFG)
    check("min_forward_2d 门控后=0", float(gated[0]) == 0.0, f"{float(gated[0]):.3f}")
    env5.scene["opponent"].data.root_quat_w = quat_from_yaw(0.0).repeat(1, 1)
    hp = rewards.flank_reward(env5, min_opp_pelvis_z=0.45, **CFG)
    check("min_opp_pelvis_z 门控后=0", float(hp[0]) == 0.0, f"{float(hp[0]):.3f}")

    print("G. stall_penalty 用 referee 命中口径")
    env6 = FakeEnv(torch.tensor([[0.0, 0.0, 0.8]]), torch.tensor([[0.8, 0.0, 0.8]]))
    env6.referee_state = {"robot": {"hit": torch.zeros(1)}}
    env6.punch_state = {"robot": {"hit": torch.zeros(1)}}  # 旧口径：拳速不够=没命中
    stall_cfg = dict(asset_cfg=CFG["asset_cfg"], interval_s=0.1, amount=10.0, dt=0.02)
    out = []
    for step in range(20):
        # 慢压：referee 每步都算命中；旧 hit 一直 0
        env6.referee_state["robot"]["hit"] = torch.ones(1)
        out.append(float(rewards.stall_penalty(env6, **stall_cfg)[0]))
    check("referee 命中时慢压不误罚", all(v == 0.0 for v in out), f"sum={sum(out):.1f}")
    env6.referee_state["robot"]["hit"] = torch.zeros(1)
    env6.punch_state["robot"]["hit"] = torch.zeros(1)
    out = []
    for step in range(20):
        out.append(float(rewards.stall_penalty(env6, **stall_cfg)[0]))
    check("真僵持会被罚", any(v < 0.0 for v in out), f"sum={sum(out):.1f}")

    print()
    if failures:
        print(f"FAILED {len(failures)}: {failures}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())