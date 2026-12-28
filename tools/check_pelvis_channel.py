#!/usr/bin/env python3
"""骨盆（pelvis）奖励通道健康检查（纯 CPU，不训练、不占 GPU）。

训练奖励里新加了「腕 → 对手骨盆」的接触通道，这类改动最容易出现两类问题：
  1. 槽位/索引映射错了 → 奖励恒为 0（静默为零，D1）；
  2. 注册表参数和函数签名对不上 → 启动就报错（C4）。

本脚本做三件事：
  A. 用比赛 MJCF 复算 slots 映射，确认骨盆槽位 8–11、paired 通道 4/5 能被真实 geom 匹配到；
  B. 用假张量单测 `rewards.paired_contact_forces`：躯干/骨盆通道合并、防守侧填充是否正确；
  C. 校验注册表：`sensor_cfg2` 的 body_ids、`pelvis_hit_diag` 的参数与签名、JSON 覆盖表是否漏项。
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HOLO = ROOT / "HoloMotion"
sys.path.insert(0, str(HOLO))

ASSETS = ROOT / "HoloMotion_assets" / "holoboxing"
SCENE_XML = ASSETS / "arena" / "boxing.xml"

BODY_NAMES = None  # 从任务配置导入


def check_slots() -> bool:
    import mujoco
    from holoboxing.evaluation.runtime.scene import load_scene_model
    from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES as names

    global BODY_NAMES
    BODY_NAMES = names
    model = load_scene_model(SCENE_XML)  # 和训练/评测完全相同的场景模型（含 p1_/p2_ 双机器人）
    rigid_body = model.body_weldid[model.geom_bodyid]
    geom_owner = model.geom_bodyid
    slots = np.full((model.ngeom, model.ngeom), -1, dtype=np.int32)
    head_slots = np.full((model.ngeom, model.ngeom), -1, dtype=np.int32)
    pelvis_slots = np.full((model.ngeom, model.ngeom), -1, dtype=np.int32)

    ok = True
    for role, prefix in enumerate(("p1_", "p2_")):
        other = "p2_" if role == 0 else "p1_"
        def bid(name):
            return model.body(name).id

        torso = bid(prefix + "torso_link")
        head = bid(prefix + "head_link")
        pelvis = bid(prefix + "pelvis")
        for hand, side in enumerate(("left", "right")):
            wrist = bid(other + side + "_wrist_yaw_link")
            slots[np.ix_(rigid_body == torso, rigid_body == wrist)] = role * 2 + hand
            head_slots[np.ix_(geom_owner == head, rigid_body == wrist)] = 4 + role * 2 + hand
            pelvis_slots[np.ix_(geom_owner == pelvis, rigid_body == wrist)] = 8 + role * 2 + hand

    for role, prefix in enumerate(("p1_", "p2_")):
        other = "p2_" if role == 0 else "p1_"
        pelvis = model.body(prefix + "pelvis").id
        for hand, side in enumerate(("left", "right")):
            wrist = model.body(other + side + "_wrist_yaw_link").id
            n = int((geom_owner == pelvis).sum()) * int((rigid_body == wrist).sum())
            want = 8 + role * 2 + hand
            got = set(np.unique(pelvis_slots[np.ix_(geom_owner == pelvis, rigid_body == wrist)])) - {-1}
            status = "OK" if got == {want} else "FAIL"
            ok &= status == "OK"
            print(f"  role={role} hand={hand}: 骨盆×腕 geom 对数 {n:2d} 槽位={got} 期望={{{want}}} [{status}]")

    max_slot = max(int(slots.max()), int(head_slots.max()), int(pelvis_slots.max()))
    print(f"  最大槽位 {max_slot} → paired 通道数应为 {max_slot // 2 + 1}（当前 6：躯干 0/1、头 2/3、骨盆 4/5）")
    ok &= max_slot == 11
    # 打头不应该落进骨盆通道；打骨盆不应该同时进躯干通道
    torso_set = set(np.unique(slots)) - {-1}
    pelvis_set = set(np.unique(pelvis_slots)) - {-1}
    print(f"  躯干槽位 {sorted(torso_set)}，骨盆槽位 {sorted(pelvis_set)}，交集 {sorted(torso_set & pelvis_set)}")
    ok &= not (torso_set & pelvis_set)
    return ok


def check_paired(paired_contact_forces) -> bool:
    from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES as names

    n_body = len(names)
    b, h = 2, 6
    torso = torch.zeros(b, h, 1, 2, 3)
    pelvis = torch.zeros(b, h, 1, 2, 3)
    # 手 0 打躯干（大）、手 1 打骨盆（大）
    torso[0, 0, 0, 0] = torch.tensor([300.0, 0, 0])
    pelvis[1, 0, 0, 1] = torch.tensor([400.0, 0, 0])
    sensors = {
        "contact_sensor_robot_A": SimpleNamespace(
            body_names=names, data=SimpleNamespace(net_forces_w_history=torch.zeros(b, h, n_body, 3))
        ),
        "contact_sensor_robot_B": SimpleNamespace(
            body_names=names, data=SimpleNamespace(net_forces_w_history=torch.zeros(b, h, n_body, 3))
        ),
        "contact_sensor_robot_B_torso": SimpleNamespace(
            body_names=names, data=SimpleNamespace(force_matrix_w_history=torso)
        ),
        "contact_sensor_robot_B_pelvis": SimpleNamespace(
            body_names=names, data=SimpleNamespace(force_matrix_w_history=pelvis)
        ),
    }
    env = SimpleNamespace(scene=SimpleNamespace(sensors=sensors))
    attack, defend = paired_contact_forces(env, "robot_A", "robot_B",
                                           "contact_sensor_robot_A", "contact_sensor_robot_B")
    lw = names.index("left_wrist_yaw_link")
    rw = names.index("right_wrist_yaw_link")
    ti = names.index("torso_link")
    pi = names.index("pelvis")
    ok = True
    # env0 手0 打躯干：attack 左腕应为 300；defend torso=300
    ok &= bool(torch.allclose(attack[0, 0, lw], torch.tensor([300.0, 0, 0])))
    ok &= bool(torch.isclose(defend[0, 0, ti, 2], torch.tensor(300.0)))
    # env1 手1 打骨盆：attack 右腕应为 400；defend pelvis=400，torso=0
    ok &= bool(torch.allclose(attack[1, 0, rw], torch.tensor([400.0, 0, 0])))
    ok &= bool(torch.isclose(defend[1, 0, pi, 2], torch.tensor(400.0)))
    ok &= bool(torch.isclose(defend[1, 0, ti, 2], torch.tensor(0.0)))
    print(f"  attack[0]左腕={attack[0, 0, lw].tolist()} (期望 300/0/0)")
    print(f"  attack[1]右腕={attack[1, 0, rw].tolist()} (期望 400/0/0)")
    print(f"  defend torso={defend[0, 0, ti, 2].item():.0f}/{defend[1, 0, ti, 2].item():.0f}，"
          f"pelvis={defend[0, 0, pi, 2].item():.0f}/{defend[1, 0, pi, 2].item():.0f} [OK]"
          if ok else "  FAIL")
    return ok


def check_registry(terms) -> bool:
    from holoboxing.training.tasks.combat.config.sandbag import BODY_NAMES as names

    ok = True
    by_name = {n: (w, f, d) for n, w, f, d in terms}
    # offensive：当前语义是“只打躯干”（骨盆只在防守侧计），所以这里断言仅 torso
    cfg2 = by_name["offensive_hit_reward_punch"][2]["sensor_cfg2"]
    print(f"  offensive sensor_cfg2 body_names={cfg2.body_names} body_ids={cfg2.body_ids}")
    ok &= list(cfg2.body_names) == ["torso_link"] and list(cfg2.body_ids) == [
        names.index("torso_link")
    ]
    # pelvis_hit_diag 的参数必须都在签名里
    d = by_name["pelvis_hit_diag"][2]
    sig = inspect.signature(by_name["pelvis_hit_diag"][1]).parameters
    extra = [k for k in d if k != "asset_cfg" and k not in sig]
    print(f"  pelvis_hit_diag 参数={ {k: v for k, v in d.items() if k != 'asset_cfg'} } 签名外参数={extra}")
    ok &= not extra
    # impulse / left_hand_shaping 是否覆盖 pelvis（看函数源码是否出现 "pelvis"）
    for name in ("impulse_hit_reward", "left_hand_shaping"):
        src = inspect.getsource(by_name[name][1])
        has = '"pelvis"' in src or "'pelvis'" in src or "pelvis" in src
        print(f"  {name} 源码包含 pelvis: {has}")
        ok &= has
    # referee 对齐三项必须注册且默认权重 0（不改变现有配方）
    for name in ("referee_score_reward", "referee_impulse_shaping", "referee_defense_penalty"):
        if name not in by_name:
            print(f"  {name}: 未注册 [FAIL]")
            ok = False
            continue
        w, f, d = by_name[name]
        extra = [k for k in d if k != "asset_cfg" and k not in inspect.signature(f).parameters]
        print(f"  {name}: 默认权重={w:+.3g} 参数={ {k: v for k, v in d.items() if k != 'asset_cfg'} } 签名外={extra}")
        ok &= abs(float(w)) < 1e-12 and not extra
    # defensive 注册加了 pelvis，但函数只读 body_ids[2]（torso）→ 提示
    cfg2d = by_name["defensive_hit_penalty_punch"][2]["sensor_cfg2"]
    src = inspect.getsource(by_name["defensive_hit_penalty_punch"][1])
    print(f"  defensive sensor_cfg2 body_names={cfg2d.body_names}")
    if "pelvis" in list(cfg2d.body_names) and "body_ids[2:]" not in src:
        print("  ⚠ defensive 注册加了 pelvis，但函数只读单一 body_id → pelvis 这项不会生效")
    else:
        print("  defensive 已遍历 body_ids[2:]（torso + pelvis），骨盆受击会生效")
    return ok


def check_json() -> bool:
    """半张表提示（只警告，不算失败）：新加的三个 referee 项缺了会回退到 .py 默认 0。"""
    configs = HOLO / "holoboxing" / "training" / "configs"
    for path in sorted(configs.glob("rewards-*.json")):
        data = json.loads(path.read_text())
        missing = [
            key
            for key in ("pelvis_hit_diag", "referee_score_reward",
                        "referee_impulse_shaping", "referee_defense_penalty",
                        "advance_reward", "right_hand_shaping")
            if key not in data
        ]
        if missing:
            print(f"  {path.name}: 缺 {', '.join(missing)}（会用 .py 默认，属于半张表）")
    print("  （以上仅为半张表提醒；若用全表 JSON 训练，这些缺项会静默回退）")
    return True


def check_referee_unit() -> bool:
    """裁判口径单测（假传感器，CPU）：法向冲量、5 N·s 门槛、200ms 每手冷却、防守惩罚。"""
    import torch
    from types import SimpleNamespace
    from holoboxing.training.tasks.combat.mdp import rewards as R

    class Holder:
        pass

    def make_env(fill: float):
        sensors = {}
        for defender in ("opp", "robot"):
            for part in ("torso", "head", "pelvis"):
                s = Holder()
                s.data = SimpleNamespace(
                    normal_force_w_history=torch.zeros(1, 8, 1, 2)
                )
                sensors[f"contact_sensor_{defender}_{part}"] = s
        # 对方左手打 robot（defender=robot）：300 N × 4 步 × 0.005 s = 6 N·s
        for part in ("torso", "head", "pelvis"):
            sensors[f"contact_sensor_robot_{part}"].data.normal_force_w_history[0, :4, 0, 0] = fill
        # robot 打对方（defender=opp）：同样
        for part in ("torso", "head", "pelvis"):
            sensors[f"contact_sensor_opp_{part}"].data.normal_force_w_history[0, :4, 0, 0] = fill
        return SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            scene=SimpleNamespace(sensors=sensors),
            get_opponent_id=lambda agent: "opp",
            referee_state={},
        )

    ok = True
    env = make_env(300.0)  # 冲量 = 6 N·s > 5
    imp = R._normal_impulse_per_hand(env, "opp")
    print(f"  法向冲量（300N 持续 20ms）={imp.tolist()} 期望 [[6.0, 0.0]]")
    ok &= torch.allclose(imp, torch.tensor([[6.0, 0.0]]))

    # 多相位：把 3 个子步的 400 N 放在"旧对齐窗看不到"的位置（hist[4..6]）
    # 每子步 400*0.005=2.0 N·s × 3 = 6 N·s；旧单相窗 [0:4] 看不到 → 0，4 相位 max 能看到 → 6。
    env5 = make_env(0.0)
    for part in ("torso", "head", "pelvis"):
        env5.scene.sensors[f"contact_sensor_opp_{part}"].data.normal_force_w_history[0, 4:7, 0, 0] = 400.0
    imp_mp = R._normal_impulse_per_hand(env5, "opp", phases=4)
    imp_1p = R._normal_impulse_per_hand(env5, "opp", phases=1)
    print(f"  多相位冲量 phases=4: {imp_mp.tolist()}（期望 [[6.0, 0.0]]），phases=1: {imp_1p.tolist()}（期望 [[0.0, 0.0]]）")
    ok &= torch.allclose(imp_mp, torch.tensor([[6.0, 0.0]])) and torch.allclose(imp_1p, torch.zeros(1, 2))
    env6 = make_env(0.0)
    for part in ("torso", "head", "pelvis"):
        env6.scene.sensors[f"contact_sensor_opp_{part}"].data.normal_force_w_history[0, 4:7, 0, 0] = 400.0
    v4 = R.referee_hit_reward(env6, phases=4, bonus=1.0).item()
    env7 = make_env(0.0)
    for part in ("torso", "head", "pelvis"):
        env7.scene.sensors[f"contact_sensor_opp_{part}"].data.normal_force_w_history[0, 4:7, 0, 0] = 400.0
    v1 = R.referee_hit_reward(env7, phases=1, bonus=1.0).item()
    print(f"  跨步脆拳得分 phases=4: {v4}（期望 1.0），phases=1: {v1}（期望 0.0）")
    ok &= v4 == 1.0 and v1 == 0.0

    # 冷却：t0 得 1 分；t1..t9 不得分；t10 再得 1 分（200 ms）
    seq = [R.referee_hit_reward(env, bonus=1.0).item() for _ in range(11)]
    expect = [1.0] + [0.0] * 9 + [1.0]
    print(f"  冷却序列={seq} 期望={expect}")
    ok &= seq == expect

    # 门槛：4.9 N·s 不得分
    env2 = make_env(245.0)  # 245*4*0.005 = 4.9
    v = R.referee_hit_reward(env2, bonus=1.0).item()
    print(f"  4.9 N·s 得分={v} 期望 0")
    ok &= v == 0.0

    # 防守惩罚：每 200ms -1
    env3 = make_env(300.0)
    seq = [R.referee_defense_penalty(env3, bonus=1.0).item() for _ in range(2)]
    print(f"  防守计次序列={seq} 期望 [1.0, 0.0]")
    ok &= seq == [1.0, 0.0]

    # 连续塑形：clamp(6/5, 0, 1.5) = 1.2
    env4 = make_env(300.0)
    v = R.referee_impulse_shaping(env4, bonus=1.0).item()
    print(f"  塑形值={v:.2f} 期望 1.20")
    ok &= abs(v - 1.2) < 1e-6
    print("  [OK]" if ok else "  [FAIL]")
    return ok


def main() -> int:
    from holoboxing.training.envs import mujoco_rewards as mr
    from holoboxing.training.tasks.combat.mdp import rewards

    print("A. slots 映射（比赛 MJCF 复算）")
    ok_slots = check_slots()
    print("\nB. paired_contact_forces 单测（假张量）")
    ok_pair = check_paired(rewards.paired_contact_forces)
    print("\nC. 注册表 / JSON")
    ok_reg = check_registry(mr.terms("robot_A"))
    check_json()
    print("\nD. referee 裁判口径单测（假传感器）")
    ok_ref = check_referee_unit()
    ok_all = all((ok_slots, ok_pair, ok_reg, ok_ref))
    print("\n结论:", "全部通过" if ok_all else "有失败项，见上")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
