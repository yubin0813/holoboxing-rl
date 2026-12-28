from __future__ import annotations
from typing import List

import torch
from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.mdp.geometry import (
    matrix,
    quat_apply_wxyz as quat_apply,
    quat_conjugate_wxyz,
)


def quat_apply_inverse(q, v):
    return quat_apply(quat_conjugate_wxyz(q), v)


def _contact_body_names(sensor):
    # Body ordering is fixed for the lifetime of each sensor.
    names = getattr(sensor, "_holoboxing_body_names", None)
    if names is None:
        names = tuple(sensor.body_names)
        sensor._holoboxing_body_names = names
    return names


def paired_contact_forces(env, attacker, defender, attacker_sensor, defender_sensor):
    """Use named wrist filters, never coincident unrelated net contacts.

    躯干与骨盆两个通道并行：同一记手只能打到其中一个部位，所以按手的冲量取较大者，
    防守侧则分别记到对应身体（torso_link / pelvis）。
    """
    sensors = env.scene.sensors

    def _channel(suffix):
        data = sensors.get(f"contact_sensor_{defender}_{suffix}")
        history = getattr(getattr(data, "data", None), "force_matrix_w_history", None)
        if history is None:
            return None
        force = history[:, :, 0]
        return force if force.shape[2:] == (2, 3) else None

    torso = _channel("torso")
    if torso is None:
        raise ValueError("Expected paired wrist-to-torso force history")
    pelvis = _channel("pelvis")
    if pelvis is not None:
        # 每只手取两个通道里冲量更大的那份（打躯干和打骨盆不会同时发生）
        torso_norm = torso.norm(dim=-1, keepdim=True)
        pelvis_norm = pelvis.norm(dim=-1, keepdim=True)
        force = torch.where(torso_norm >= pelvis_norm, torso, pelvis)
    else:
        force = torso

    attack_sensor, defend_sensor = (
        sensors[attacker_sensor],
        sensors[defender_sensor],
    )
    attack = torch.zeros_like(attack_sensor.data.net_forces_w_history)
    defend = torch.zeros_like(defend_sensor.data.net_forces_w_history)
    for i, name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link")):
        attack[:, :, _contact_body_names(attack_sensor).index(name)] = force[:, :, i]
    defend[:, :, _contact_body_names(defend_sensor).index("torso_link"), 2] = (
        torso.norm(dim=-1).sum(dim=-1)
    )
    if pelvis is not None:
        defend[:, :, _contact_body_names(defend_sensor).index("pelvis"), 2] = (
            pelvis.norm(dim=-1).sum(dim=-1)
        )
    return attack, defend


def reset_punch_state(env, env_ids):
    for state in getattr(env, "punch_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # terminate_reward 的"上一帧是否倒地"也要跟着回合重置
    for state in getattr(env, "terminate_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # 裁判口径奖励的每手 200ms 冷却状态
    for state in getattr(env, "referee_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # stall_penalty 在旧 punch 通道缺失时的计时器
    for state in getattr(env, "stall_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # comeback_charge_reward 的累计官方分数（cum_ego/cum_opp）必须每回合清零
    for state in getattr(env, "comeback_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # getup_reward 的上一帧姿态/起身触发状态必须每回合清零
    for state in getattr(env, "getup_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # kneel_reward 的上一帧势能必须每回合清零
    for state in getattr(env, "kneel_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # rise_reward 的上一帧势能/起身触发状态必须每回合清零
    for state in getattr(env, "rise_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # trip_impact_reward 的上升沿/冷却状态
    for state in getattr(env, "trip_state", {}).values():
        for value in state.values():
            value[env_ids] = 0
    # opponent_ko_bonus 的发放标记/最近触碰步（last_touch 必须回到"很久以前"）
    for state in getattr(env, "ko_state", {}).values():
        state["given"][env_ids] = 0
        state["last_touch"][env_ids] = -1e9
    # opponent_low_bonus 的发放标记/最近触碰步
    for state in getattr(env, "low_state", {}).values():
        state["given"][env_ids] = 0
        state["last_touch"][env_ids] = -1e9


# ---------------------------------------------------------------------------
# 裁判口径对齐（2026-11-16）
# 官方计分：只看 20ms 窗口内的**法向冲量标量和**（不含摩擦），每手 ≥5 N·s = +1 分，
# 同手冷却 200ms，得分后消耗该手冲量；**没有速度门控**。
# 以下三项与官方同口径，替代旧 impulse/offensive/defensive 的“合力矢量 + 速度门控”实现。
# ---------------------------------------------------------------------------
def _normal_impulse_per_hand(
    env,
    defender_name,
    window_steps: int = 4,
    substep_dt: float = 0.005,
    phases: int = 4,
):
    """返回“对方手打到 defender”的 20ms 法向冲量 [B, 2]（两列=对方左/右手）。

    读 defender 的 torso/head/pelvis 三个法向通道，按手取最大（头焊在躯干上，同一击会同时
    出现在两个通道，取 max 避免重复计）。法向标量和 = 裁判 `normal_impulse_ns` 口径。

    官方按 200 Hz 逐物理步滚动检查 20 ms 窗；训练每控制步只能看一次，所以对窗口起点
    取 `phases` 个相位（默认 4，覆盖 4 个子步的全部相位）后取 max——否则横跨控制步边界的
    15 ms 脆拳会被劈成两个 <5 N·s 的半窗，官方得分而训练不给钱。
    """
    impulse = None
    for part in ("torso", "head", "pelvis"):
        sensor = env.scene.sensors.get(f"contact_sensor_{defender_name}_{part}")
        if sensor is None:
            continue
        history = getattr(
            getattr(sensor, "data", None), "normal_force_w_history", None
        )
        if history is None or history.dim() != 4 or history.shape[2:] != (1, 2):
            continue
        if history.shape[1] < window_steps + phases - 1:
            # 历史不够长时退化为单相（旧行为），避免越界
            windows = history[:, :window_steps, 0].sum(dim=1).unsqueeze(0)
        else:
            windows = torch.stack(
                [
                    history[:, o : o + window_steps, 0].sum(dim=1)
                    for o in range(int(phases))
                ],
                dim=0,
            )
        part_impulse = windows.max(dim=0).values * substep_dt
        impulse = part_impulse if impulse is None else torch.maximum(
            impulse, part_impulse
        )
    return impulse


def _referee_state(env, agent):
    """每手冷却状态（放在 env.referee_state，由 reset_punch_state 清零）。"""
    states = getattr(env, "referee_state", None)
    if states is None:
        env.referee_state = {}
        states = env.referee_state
    if agent not in states:
        states[agent] = {
            "atk_cool": torch.zeros(env.num_envs, 2, device=env.device),
            "def_cool": torch.zeros(env.num_envs, 2, device=env.device),
            # 每手命中标记（裁判口径，无速度门控）：供 combo/alternating 读取，
            # 由 referee_hit_reward 每步写入；reset_punch_state 会清零。
            "l_hit": torch.zeros(env.num_envs, device=env.device),
            "r_hit": torch.zeros(env.num_envs, device=env.device),
            "hit": torch.zeros(env.num_envs, device=env.device),
        }
    return states[agent]


def _get_per_hand_hits(env, ego):
    """每手命中标记 [B]：优先裁判口径（无速度门控），fallback 到 punch_state。

    返回 (l_hit, r_hit)；两者都拿不到时返回 (None, None)。
    combo/alternating 不再依赖 offensive_hit_reward_punch 写入的带 1.0 m/s
    速度门控的 punch_state 命中——慢压流的有效命中拳速常 <1.0 m/s 会被门控
    过滤，导致战术项恒为零。
    """
    ref = getattr(env, "referee_state", {}).get(ego)
    if ref is not None and "l_hit" in ref and "r_hit" in ref:
        return ref["l_hit"], ref["r_hit"]
    ps = getattr(env, "punch_state", {}).get(ego)
    if ps is not None and "l_hit" in ps and "r_hit" in ps:
        return ps["l_hit"], ps["r_hit"]
    return None, None


def _referee_score_events(impulse, cool, threshold_ns, cooldown_s, dt):
    """每手：冲量≥门槛且冷却结束 → 记 1 分，并把该手冷却重置为 cooldown_s。

    先递减再判 ready，保证"得分后再过 200ms"精确落在 10 个控制步之后（50 Hz）。
    """
    cool = torch.clamp(cool - float(dt), min=0.0)
    # float32 下 0.2-10*0.02 会残留 ~3e-8，所以用半个步长做容差
    ready = cool <= 0.5 * float(dt)
    score = (impulse >= float(threshold_ns)) & ready
    cool = torch.where(score, torch.full_like(cool, float(cooldown_s)), cool)
    return score.float(), cool


def referee_hit_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 5.0,
    cooldown_s: float = 0.2,
    dt: float = 0.02,
    phases: int = 4,
    bonus: float = 1.0,
) -> torch.Tensor:
    """官方口径的得分奖励：每手法向冲量 ≥5 N·s、且该手距上次得分 ≥200ms → +1（两只手同帧可各得 1）。

    与旧实现的关键差别：**法向标量和（不含摩擦）**、**无速度门控**、**每手 200ms 冷却**。
    持续顶压会像官方一样每 200ms 稳定得分；快速穿透不会在同一接触段被连续多次付费。
    """
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    state = _referee_state(env, ego)
    impulse = _normal_impulse_per_hand(env, opponent_name, phases=phases)
    if impulse is None:
        # 传感器缺失时也要清零命中标记，防止 combo/alternating 读到上一回合残留
        state["l_hit"] = torch.zeros(env.num_envs, device=env.device)
        state["r_hit"] = torch.zeros(env.num_envs, device=env.device)
        state["hit"] = torch.zeros(env.num_envs, device=env.device)
        return torch.zeros(env.num_envs, device=env.device)
    score, state["atk_cool"] = _referee_score_events(
        impulse, state["atk_cool"], threshold_ns, cooldown_s, dt
    )
    # 每手命中标记（裁判口径，无速度门控）：供 combo/alternating 读取。
    # 替代 offensive_hit_reward_punch 写入的带 1.0 m/s 速度门控的 punch_state 命中。
    state["l_hit"] = score[:, 0]
    state["r_hit"] = score[:, 1]
    # 给 stall_penalty 用：官方口径下本控制步是否有有效命中（慢压也算）
    state["hit"] = score.any(dim=1).float()
    return score.sum(dim=1) * bonus


def referee_impulse_shaping(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 5.0,
    max_ratio: float = 1.5,
    phases: int = 4,
    bonus: float = 1.0,
) -> torch.Tensor:
    """连续塑形：法向冲量 / 门槛（clamp 到 max_ratio），**无速度门控**、按手取最大。

    只给梯度，不替代计分（计分由 referee_hit_reward 负责）。
    """
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    impulse = _normal_impulse_per_hand(env, opponent_name, phases=phases)
    if impulse is None:
        return torch.zeros(env.num_envs, device=env.device)
    shaped = torch.clamp(impulse / float(threshold_ns), 0.0, float(max_ratio))
    return shaped.max(dim=1).values * bonus


def referee_defense_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 5.0,
    cooldown_s: float = 0.2,
    dt: float = 0.02,
    phases: int = 4,
    bonus: float = 1.0,
) -> torch.Tensor:
    """防守侧同口径：对手每手有效得分（法向冲量≥5、200ms 冷却）→ 返回 +1/次。

    注意：和其他 penalty 一样返回**正值次数**，注册权重必须为负（如 −300）才会变成惩罚。
    读的是我方传感器（别人打我），所以“慢压拿分”在训练里同样会被惩罚。
    """
    ego = asset_cfg.name
    impulse = _normal_impulse_per_hand(env, ego, phases=phases)
    if impulse is None:
        return torch.zeros(env.num_envs, device=env.device)
    state = _referee_state(env, ego)
    taken, state["def_cool"] = _referee_score_events(
        impulse, state["def_cool"], threshold_ns, cooldown_s, dt
    )
    return taken.sum(dim=1) * bonus


def custom_action_rate_l2(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    action_manager = (
        env.action_managers[asset_cfg.name]
        if hasattr(env, "action_managers")
        else env.action_manager
    )
    return torch.sum(
        torch.square(action_manager.action - action_manager.prev_action), dim=1
    )


def stand_still_reward(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalty on XY-plane motion of the torso link (stand still)."""
    ego_agent = env.scene[asset_cfg.name]
    torso_idx = ego_agent.body_names.index("torso_link")
    lin_vel = ego_agent.data.body_vel_w[:, torso_idx][..., :3]
    vel_xy = lin_vel[..., :2]
    speed_sq = torch.sum(torch.square(vel_xy), dim=-1)
    # Negative reward proportional to squared speed in XY plane
    return -speed_sq


def offensive_hit_reward_punch(
    env,
    sensor_cfg1: SceneEntityCfg,
    sensor_cfg2: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
    vel_threshold: float = 1.0,
    relative_by_ego: bool = True,
) -> (
    torch.Tensor
):  # The relative-velocity threshold can be lower because base velocity is subtracted.
    """
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    net_contact_forces_ego, net_contact_forces_opponent = paired_contact_forces(
        env,
        asset_cfg.name,
        env.get_opponent_id(asset_cfg.name),
        sensor_cfg1.name,
        sensor_cfg2.name,
    )

    # --- 1. Get key link indices. ---
    # Confirm the names against your robot model; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]

    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]

    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the ego torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - ego_torso_vel
    r_rel_vel = r_wrist_vel - ego_torso_vel

    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Get positions for all target body parts. ---
    # Use sensor_cfg2.body_names to get positions for all target body parts.
    # sensor_cfg2.body_names contains: ["right_hip_roll_link", "left_hip_roll_link", "torso_link", "pelvis"].
    opp_target_positions = []
    for body_name in sensor_cfg2.body_names:
        if body_name in opponent_agent.body_names:
            target_idx = opponent_agent.body_names.index(body_name)
            opp_target_positions.append(
                opponent_agent.data.body_pos_w[:, target_idx, :3]
            )

    if len(opp_target_positions) == 0:
        # Fallback: use torso if no target body parts were found.
        opp_target_positions = [opp_torso_pos]

    # Stack all target body-part positions: [num_targets, Batch, 3].
    opp_target_positions_tensor = torch.stack(
        opp_target_positions, dim=0
    )  # [num_targets, B, 3]

    # --- 5. Compute attack direction and effective speed for each target body part. ---
    # Compute direction vectors from each wrist to each target body part.
    # l_wrist_pos: [B, 3], opp_target_positions_tensor: [num_targets, B, 3]
    l_dir_vecs = opp_target_positions_tensor - l_wrist_pos.unsqueeze(
        0
    )  # [num_targets, B, 3]
    r_dir_vecs = opp_target_positions_tensor - r_wrist_pos.unsqueeze(
        0
    )  # [num_targets, B, 3]

    # Normalize direction vectors.
    l_dir_norms = l_dir_vecs / (
        torch.norm(l_dir_vecs, dim=-1, keepdim=True) + 1e-6
    )  # [num_targets, B, 3]
    r_dir_norms = r_dir_vecs / (
        torch.norm(r_dir_vecs, dim=-1, keepdim=True) + 1e-6
    )  # [num_targets, B, 3]

    # Compute effective attack speed for each target body part.
    # l_rel_vel: [B, 3], l_dir_norms: [num_targets, B, 3]
    l_effective_speeds = torch.sum(
        l_rel_vel.unsqueeze(0) * l_dir_norms, dim=-1
    )  # [num_targets, B]
    r_effective_speeds = torch.sum(
        r_rel_vel.unsqueeze(0) * r_dir_norms, dim=-1
    )  # [num_targets, B]

    l_op_effective_speeds = torch.sum(
        l_oprel_vel.unsqueeze(0) * l_dir_norms, dim=-1
    )  # [num_targets, B]
    r_op_effective_speeds = torch.sum(
        r_oprel_vel.unsqueeze(0) * r_dir_norms, dim=-1
    )  # [num_targets, B]

    # --- 6. Contact check. ---
    # Check each target body part separately for hits.
    # sensor_cfg2.body_ids should contain these body-part indices in the same order as body_names.
    is_opp_body_hit_list = []
    for body_id in sensor_cfg2.body_ids:
        is_hit = (
            torch.max(
                torch.norm(net_contact_forces_opponent[:, :, body_id], dim=-1),
                dim=1,
            )[0]
            > threshold
        )
        is_opp_body_hit_list.append(is_hit)

    # Convert the list to a tensor: [num_targets, B].
    is_opp_body_hit_tensor = torch.stack(
        is_opp_body_hit_list, dim=0
    )  # [num_targets, B]

    # Check whether own fists receive force.
    # sensor_cfg1.body_ids[0] = left_wrist, sensor_cfg1.body_ids[1] = right_wrist
    if len(sensor_cfg1.body_ids) >= 2:
        is_ego_lwrist_hit = (
            torch.max(
                torch.norm(
                    net_contact_forces_ego[:, :, sensor_cfg1.body_ids[0]],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > threshold
        )
        is_ego_rwrist_hit = (
            torch.max(
                torch.norm(
                    net_contact_forces_ego[:, :, sensor_cfg1.body_ids[1]],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > threshold
        )
    else:
        # Fallback if body_ids structure is different
        is_ego_lwrist_hit = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        is_ego_rwrist_hit = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )

    # --- 7. Perform the combined check separately for each target body part. ---
    # For each target body part, check: target hit, fist receives force, and effective speed toward the target is sufficient.
    # l_effective_speeds: [num_targets, B]
    # is_opp_body_hit_tensor: [num_targets, B]
    # is_ego_lwrist_hit: [B]
    # is_ego_rwrist_hit: [B]

    if relative_by_ego:
        # Check whether the left hand effectively hits each target body part.
        # l_effective_speeds[i]: [B] - effective speed from the left hand to target body part i.
        # is_opp_body_hit_tensor[i]: [B] - whether target body part i is hit.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor  # [num_targets, B] - whether each body part is hit.
            & is_ego_lwrist_hit.unsqueeze(
                0
            )  # [1, B] -> [num_targets, B] - whether the left hand receives force.
            & (
                l_effective_speeds > vel_threshold
            )  # [num_targets, B] - whether effective speed to each body part is sufficient.
        )  # [num_targets, B]

        # Check whether the right hand effectively hits each target body part.
        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor  # [num_targets, B]
            & is_ego_rwrist_hit.unsqueeze(0)  # [1, B] -> [num_targets, B]
            & (r_effective_speeds > vel_threshold)  # [num_targets, B]
        )  # [num_targets, B]
    else:
        # Use opponent-relative speed.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor
            & is_ego_lwrist_hit.unsqueeze(0)
            & (l_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]

        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor
            & is_ego_rwrist_hit.unsqueeze(0)
            & (r_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]

    # Score if any target body part is effectively hit by either hand.
    # First OR per body part across hands, then OR across all body parts.
    is_l_valid_hit = is_l_valid_hit_per_target.any(
        dim=0
    )  # [B] - whether the left hand effectively hits any body part.
    is_r_valid_hit = is_r_valid_hit_per_target.any(
        dim=0
    )  # [B] - whether the right hand effectively hits any body part.
    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")
    # 供 stall_penalty / hand_bias 使用。
    # 注意：complete_punch_reward 排在后面才创建 phase/steps 等状态，
    # 这里绝不能主动建空字典，否则那项会 KeyError: 'phase'。
    _state = getattr(env, "punch_state", {}).get(asset_cfg.name)
    if _state is not None:
        _state["hit"] = total_hit
        _state["l_hit"] = is_l_valid_hit      # 供 hand_bias_reward 使用
        _state["r_hit"] = is_r_valid_hit
    return total_hit


def defensive_hit_penalty_punch(
    env,
    sensor_cfg1: SceneEntityCfg,
    sensor_cfg2: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
    vel_threshold: float = 1.0,
    relative_by_ego: bool = True,
) -> (
    torch.Tensor
):  # The relative-velocity threshold can be lower because base velocity is subtracted.
    """
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    net_contact_forces_opponent, net_contact_forces_ego = paired_contact_forces(
        env,
        env.get_opponent_id(asset_cfg.name),
        asset_cfg.name,
        sensor_cfg1.name,
        sensor_cfg2.name,
    )

    # --- 1. Get key link indices. ---
    # Confirm the names against your robot model; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    l_wrist_pos = opponent_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = opponent_agent.data.body_vel_w[:, l_wrist_idx, :3]

    r_wrist_pos = opponent_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = opponent_agent.data.body_vel_w[:, r_wrist_idx, :3]

    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]

    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the opponent torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - opp_torso_vel
    r_rel_vel = r_wrist_vel - opp_torso_vel

    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Compute attack direction from fist to ego torso. ---
    l_dir_vec = ego_torso_pos - l_wrist_pos
    r_dir_vec = ego_torso_pos - r_wrist_pos

    # Normalize direction vectors.
    l_dir_norm = l_dir_vec / (torch.norm(l_dir_vec, dim=-1, keepdim=True) + 1e-6)
    r_dir_norm = r_dir_vec / (torch.norm(r_dir_vec, dim=-1, keepdim=True) + 1e-6)
    # --- 5. Compute effective attack velocity by projection. ---
    # The dot product is large only when relative velocity points toward the opponent.
    # dim: [Batch]
    l_effective_speed = torch.sum(l_rel_vel * l_dir_norm, dim=-1)
    r_effective_speed = torch.sum(r_rel_vel * r_dir_norm, dim=-1)

    l_op_effective_speed = torch.sum(l_oprel_vel * l_dir_norm, dim=-1)
    r_op_effective_speed = torch.sum(r_oprel_vel * r_dir_norm, dim=-1)

    # --- 6. Contact check. ---
    # 防守部位遍历 body_ids[2:]（torso_link + pelvis），任一被打中都算挨打。
    # 原来写死 body_ids[2]，导致加了骨盆通道也永远不会被计入。
    defended_ids = list(sensor_cfg2.body_ids[2:]) or [sensor_cfg2.body_ids[2]]
    is_ego_torso_hit = torch.stack(
        [
            torch.max(
                torch.norm(net_contact_forces_ego[:, :, body_id], dim=-1),
                dim=1,
            )[0]
            > threshold
            for body_id in defended_ids
        ],
        dim=0,
    ).any(dim=0)
    is_opp_rwrist_hit = (
        torch.max(
            torch.norm(
                net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[3]],
                dim=-1,
            ),
            dim=1,
        )[0]
        > threshold
    )
    is_opp_lwrist_hit = (
        torch.max(
            torch.norm(
                net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[2]],
                dim=-1,
            ),
            dim=1,
        )[0]
        > threshold
    )
    # --- 7. Combined check. ---
    # Criterion: ego is hit and the hand has explosive relative velocity toward ego.
    if relative_by_ego:
        is_l_valid_hit = (
            is_ego_torso_hit & is_opp_lwrist_hit & (l_effective_speed > vel_threshold)
        )
        is_r_valid_hit = (
            is_ego_torso_hit & is_opp_rwrist_hit & (r_effective_speed > vel_threshold)
        )
    else:
        is_l_valid_hit = (
            is_ego_torso_hit
            & is_opp_lwrist_hit
            & (l_op_effective_speed > vel_threshold)
        )
        is_r_valid_hit = (
            is_ego_torso_hit
            & is_opp_rwrist_hit
            & (r_op_effective_speed > vel_threshold)
        )

    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # 供 score_diff_reward 使用：对手打中我。
    # 同样只在 punch_state 已建好时写入，避免 complete_punch_reward 的 KeyError。
    _state = getattr(env, "punch_state", {}).get(asset_cfg.name)
    if _state is not None:
        _state["hit_taken"] = total_hit

    return total_hit


def balance_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    upright_threshold: float = 0.7,
    with_angular: bool = False,
    is_ego: bool = True,
) -> torch.Tensor:
    """Balance reward for staying upright and stable."""
    if is_ego:
        ego_agent = env.scene[asset_cfg.name]
    else:
        ego_agent = env.get_opponent(asset_cfg.name)

    # Torso uprightness: dot product between the z axis and gravity direction.
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_quat = ego_agent.data.body_quat_w[:, torso_idx]
    up_vector = torch.tensor([0, 0, 1], dtype=torch.float, device=env.device).repeat(
        torso_quat.shape[0], 1
    )

    # Extract orientation from the quaternion.
    torso_up = quat_apply(torso_quat, up_vector)
    uprightness = torso_up[:, 2]  # z component.

    # Upright reward.
    upright_reward = torch.where(
        uprightness > upright_threshold,
        uprightness,
        torch.zeros_like(uprightness),
    )

    # Stability reward; smaller angular velocity is better.
    torso_ang_vel = ego_agent.data.body_ang_vel_w[:, torso_idx]
    if with_angular:
        angular_vel_norm = torch.norm(torso_ang_vel, dim=-1)
        stability_reward = torch.exp(-angular_vel_norm)
        return upright_reward + stability_reward
    else:
        return upright_reward


def opponent_tilt_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_upright: float = 1.0,
    min_upright: float = 0.3,
) -> torch.Tensor:
    """奖励对手躯干倾斜（翻转力矩的效果）。

    物理逻辑：击打对手上半身 → 产生翻转力矩 → 对手躯干倾斜 → uprightness 降低。
    此 reward 直接奖励"对手倾斜"，而不是"击中对手"或"推倒对手"——
    平移冲量只推对手后退（uprightness 几乎不变），翻转力矩才让他倾斜。

    Args:
        env: 训练环境。
        asset_cfg: ego 角色配置（用于 get_opponent）。
        max_upright: uprightness 高于此值 = 对手直立 = 无奖励。默认 1.0。
        min_upright: uprightness 低于此值 = 对手接近倒地 = 封顶。默认 0.3。

    Returns:
        [B] 张量，每步对手倾斜程度的 reward。范围 [0, 1]。
    """
    opp_agent = env.get_opponent(asset_cfg.name)

    torso_idx = opp_agent.body_names.index("torso_link")
    torso_quat = opp_agent.data.body_quat_w[:, torso_idx]

    up_vector = torch.tensor(
        [0, 0, 1], dtype=torch.float, device=env.device
    ).repeat(torso_quat.shape[0], 1)

    torso_up = quat_apply(torso_quat, up_vector)
    uprightness = torso_up[:, 2]  # z 分量 = 倾斜度

    # 奖励 = 1 - uprightness（倾斜越大，uprightness 越小，奖励越大）
    # 在 min~max 区间内线性映射
    tilt = torch.clamp(max_upright - uprightness, min=0.0, max=max_upright - min_upright)
    reward = tilt / (max_upright - min_upright)
    return reward


def comeback_charge_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    trigger_s: float = 7.0,
    score_gap: float = 8.0,
    target_body_name: str = "torso_link",
    charge_vel_ref: float = 1.5,
    fall_center_m: float = 0.55,
    fall_temp_m: float = 0.10,
    lean_ref: float = 0.5,
    still_sigma: float = 0.5,
    charge_weight: float = 1.0,
    fall_weight: float = 2.0,
    lean_weight: float = 1.0,
    still_weight: float = 0.5,
) -> torch.Tensor:
    """保底战术：末段大比分落后时，俯身冲撞把对手压倒。

    时间硬门 + 分差软加权：
      - 剩余时间 <= trigger_s（默认末 7 秒）时，开窗口；
      - 窗口内，分差 weight = max(0, 落后分 - score_gap + 1)。
        默认 score_gap=8：落后 8 分权重 1.0（起步），9 分 2.0，12 分 5.0，
        每多输 1 分保底强度 +1。窗口外恒 0，正常出拳不受影响。

    触发后奖励四部分（窗口外恒为 0，因此正常出拳阶段完全不受影响）：
      - 朝对手高速冲锋：root xy 速度在"指向对手"方向上的投影，
        到 charge_vel_ref 封顶，归一化 [0, 1]；
      - 对方摔倒：对方躯干世界 z 越低奖励越高，sigmoid 软门
        （floor + fall_center_m 为中心，fall_temp_m 为温度），范围 [0, 1]；
      - 身体前倾：躯干局部前向轴（+x）变换到世界后的 z 分量，越向下（俯身冲）
        奖励越高，到 lean_ref 封顶，范围 [0, 1]；
      - 双手不动：左右手腕线速度模长越小奖励越高，高斯塑形
        exp(-v²/still_sigma²)，范围 [0, 1]——保底时放弃出拳，把动量留给身体冲撞。

    姿态目标：身体前倾、双手贴住不动，靠身体速度+重量把对方压倒。四项只在
    触发窗口内加权叠加，窗口外恒 0，不会干扰正常拳击战术。

    累计分数来源：env.referee_state[ego/opp]["hit"]，由 referee_hit_reward
    每步写入（裁判口径：法向冲量≥5 N·s、200ms 冷却、无速度门控），
    与官方评估计分完全同口径。cum_ego/cum_opp 每 episode 在 reset_punch_state
    清零。注册顺序上本项须排在 referee_score_reward 之后，才能读到当步 hit。

    Args:
        trigger_s: 触发的剩余时间阈值（秒）。
        score_gap: 触发的落后分差阈值。
        target_body_name: 冲锋/摔倒检测瞄准的对方 link。
        charge_vel_ref: 冲锋速度参考值（m/s），到此封顶。
        fall_center_m: 对方摔倒软门中心 = floor + fall_center_m（米）。
        fall_temp_m: 摔倒软门温度（米，越小越像硬阈值）。
        lean_ref: 躯干前向轴世界 z 分量向下到此值（米）封顶，对应约 asin(lean_ref) 倾角。
        still_sigma: 双手静止高斯的速度宽度（m/s）。
        charge_weight / fall_weight / lean_weight / still_weight:
            四部分在 raw 输出里的相对权重。

    Returns:
        [B] 张量，未触发的 env 为 0；触发时范围 [0, sum(四个 weight)]。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    # ---- 1. 累计双方官方分数（裁判口径，每步 +hit） ----
    opp_name = env.get_opponent_id(ego)
    ref_ego = getattr(env, "referee_state", {}).get(ego)
    ref_opp = getattr(env, "referee_state", {}).get(opp_name)
    cb = getattr(env, "comeback_state", None)
    if cb is None:
        env.comeback_state = {}
        cb = env.comeback_state
    if ego not in cb:
        cb[ego] = {
            "cum_ego": torch.zeros(num_envs, device=device),
            "cum_opp": torch.zeros(num_envs, device=device),
        }
    st = cb[ego]
    if ref_ego is not None and "hit" in ref_ego:
        st["cum_ego"] = st["cum_ego"] + ref_ego["hit"].float()
    if ref_opp is not None and "hit" in ref_opp:
        # 对手侧的 referee_hit 在下一 agent 回合才写本步值，这里读到的是
        # 上一步的 hit；对 60 秒 10 分差量级可忽略。
        st["cum_opp"] = st["cum_opp"] + ref_opp["hit"].float()

    # ---- 2. 触发门控：末段硬门 + 分差软加权 ----
    remaining_s = (env.max_episode_length - env.episode_length_buf).float() * env.step_dt
    time_gate = remaining_s <= float(trigger_s)
    # 分差加权：落后 score_gap 分起步(系数 1.0)，每多输 1 分系数 +1，无上限
    score_diff = st["cum_opp"] - st["cum_ego"]           # [B], 我方落后多少分
    score_mult = (score_diff - float(score_gap) + 1.0).clamp(min=0.0)
    mask = time_gate.float() * score_mult                # 时间硬门 + 分差软加权
    if not bool(mask.any()):
        return zero

    # ---- 3. 朝对手高速冲锋 ----
    ego_agent = env.scene[ego]
    opp_agent = env.get_opponent(ego)
    opp_idx = opp_agent.body_names.index(target_body_name)
    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    opp_pos = opp_agent.data.body_pos_w[:, opp_idx]
    delta = (opp_pos[..., :2] - ego_root_pos[..., :2])
    tar_dir = torch.nn.functional.normalize(delta, dim=-1, eps=1e-6)
    forward_speed = torch.sum(ego_root_vel[..., :2] * tar_dir, dim=-1)
    reward_charge = torch.clamp(forward_speed / float(charge_vel_ref), 0.0, 1.0)

    # ---- 4. 对方摔倒（躯干世界 z 软门） ----
    opp_z = opp_agent.data.body_pos_w[:, opp_idx, 2]
    floor = env.physics.floor_height
    center = floor + float(fall_center_m)
    reward_fall = torch.sigmoid((center - opp_z) / float(fall_temp_m))

    # ---- 5. 身体前倾：躯干局部前向轴（+x）世界 z 分量向下为正 ----
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_quat = ego_agent.data.body_quat_w[:, torso_idx]
    fwd_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(num_envs, 3)
    fwd_world = quat_apply(torso_quat, fwd_axis)
    # 直立时前向水平（z≈0）；前倾时前向向下（z<0）。取 -z 归一化到 [0,1]。
    reward_lean = torch.clamp(-fwd_world[:, 2] / float(lean_ref), 0.0, 1.0)

    # ---- 6. 双手不动：左右手腕线速度越小越好（保底时放弃出拳） ----
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    l_wrist_vel = torch.norm(ego_agent.data.body_lin_vel_w[:, l_wrist_idx], dim=-1)
    r_wrist_vel = torch.norm(ego_agent.data.body_lin_vel_w[:, r_wrist_idx], dim=-1)
    wrist_vel = torch.maximum(l_wrist_vel, r_wrist_vel)
    reward_still = torch.exp(-torch.square(wrist_vel) / float(still_sigma) ** 2)

    raw = (
        float(charge_weight) * reward_charge
        + float(fall_weight) * reward_fall
        + float(lean_weight) * reward_lean
        + float(still_weight) * reward_still
    )
    return raw * mask


def distance_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_dist: float = 1.5,
    max_dist: float = 2.0,
    scale: float = 0.075,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)
    torso_index = ego_agent.body_names.index("torso_link")
    ego_agent_torso_pos = ego_agent.data.body_pos_w[:, torso_index : torso_index + 1]
    opponent_agent_torso_pos = opponent_agent.data.body_pos_w[
        :, torso_index : torso_index + 1
    ]
    error = torch.sum(
        torch.square(ego_agent_torso_pos - opponent_agent_torso_pos), dim=-1
    )
    distance = torch.sqrt(error[..., :2])
    midpoint = (min_dist + max_dist) / 2.0
    sigmoid_input = (distance - midpoint) / scale
    reward = -torch.sigmoid(sigmoid_input)
    return reward.mean(-1)

    # return torch.clamp(projected_vel, max=2.0) NOTE fast vel towards opponent is not always good


def energy_saving_penalty(
    env,
    joint_names: List[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_threshold: float = 0.7,
    std: float = 0.15,
) -> torch.Tensor:
    """Energy-saving penalty that encourages efficient energy use."""
    ego_agent = env.scene[asset_cfg.name]

    joint_acceleration = ego_agent.data.joint_acc[
        :, [ego_agent.joint_names.index(name) for name in joint_names]
    ]

    opp_agent = env.get_opponent(asset_cfg.name)

    ego_torso_idx = ego_agent.body_names.index("torso_link")
    opp_torso_idx = opp_agent.body_names.index("torso_link")
    distance_vec = (
        ego_agent.data.body_pos_w[:, ego_torso_idx]
        - opp_agent.data.body_pos_w[:, opp_torso_idx]
    )
    distance_vec[:, 2] = 0.0  # ignore z axis
    distance = torch.norm(distance_vec, dim=-1)  # N
    # import pdb; pdb.set_trace()
    k_distance = 1 - torch.exp(
        -((distance - distance_threshold).clip(min=0.0)) / (std**2)
    )
    return torch.sum(torch.square(joint_acceleration), dim=-1) * k_distance


# 1208: SMPL OLYMPIC REWARDS:
def facing_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    sigma: float = 0.5,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_quat = ego_agent.data.root_quat_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_3d = opponent_target_pos - ego_root_pos
    tar_dir_3d[:, 2] = 0.0
    tar_dir_3d = torch.nn.functional.normalize(tar_dir_3d, dim=-1)
    tar_dir_local = quat_apply_inverse(ego_root_quat, tar_dir_3d)
    rew = torch.exp(-(1 - tar_dir_local[:, 0]) / sigma)
    return rew


def vel_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    sigma: float = 0.25,
    tar_speed: float = 1.0,
) -> torch.Tensor:
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_2d = opponent_target_pos[..., :2] - ego_root_pos[..., :2]
    tar_dir_2d = torch.nn.functional.normalize(tar_dir_2d, dim=-1)

    tar_dir_speed = torch.sum(ego_root_vel[..., :2] * tar_dir_2d, dim=-1)

    # 本地改动：原来 rew[tar_dir_speed <= 0] = 0 会硬置零，
    # 静止/后退时奖励和梯度都是 0，策略永远学不会"开始往前走"。
    # 改成对负速度截断到 0，保留连续梯度。
    forward_speed = torch.clamp_min(tar_dir_speed, min=0.0)
    target_vel_err = torch.clamp_min(tar_speed - forward_speed, min=0.0)
    rew = torch.exp(-torch.square(target_vel_err) / sigma)
    return rew


def approach_speed_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    far_dist: float = 1.5,
    close_dist: float = 0.5,
    far_speed: float = 1.2,
    close_speed: float = 0.3,
    sigma: float = 0.30,
) -> torch.Tensor:
    """距离自适应的前进速度奖励：远了猛冲，近了自然慢。

    动机：vel_reward / advance_reward 都用固定 tar_speed（0.8 m/s），不管双方多远多近。
    离 2 米远还给 0.8，策略就慢悠悠蹭；贴脸 0.5 米还给 0.8，冲过头反而被 counter。

    本项的 tar_speed 随距离线性插值：
        dist ≥ far_dist  → tar_speed = far_speed（猛冲）
        dist ≤ close_dist → tar_speed = close_speed（让给出拳节奏）
        中间区间线性过渡。

    奖励形状同 vel_reward：exp(-(Δv)² / sigma)，离目标速度越远分越低。
    后退或不动都拿低分，鼓励"该冲时冲、该慢时慢"的节奏感。

    Output range: [0, 1.0]
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    opp_idx = opponent_agent.body_names.index(target_body_name)
    opp_pos = opponent_agent.data.body_pos_w[:, opp_idx]

    delta = opp_pos[..., :2] - ego_root_pos[..., :2]
    dist = torch.norm(delta, dim=-1)

    # 距离归一化 [0, 1] → 线性插值到 target_speed
    dist_range = far_dist - close_dist + 1e-6
    norm = torch.clamp((dist - close_dist) / dist_range, 0.0, 1.0)
    tar_speed = close_speed + (far_speed - close_speed) * norm

    # 朝对手方向的投影速度
    tar_dir = torch.nn.functional.normalize(delta, dim=-1)
    forward_speed = torch.sum(ego_root_vel[..., :2] * tar_dir, dim=-1)

    err = tar_speed - torch.clamp_min(forward_speed, 0.0)
    rew = torch.exp(-torch.square(err) / sigma)
    return rew


def advance_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    tar_speed: float = 0.8,
    max_dist: float = 1.3,
    bonus: float = 1.0,
) -> torch.Tensor:
    """前压奖励：朝对手方向接近速度的线性 ramp（0 速度=0，tar_speed=满档）。

    动机：vel_reward 是 exp(-(tar-v)^2/sigma)，v=0 时值≈0.003、梯度≈0.03/（m/s），
    "从静止开始往前走"几乎没有拉力，而后退/不动还拿同一个基线值。本项让低速段就有最大梯度，
    并在 max_dist 外不给（防止远距离无脑追人刷前进）。
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)
    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    tgt_idx = opponent_agent.body_names.index(target_body_name)
    tgt_pos = opponent_agent.data.body_pos_w[:, tgt_idx]
    delta = tgt_pos[..., :2] - ego_root_pos[..., :2]
    dist = torch.norm(delta, dim=-1)
    dir2d = delta / (dist.unsqueeze(-1) + 1e-6)
    speed = torch.sum(ego_root_vel[..., :2] * dir2d, dim=-1)
    ratio = torch.clamp(speed / float(tar_speed), 0.0, 1.0)
    in_range = (dist <= float(max_dist)).float()
    return ratio * in_range * bonus


def strike_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg_ego: SceneEntityCfg = SceneEntityCfg("contact_sensor"),
    sensor_cfg_opponent: SceneEntityCfg = SceneEntityCfg("contact_sensor_opponent"),
    target_body_weights: list[float] = [1.0],
) -> torch.Tensor:
    ego = asset_cfg.name
    opponent = env.get_opponent_id(ego)
    forces = []
    for agent in (ego, opponent):
        force = env.scene.sensors[f"contact_sensor_{agent}_torso"].data.force_matrix_w
        if force.shape[1:] != (1, 2, 3):
            raise ValueError("Expected two filtered wrist-to-torso forces")
        forces.append(force[:, 0].sum(dim=1).norm(dim=-1))
    if len(target_body_weights) != 1:
        raise ValueError("The paired strike target is the torso")
    return (forces[1] - forces[0]) * target_body_weights[0]


def hit_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hit_body_names: list[str] = [
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    ],
    target_body_names: list[str] = ["torso_link"],
    sigma: float = 1.0,
) -> torch.Tensor:
    """
    hand-target-dis
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [
        opponent_agent.body_names.index(name) for name in target_body_names
    ]
    ego_wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids]  # [B, 2, 3]
    opponent_target_pos = opponent_agent.data.body_pos_w[
        :, target_body_ids
    ]  # [B, T, 3]

    hit_dist = ego_wrist_pos.unsqueeze(2) - opponent_target_pos.unsqueeze(
        1
    )  # [B, 2, T, 3]
    hit_dist = torch.norm(hit_dist, dim=-1).reshape(hit_dist.shape[0], -1)  # [B, 2*T]
    rew = torch.exp(-torch.mean(hit_dist, dim=-1) / sigma)
    return rew


def active_hit_shaping_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hit_body_names: list[str] = [
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    ],
    target_body_names: list[str] = ["torso_link"],
    sigma: float = 1.0,
    vel_threshold: float = 0.8,
    gate_temperature: float = 10.0,
) -> torch.Tensor:
    """Distance shaping gated by *self* punching speed towards the opponent.

    Motivation:
    In self-play, if the opponent actively approaches, a pure distance-based reward can
    become "free reward" for the learner even without taking meaningful actions. This
    function prevents that by requiring the agent's wrists to move towards the opponent
    target(s) with sufficient relative speed (w.r.t. the agent torso).

    Returns:
        reward: [B] in [0, 1] approximately.
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]  # [B, 3]

    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [
        opponent_agent.body_names.index(name) for name in target_body_names
    ]

    wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids, :3]  # [B, H, 3]
    wrist_vel = (
        ego_agent.data.body_vel_w[:, ego_body_ids, :3] - ego_torso_vel[:, None, :]
    )

    targets_pos = opponent_agent.data.body_pos_w[:, target_body_ids, :3]  # [B, T, 3]

    # Vector from wrist -> target
    diff = targets_pos.unsqueeze(1) - wrist_pos.unsqueeze(2)  # [B, H, T, 3]
    dist = torch.norm(diff, dim=-1)  # [B, H, T]
    min_dist = torch.min(dist, dim=-1)[0]  # [B, H]

    dir_norm = diff / (torch.norm(diff, dim=-1, keepdim=True) + 1e-6)  # [B, H, T, 3]
    # Project wrist relative velocity onto directions towards targets
    proj_speed = torch.sum(wrist_vel.unsqueeze(2) * dir_norm, dim=-1)  # [B, H, T]
    best_proj_speed = torch.max(proj_speed, dim=-1)[0]  # [B, H]

    # Smooth gate: ~0 when speed below threshold, ~1 when above.
    gate = torch.sigmoid((best_proj_speed - vel_threshold) * gate_temperature)  # [B, H]

    # Distance shaping (per hand), gated by active punching motion.
    hand_reward = torch.exp(-min_dist / sigma) * gate  # [B, H]
    return hand_reward.mean(dim=-1)


def terminate_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    minimum_height: float = 0.4,
    opponent_bonus_scale: float = 1.0,
) -> torch.Tensor:
    """摔倒惩罚：只在"刚刚倒下"的那一步扣一次（上升沿），不再每步扣。

    原来只要 root_z < 0.4 就每步 ±1，而回合要等官方 3 秒确认才结束，
    等于一次摔倒连续扣 150 步 -> 1000 x 0.02 x 150 = 3000 分，
    是命中一次（3 分）的 1000 倍；把对手弄倒也是 +3000。
    结果最优策略变成"别动 + 推倒对方"，而不是打拳。

    改成上升沿后：摔一次 -20，约等于 7 拳，比例回到可训练区间。
    """
    ego = asset_cfg.name
    ego_agent = env.scene[ego]
    opponent_agent = env.get_opponent(ego)
    device, num_envs = env.device, env.num_envs

    ego_down = (ego_agent.data.root_pos_w[:, 2] < minimum_height).float()
    opp_down = (opponent_agent.data.root_pos_w[:, 2] < minimum_height).float()

    state = getattr(env, "terminate_state", None)
    if state is None or ego not in state:
        if state is None:
            env.terminate_state = {}
        env.terminate_state[ego] = {
            "ego_down": ego_down,
            "opp_down": opp_down,
        }
        return torch.zeros(num_envs, device=device)

    prev = env.terminate_state[ego]
    ego_new = (ego_down > 0.5) & (prev["ego_down"] < 0.5)
    opp_new = (opp_down > 0.5) & (prev["opp_down"] < 0.5)
    prev["ego_down"] = ego_down
    prev["opp_down"] = opp_down
    # opponent_bonus_scale=0.5 时，自己摔的惩罚翻倍而"把对手弄倒"的奖金不变：
    # 只加稳定性压力，不重新打开"推倒对手赚钱"的口子。
    return opp_new.float() * opponent_bonus_scale - ego_new.float()


def recover_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.5,
    recover_bonus: float = 50.0,
    ko_penalty: float = -30.0,
    window_s: float = 3.0,
) -> torch.Tensor:
    """防 KO 恢复奖励：倒下后 3 秒内站起来 → +50；超时被 KO → -30。

    背景：官方 KO 有 3 秒确认窗口（ko_confirmation_s=3.0）。
    躯干低于 threshold 开始计时，3 秒内高度回升到阈值以上就不算 KO。
    本 reward 鼓励策略"倒了就爬起来"，训练对抗外部蹲姿对手的韧性。

    和 terminate_reward 的区别：
    - terminate_reward 在"刚刚倒下"那步扣一次 -20（上升沿）
    - recover_reward 是正反馈：爬起来 +50，没爬起来被 KO 再 -30
    - 两者不冲突，叠加后倒一次总共扣 ~50（比单次命中 3 分重 17 倍）

    参数 scale 已乘入 recover_bonus / ko_penalty（配置文件里直接填绝对值）。
    """
    ego = asset_cfg.name
    ego_agent = env.scene[ego]
    device, num_envs = env.device, env.num_envs

    ego_z = ego_agent.data.root_pos_w[:, 2]
    # threshold 已由 mujoco_rewards wrapper 加上 floor_height，
    # 这里直接和 ego_z 比较即可（与 terminate_reward 一致）
    below = (ego_z < threshold).float()

    state_attr = "recover_state"
    state = getattr(env, state_attr, None)
    if state is None or ego not in state:
        if state is None:
            env.recover_state = {}
        env.recover_state[ego] = {
            "prev_below": below,
            "fall_start": torch.full_like(below, -1.0),
        }
        return torch.zeros(num_envs, device=device)

    prev = env.recover_state[ego]
    common_step = env.common_step_counter

    # Reset detection: common_step < fall_start 说明 env.reset() 了，
    # common_step_counter 被清 0 但 fall_start 还残留上一局的值。
    # 此时强制重置 fall_start，让新一局能正常检测倒下。
    stale = prev["fall_start"] > float(common_step)
    if stale.any():
        prev["fall_start"] = torch.where(stale, torch.full_like(prev["fall_start"], -1.0), prev["fall_start"])
        prev["prev_below"] = torch.where(stale, below, prev["prev_below"])

    # KO 窗口（步数）：默认 3 秒，按 env.step_dt 计算
    steps_per_sec = getattr(env, "step_dt", 0.02)
    window_steps = int(window_s / steps_per_sec)

    # Edge: high → low（开始倒下）
    fall_start_new = (below > 0.5) & (prev["prev_below"] < 0.5) & (prev["fall_start"] < 0)
    prev["fall_start"] = torch.where(
        fall_start_new,
        torch.full_like(prev["fall_start"], float(common_step)),
        prev["fall_start"],
    )

    # Edge: low → high（站起来）
    recover_now = (below < 0.5) & (prev["prev_below"] > 0.5) & (prev["fall_start"] >= 0)
    # 必须在 KO 确认窗口内才给奖金
    fall_elapsed = float(common_step) - prev["fall_start"]
    in_window = fall_elapsed < float(window_steps)

    # 超时被 KO（fall_start >= 0 + 已超过 window + 还在下面）
    ko_confirmed = (prev["fall_start"] >= 0) & (fall_elapsed >= float(window_steps)) & (below > 0.5)

    # 重置 fall_start：站起来了 或 被 KO 了
    prev["fall_start"] = torch.where(recover_now | ko_confirmed, torch.full_like(prev["fall_start"], -1.0), prev["fall_start"])
    prev["prev_below"] = below

    bonus = recover_now.float() * recover_bonus * in_window.float()
    penalty = ko_confirmed.float() * ko_penalty
    return bonus + penalty


def getup_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    guard_coef: float = 28.0,
    backtilt_w: float = 24.0,
    roll_w: float = 7.5,
    low_ph_w: float = 10.0,
    low_upz_w: float = 6.0,
    pot_up: float = 42.0,
    pot_ph: float = 38.0,
    pot_torso: float = 30.0,
    pot_eph: float = 20.0,
    pot_fwd: float = 42.0,
    pot_leg_align: float = 0.0,
    pot_knee: float = 0.0,
    pot_tuck: float = 0.0,
    shape_clip: float = 12.0,
    first_rose_bonus: float = 120.0,
) -> torch.Tensor:
    """起身恢复奖励：安全守卫 + 势函数差分塑形 + 首次起身大奖。

    势函数 Phi 将所有起身进度量（骨盆朝向 upz、骨盆离地高 ph、躯干离地高
    torso_h、骨盆相对踝高 eph、后仰程度 fwdz）映射成一个标量；塑形奖励为
    Phi 的逐帧差分，因此只奖励“持续向站立靠近”，来回摆动或不动都不会净得分。
    直接由骨盆/躯干/踝点位置与骨盆姿态计算，不依赖观测索引。
    """
    ego_agent = env.scene[asset_cfg.name]
    device, num_envs = env.device, env.num_envs
    body_pos = ego_agent.data.body_pos_w
    body_quat = ego_agent.data.body_quat_w
    pelvis_idx = ego_agent.body_names.index("pelvis")
    torso_idx = ego_agent.body_names.index("torso_link")
    left_ankle_idx = ego_agent.body_names.index("left_ankle_roll_link")
    right_ankle_idx = ego_agent.body_names.index("right_ankle_roll_link")
    left_knee_idx = ego_agent.body_names.index("left_knee_link")
    right_knee_idx = ego_agent.body_names.index("right_knee_link")

    rot = matrix(body_quat[:, pelvis_idx])
    rx, rz = rot[..., :, 0], rot[..., :, 2]
    ry_z = rz[:, 0] * rx[:, 1] - rz[:, 1] * rx[:, 0]
    upz = rz[:, 2]
    fwdz = rx[:, 2]
    roll_abs = ry_z.abs()

    floor = env.physics.floor_height
    pelvis_pos = body_pos[:, pelvis_idx]
    ph = pelvis_pos[:, 2] - floor
    torso_h = body_pos[:, torso_idx, 2] - floor
    min_h = torch.minimum(ph, torso_h)
    ankle_mid = 0.5 * (
        body_pos[:, left_ankle_idx] + body_pos[:, right_ankle_idx]
    )
    knee_mid = 0.5 * (
        body_pos[:, left_knee_idx] + body_pos[:, right_knee_idx]
    )
    eph = pelvis_pos[:, 2] - ankle_mid[:, 2]

    # 腿部协同项：
    # 1) 腿随体转：膝/踝相对骨盆的侧向偏移（骨盆局部 y）越小，说明腿跟着躯干一起翻转；
    #    只滚上身、腿留在地上会拉大偏移，势函数下降。
    rel_knee = knee_mid - pelvis_pos
    rel_ankle = ankle_mid - pelvis_pos
    local_knee_y = torch.einsum("bi,bij->bj", rel_knee, rot)[:, 1]
    local_ankle_y = torch.einsum("bi,bij->bj", rel_ankle, rot)[:, 1]
    leg_lat = 0.5 * (local_knee_y.abs() + local_ankle_y.abs())
    leg_align = 1.0 - (leg_lat / 0.45).clamp(0.0, 1.0)
    # 2) 抬膝 / 3) 收腿：翻身时膝盖离地和向躯干收拢。
    knee_h = knee_mid[:, 2] - floor
    knee_up = (knee_h / 0.38).clamp(0.0, 1.0)
    knee_torso_dist = torch.linalg.norm(knee_mid - body_pos[:, torso_idx], dim=-1)
    leg_tuck = ((0.50 - knee_torso_dist) / 0.28).clamp(0.0, 1.0)

    # 标量势函数：站立约 130，平躺约 0~40，随时间单调向站立增长。
    phi = (
        pot_up * upz.clamp(0.0, 0.72) / 0.72
        + pot_ph * ph.clamp(0.0, 0.44) / 0.44
        + pot_torso * torso_h.clamp(0.0, 0.44) / 0.44
        + pot_eph * eph.clamp(0.0, 0.28) / 0.28
        - pot_fwd * (fwdz - 0.10).clamp(0.0, 0.9) / 0.9
        + pot_leg_align * leg_align
        + pot_knee * knee_up
        + pot_tuck * leg_tuck
    )

    state = getattr(env, "getup_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.getup_state = {}
        env.getup_state[asset_cfg.name] = {
            "init": torch.zeros(num_envs, device=device),
            "prev_phi": phi.clone(),
            "armed": torch.zeros(num_envs, device=device),
            "rose_given": torch.zeros(num_envs, device=device),
        }
        state = env.getup_state
    prev = state[asset_cfg.name]

    # 回合重置后的第一步：把上一帧势能对齐到当前帧，避免虚假的 delta 塑形
    fresh = prev["init"] < 0.5
    prev["prev_phi"] = torch.where(fresh, phi, prev["prev_phi"])
    prev["init"] = torch.ones_like(prev["init"])

    delta_phi = (phi - prev["prev_phi"]).clamp(-shape_clip, shape_clip)

    guard = (
        -guard_coef * (0.342 - min_h).clamp_min(0.0)
        - guard_coef * (-upz).clamp_min(0.0)
        - backtilt_w * (fwdz - 0.15).clamp_min(0.0)
        - roll_w * (roll_abs - 0.46).clamp_min(0.0)
        - low_ph_w * (0.44 - ph).clamp_min(0.0)
        - low_upz_w * (0.68 - upz).clamp_min(0.0)
    )

    on_back_or_low = (upz < 0.68) | (ph < 0.44) | (fwdz > 0.28)
    shaping = on_back_or_low.float() * delta_phi

    now_up = (upz >= 0.72) & (ph >= 0.44) & (eph >= 0.18) & (fwdz < 0.22)
    down_now = (min_h < 0.342) | (upz < 0.5)
    first_rose = now_up & (prev["armed"] > 0.5) & (prev["rose_given"] < 0.5)
    zeros = torch.zeros_like(prev["armed"])
    ones = torch.ones_like(prev["armed"])
    prev["armed"] = torch.where(
        down_now, ones, torch.where(now_up, zeros, prev["armed"])
    )
    prev["rose_given"] = torch.where(
        down_now,
        zeros,
        torch.where(first_rose, ones, prev["rose_given"]),
    )
    prev["prev_phi"] = phi

    return guard + shaping + first_rose_bonus * first_rose.float()


def kneel_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pelvis_w: float = 100.0,
    support_w: float = 80.0,
    angle_w: float = 80.0,
    target_ph: float = 0.40,
    support_h: float = 0.12,
    angle_min_deg: float = 60.0,
    prone_thresh: float = 0.15,
    prone_temp: float = 0.08,
    shape_clip: float = 30.0,
) -> torch.Tensor:
    """翻身后的跪撑阶段势函数塑形（四足跪撑/tabletop）。

    在身体已翻到俯卧（骨盆前向轴朝下、fwdz<-prone_thresh）的软门控下，奖励：
    1) 骨盆抬高到 target_ph；
    2) 双膝贴地 + 双手（腕）撑地；
    3) 大腿与地面夹角、上臂与地面夹角均在 [angle_min_deg, 90°]。
    势函数差分为每步塑形，避免原地摆姿势刷分；状态在 reset_punch_state 清零。
    """
    ego_agent = env.scene[asset_cfg.name]
    device, num_envs = env.device, env.num_envs
    body_pos = ego_agent.data.body_pos_w
    body_quat = ego_agent.data.body_quat_w
    names = ego_agent.body_names
    pelvis_idx = names.index("pelvis")
    left_knee_idx = names.index("left_knee_link")
    right_knee_idx = names.index("right_knee_link")
    left_hip_idx = names.index("left_hip_roll_link")
    right_hip_idx = names.index("right_hip_roll_link")
    left_shoulder_idx = names.index("left_shoulder_roll_link")
    right_shoulder_idx = names.index("right_shoulder_roll_link")
    left_elbow_idx = names.index("left_elbow_link")
    right_elbow_idx = names.index("right_elbow_link")
    left_wrist_idx = names.index("left_wrist_yaw_link")
    right_wrist_idx = names.index("right_wrist_yaw_link")

    floor = env.physics.floor_height
    pelvis_pos = body_pos[:, pelvis_idx]
    rot = matrix(body_quat[:, pelvis_idx])
    rx = rot[..., :, 0]
    fwdz = rx[:, 2]
    ph = pelvis_pos[:, 2] - floor

    # 俯卧门控：仰卧 fwdz≈+1，侧卧≈0，俯卧 fwdz≈-1
    prone_gate = torch.sigmoid((-fwdz - prone_thresh) / prone_temp)

    # 1) 骨盆抬高
    pelvis_up = (ph / target_ph).clamp(0.0, 1.0)

    # 2) 双膝/双手撑地（越低分越高）
    left_knee_h = body_pos[:, left_knee_idx, 2] - floor
    right_knee_h = body_pos[:, right_knee_idx, 2] - floor
    left_hand_h = body_pos[:, left_wrist_idx, 2] - floor
    right_hand_h = body_pos[:, right_wrist_idx, 2] - floor
    knee_support = 0.5 * (
        (1.0 - left_knee_h / support_h).clamp(0.0, 1.0)
        + (1.0 - right_knee_h / support_h).clamp(0.0, 1.0)
    )
    hand_support = 0.5 * (
        (1.0 - left_hand_h / support_h).clamp(0.0, 1.0)
        + (1.0 - right_hand_h / support_h).clamp(0.0, 1.0)
    )
    support = 0.5 * (knee_support + hand_support)

    # 3) 大腿/上臂与地面夹角 in [angle_min_deg, 90°]：竖向分量占比 = sin(夹角)
    sin_min = float(torch.sin(torch.tensor(angle_min_deg * 3.1415926535 / 180.0)))
    thigh_vecs = [
        body_pos[:, left_knee_idx] - body_pos[:, left_hip_idx],
        body_pos[:, right_knee_idx] - body_pos[:, right_hip_idx],
    ]
    arm_vecs = [
        body_pos[:, left_elbow_idx] - body_pos[:, left_shoulder_idx],
        body_pos[:, right_elbow_idx] - body_pos[:, right_shoulder_idx],
    ]
    thigh_gate = torch.stack(
        [
            torch.sigmoid(
                ((v[:, 2].abs() / v.norm(dim=-1).clamp_min(1e-6)) - sin_min) / 0.025
            )
            for v in thigh_vecs
        ],
        dim=0,
    ).mean(dim=0)
    arm_gate = torch.stack(
        [
            torch.sigmoid(
                ((v[:, 2].abs() / v.norm(dim=-1).clamp_min(1e-6)) - sin_min) / 0.025
            )
            for v in arm_vecs
        ],
        dim=0,
    ).mean(dim=0)
    angles = 0.5 * (thigh_gate + arm_gate)

    phi = prone_gate * (
        pelvis_w * pelvis_up + support_w * support + angle_w * angles
    )

    state = getattr(env, "kneel_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.kneel_state = {}
        env.kneel_state[asset_cfg.name] = {
            "init": torch.zeros(num_envs, device=device),
            "prev_phi": phi.clone(),
        }
        state = env.kneel_state
    prev = state[asset_cfg.name]

    fresh = prev["init"] < 0.5
    prev["prev_phi"] = torch.where(fresh, phi, prev["prev_phi"])
    prev["init"] = torch.ones_like(prev["init"])

    delta = (phi - prev["prev_phi"]).clamp(-shape_clip, shape_clip)
    prev["prev_phi"] = phi
    return delta


def rise_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pot_ph_w: float = 140.0,
    pot_torso_w: float = 80.0,
    pot_up_w: float = 40.0,
    pot_foot_w: float = 100.0,
    pot_hand_w: float = 40.0,
    pot_knee_w: float = 40.0,
    pot_foot_under_w: float = 150.0,
    foot_under_r: float = 0.40,
    s0_pelvis_h: float = 0.64,
    s0_torso_h: float = 0.68,
    s1_pelvis_h: float = 0.74,
    s1_torso_h: float = 0.79,
    advance_ph: float = 0.62,
    advance_torso: float = 0.66,
    advance_foot: float = 0.80,
    advance_under: float = 0.60,
    advance_bonus: float = 100.0,
    stand_ankle_h: float = 0.034,
    foot_plant_h: float = 0.16,
    foot_force_ref: float = 80.0,
    hand_free_h: float = 0.40,
    knee_bent: float = 1.30,
    knee_stand: float = 0.669,
    gate_ph: float = 0.50,
    gate_temp: float = 0.03,
    upz_ref: float = 0.95,
    base_ph: float = 0.40,
    base_torso: float = 0.40,
    reset_ph: float = 0.30,
    reset_torso: float = 0.30,
    stand_upz: float = 0.85,
    stand_foot: float = 0.85,
    stand_knee_ext: float = 0.70,
    stand_under: float = 0.60,
    hold_w: float = 4.0,
    first_rise_bonus: float = 250.0,
    sweep_gate: float = 0.0,
    sweep_range_m: float = 1.2,
    sweep_low_h: float = 0.60,
    sweep_scale: float = 0.0,
    sweep_posture_gate: float = 1.0,
    opening_s: float = 0.0,
    ground_tuck_push_w: float = 0.0,
) -> torch.Tensor:
    """跪撑 -> 站立阶段奖励（2026-12-19，v17 两阶段课程势能，防平板撑局部最优）。

    塑形全部来自静态姿势势函数 phi 的逐帧差分（对称、无速度/力门控），
    按阶段切换势能目标，把"直接站起"拆成两级：
    阶段 0（跪撑 -> 蹲起 + 踩实）：骨盆/躯干 0.40 -> s0_*(0.64/0.68)，乘直立门控 up_gate；
        脚踝斜坡 foot_plant_h=0.16（踝高 0.12m 有平滑梯度；advance_foot=0.80 /
        stand_foot=0.85 要求踝高 <=0.066/0.058m 才算踩平）；
    阶段 1（蹲起 -> 真正站立）：达到 advance（骨盆/躯干 >= 0.62/0.66、
        foot_best >= 0.80、foot_under >= 0.60）后切入，骨盆/躯干势能目标改为
        0.62 -> 0.74 / 0.66 -> 0.79（站立参考 pelvis 0.765 / torso 0.809），
        并给一次 advance_bonus。
    v17 关键改动（治平板撑局部最优）：
        - 新增单脚“收到骨盆下方”势能 pot_foot_under_w（horizontal dist < foot_under_r），
          平板撑踝在身后 0.5m 得 0，站立≈0.85，给挪脚明确梯度；
        - up_gate = sigmoid((upz-0.55)/0.12) 门控骨盆/躯干高度与膝伸展，
          水平平板 upz≈0.24 只留 ~7% 势能；
        - 双手离地势能乘 foot_ready = foot_best * foot_under，
          脚未踩平/未收到身下时不奖励“抬手”；
        - pot_knee_w 80->40，减轻弯膝收脚时的反向惩罚；
        - advance / now_stand 增加 foot_under 条件。
    公共项：骨盆立起 upz（upz_ref=0.95，站立 upz≈1.0）、单脚踩实、双手离地、膝伸展，
        全部在 ph 超过 gate_ph 后才计入。
    站立保持 hold_w / 首次起身 first_rise_bonus 要求同时满足骨盆/躯干高度、
        upz >= stand_upz、foot_best >= stand_foot、knee_ext >= stand_knee_ext、
        foot_under >= stand_under。
    掉回 reset_ph/reset_torso（0.30）以下才退回阶段 0 并重新武装。
    sweep_gate > 0 时启用战术门控：自身仍处低位（ph < sweep_low_h）且对手在
        sweep_range_m 内，把整段输出乘 sweep_scale（默认 0），即"对手贴身时先不逼它起身"，
        以便学习低姿扫腿；对手远离或自己已站起时恢复原权重。
    opening_s > 0 时启用开局门控：回合时钟（episode_length_buf * step_dt）前 opening_s 秒
        整段输出清零，避免站立 hold 与开局 turtle 下蹲奖励互相抵消（v39 下蹲净亏导致
        策略从不趴下）。opening_s <= 0 保持旧行为。
    """
    ego_agent = env.scene[asset_cfg.name]
    device, num_envs = env.device, env.num_envs
    body_pos = ego_agent.data.body_pos_w
    body_quat = ego_agent.data.body_quat_w
    names = ego_agent.body_names
    pelvis_idx = names.index("pelvis")
    torso_idx = names.index("torso_link")
    ankle_ids = [
        names.index("left_ankle_roll_link"),
        names.index("right_ankle_roll_link"),
    ]
    wrist_ids = [
        names.index("left_wrist_yaw_link"),
        names.index("right_wrist_yaw_link"),
    ]
    knee_joint_ids = [
        ego_agent.joint_names.index("left_knee_joint"),
        ego_agent.joint_names.index("right_knee_joint"),
    ]
    role = 0 if asset_cfg.name == "robot_A" else 1

    floor = env.physics.floor_height
    ph = body_pos[:, pelvis_idx, 2] - floor
    torso_h = body_pos[:, torso_idx, 2] - floor
    upz = matrix(body_quat[:, pelvis_idx])[:, 2, 2]

    # 静态姿势量：单脚踩实 / 双手离地 / 膝伸展
    net_force = env.physics.net_history[:, 0, role]  # [B, 30, 3]
    fz = net_force[:, :, 2].clamp_min(0.0)
    ankle_h = body_pos[:, ankle_ids, 2] - floor
    flat = (
        1.0 - (ankle_h - stand_ankle_h) / max(1e-6, foot_plant_h)
    ).clamp(0.0, 1.0)
    load = (fz[:, ankle_ids] / max(1e-6, foot_force_ref)).clamp(0.0, 1.0)
    foot_best = (flat * load).max(dim=-1).values

    # 单脚水平位置：脚踝到骨盆正下方的水平距离（站立≈0，平板/跪撑在身后 0.4~0.6m）
    ankle_rel = body_pos[:, ankle_ids] - body_pos[:, pelvis_idx : pelvis_idx + 1]
    ankle_horiz = torch.sqrt(
        ankle_rel[..., 0] ** 2 + ankle_rel[..., 1] ** 2 + 1e-6
    )
    foot_under = (
        1.0 - ankle_horiz / max(1e-6, foot_under_r)
    ).clamp(0.0, 1.0).max(dim=-1).values
    foot_ready = (foot_best * foot_under).clamp(0.0, 1.0)

    hand_h = body_pos[:, wrist_ids, 2] - floor
    hand_lift = (hand_h / max(1e-6, hand_free_h)).clamp(0.0, 1.0).mean(dim=-1)

    knee_q = ego_agent.data.joint_pos[:, knee_joint_ids].mean(dim=-1)
    knee_ext = ((knee_bent - knee_q) / max(1e-6, knee_bent - knee_stand)).clamp(
        0.0, 1.0
    )

    gate = torch.sigmoid((ph - gate_ph) / gate_temp)
    # 直立门控：平板撑/俯卧 upz≈0.2 时几乎关闭高度与膝伸展势能，
    # 避免“身体水平撑高”白拿骨盆/躯干/直膝分；直立跪/蹲/站立 upz≥0.8 基本全开。
    up_gate = torch.sigmoid((upz - 0.55) / 0.12)
    up_pot = pot_up_w * (upz / max(1e-6, upz_ref)).clamp(0.0, 1.0)
    contact_pot = gate * (
        pot_foot_w * foot_best
        + pot_foot_under_w * foot_under
        + pot_hand_w * hand_lift * foot_ready
        + pot_knee_w * knee_ext * up_gate
    )

    # 地面直起势能（仰卧/侧卧/半倒起点）：收腿踩地 -> 蹬地顶起。
    # 原有骨盆/躯干项被 up_gate（upz>0.55）门控、接触项被 gate（ph>0.5）门控，
    # 仰卧起点（ph 0.17~0.28、upz≈0）两项都≈0，策略拿不到任何“屈膝收腿 /
    # 脚踩地承重 / 蹬地抬胯”的梯度。ground_tuck_push_w=0 时与原配方完全一致。
    knee_flex = (1.0 - knee_ext).clamp(0.0, 1.0)
    plant_ground = flat.mean(dim=-1)
    load_ground = load.max(dim=-1).values
    foot_ready_ground = (plant_ground * load_ground).clamp(0.0, 1.0)
    tuck = (knee_flex * (0.4 + 0.6 * plant_ground)).clamp(0.0, 1.0)
    lift = ((ph - 0.20) / max(1e-6, advance_ph - 0.20)).clamp(0.0, 1.0)
    push = (foot_ready_ground * lift).clamp(0.0, 1.0)
    ground_gate = 1.0 - up_gate  # 站起（upz 升高）后自然关闭，交给原 phi0/phi1
    phi_ground = ground_tuck_push_w * ground_gate * (0.5 * tuck + 0.5 * push)

    def _stage_phi(ph_lo, torso_lo, ph_hi, torso_hi):
        pelvis_pot = up_gate * pot_ph_w * (
            (ph - ph_lo) / max(1e-6, ph_hi - ph_lo)
        ).clamp(0.0, 1.0)
        torso_pot = up_gate * pot_torso_w * (
            (torso_h - torso_lo) / max(1e-6, torso_hi - torso_lo)
        ).clamp(0.0, 1.0)
        return pelvis_pot + torso_pot + up_pot + contact_pot + phi_ground

    phi0 = _stage_phi(base_ph, base_torso, s0_pelvis_h, s0_torso_h)
    phi1 = _stage_phi(advance_ph, advance_torso, s1_pelvis_h, s1_torso_h)

    state = getattr(env, "rise_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.rise_state = {}
        env.rise_state[asset_cfg.name] = {
            "init": torch.zeros(num_envs, device=device),
            "prev_phi": phi0.clone(),
            "armed": torch.zeros(num_envs, device=device),
            "rose_given": torch.zeros(num_envs, device=device),
            "stage": torch.zeros(num_envs, device=device),
            "adv_given": torch.zeros(num_envs, device=device),
        }
        state = env.rise_state
    prev = state[asset_cfg.name]
    zeros = torch.zeros_like(prev["armed"])
    ones = torch.ones_like(prev["armed"])

    in_stage1 = prev["stage"] > 0.5
    phi = torch.where(in_stage1, phi1, phi0)

    fresh = prev["init"] < 0.5
    prev_phi = torch.where(fresh, phi, prev["prev_phi"])
    prev["init"] = torch.ones_like(prev["init"])
    # 静态势能逐帧差分：不裁剪（v13 去掉 shape_clip），保证完整泵动周期净值严格为 0，
    # 避免"缓慢爬升小额入账 + 快速回落被裁剪"带来的反复弹跳刷分。
    step_delta = phi - prev_phi

    # 阶段推进：阶段 0 达到中间姿势后切入阶段 1；真正摔回地面（< reset_*）才退回阶段 0
    down_now = (ph < reset_ph) | (torso_h < reset_torso)
    reached = (
        (ph >= advance_ph)
        & (torso_h >= advance_torso)
        & (foot_best >= advance_foot)
        & (foot_under >= advance_under)
    )
    stage_adv = (~in_stage1) & reached & (prev["adv_given"] < 0.5)
    stage_back = in_stage1 & down_now
    prev["stage"] = torch.where(
        stage_adv, ones, torch.where(stage_back, zeros, prev["stage"])
    )
    # 只有真正摔倒（down_now，节点已远离泵动工作点）才清 adv_given，
    # 这样每次真实倒地再起身都能重新走完整课程，又不会在跪撑边界刷分。
    prev["adv_given"] = torch.where(
        down_now, zeros, torch.where(stage_adv, ones, prev["adv_given"])
    )

    # 5) 站立保持 / 首次起身：骨盆高度 + 躯干高度 + 骨盆直立 + 踩平 + 膝伸展
    now_stand = (
        (ph >= s1_pelvis_h)
        & (torso_h >= s1_torso_h)
        & (upz >= stand_upz)
        & (foot_best >= stand_foot)
        & (knee_ext >= stand_knee_ext)
        & (foot_under >= stand_under)
    )
    first_rise = now_stand & (prev["armed"] > 0.5) & (prev["rose_given"] < 0.5)
    prev["armed"] = torch.where(
        down_now, ones, torch.where(now_stand, zeros, prev["armed"])
    )
    prev["rose_given"] = torch.where(
        down_now,
        zeros,
        torch.where(first_rise, ones, prev["rose_given"]),
    )
    hold = hold_w * now_stand.float()

    # 阶段切换当帧把 prev_phi 对齐到新阶段势能，避免势能跳变产生虚假奖励
    prev["prev_phi"] = torch.where(
        stage_adv, phi1, torch.where(stage_back, phi0, phi)
    )

    out = (
        step_delta
        + advance_bonus * stage_adv.float()
        + hold
        + first_rise_bonus * first_rise.float()
    )

    # 开局门控：前 opening_s 秒整段清零，让开局低姿（turtle）不被站立 hold 抵消。
    if opening_s > 0.0:
        elapsed = env.episode_length_buf.float() * env.step_dt
        out = out * (elapsed >= float(opening_s)).float()

    # 战术门控：贴身且自身低位时压低起身奖励，给扫腿/绊腿留出决策窗口。
    if sweep_gate > 0.0:
        opp_agent = env.get_opponent(asset_cfg.name)
        opp_pos = opp_agent.data.body_pos_w
        opp_torso_idx = opp_agent.body_names.index("torso_link")
        ego_xy = body_pos[:, pelvis_idx, :2]
        opp_xy = opp_pos[:, opp_torso_idx, :2]
        dist_h = torch.sqrt(((ego_xy - opp_xy) ** 2).sum(-1) + 1e-6)
        near = dist_h < sweep_range_m
        if sweep_posture_gate > 0.5:
            in_sweep = (ph < sweep_low_h) & near
        else:
            # 只按距离门控：对手贴身就停止给起身分，低位与否由策略自己选，
            # 否则"站着贴身"仍拿满 hold 收益，策略永远不会尝试低姿扫腿。
            in_sweep = near
        scale = torch.where(
            in_sweep.clamp_max(1.0) > 0.5,
            torch.full_like(out, sweep_scale),
            torch.ones_like(out),
        )
        out = out * scale
    return out


def turtle_stance_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    opening_s: float = 15.0,
    ramp_s: float = 0.25,
    min_height_m: float = 0.30,
    safe_band_m: float = 0.06,
    low_ref_m: float = 0.48,
    stand_ref_m: float = 0.80,
    hand_ref_high_m: float = 0.55,
    hand_ref_low_m: float = 0.10,
    foot_ref_high_m: float = 0.35,
    foot_ref_low_m: float = 0.06,
) -> torch.Tensor:
    """开局四足低姿（趴下、骨盆顶起、手脚贴地），到 opening_s 自动收尾。

    - 姿势门控：双手/双脚贴地，骨盆和躯干压到低高度，但不低于官方 0.30m
      安全线（与 KO 判定同口径，防躺地刷分被 KO）。
    - 时间窗：按训练回合时钟 episode_length_buf*step_dt 计；开局 opening_s 秒内
      有效，最后 ramp_s 秒线性收到 0；之后由 rise_reward / 拳法奖励接管。
      策略通过观测末两维剩余时间特征学到 15s 后切换姿势。
    - v39c dense 化：旧版 `window*safe*low*hands*feet` 是五项乘积，站立时手腕
      ≈1.0m 使 hands=0 直接乘死全项，下蹲过渡区奖励恒 0（v39/v39b 实测 turtle
      峰值仅 0.002 且从不趴下）。改为 low 独立给出下蹲梯度（站立 max_h≈0.80m
      时为 0），hands/feet 只做乘性加分（站立 hands=0 拿 0.5 底分，手脚贴地拿满），
      safe 仍守住 0.30m 安全线。站立时奖励严格为 0。
    """
    ego_agent = env.scene[asset_cfg.name]
    body_pos = ego_agent.data.body_pos_w
    names = ego_agent.body_names
    floor = env.physics.floor_height
    pelvis_h = body_pos[:, names.index("pelvis"), 2] - floor
    torso_h = body_pos[:, names.index("torso_link"), 2] - floor
    hand_h = torch.stack(
        (
            body_pos[:, names.index("left_wrist_yaw_link"), 2] - floor,
            body_pos[:, names.index("right_wrist_yaw_link"), 2] - floor,
        ),
        dim=-1,
    )
    foot_h = torch.stack(
        (
            body_pos[:, names.index("left_ankle_roll_link"), 2] - floor,
            body_pos[:, names.index("right_ankle_roll_link"), 2] - floor,
        ),
        dim=-1,
    )
    min_h = torch.minimum(pelvis_h, torso_h)
    max_h = torch.maximum(pelvis_h, torso_h)
    safe = ((min_h - min_height_m) / max(1e-6, safe_band_m)).clamp(0.0, 1.0)
    low = (
        (stand_ref_m - max_h) / max(1e-6, stand_ref_m - low_ref_m)
    ).clamp(0.0, 1.0)
    hands = (
        (hand_ref_high_m - hand_h)
        / max(1e-6, hand_ref_high_m - hand_ref_low_m)
    ).clamp(0.0, 1.0).mean(dim=-1)
    feet = (
        (foot_ref_high_m - foot_h)
        / max(1e-6, foot_ref_high_m - foot_ref_low_m)
    ).clamp(0.0, 1.0).mean(dim=-1)
    elapsed = env.episode_length_buf.float() * env.step_dt
    window = ((opening_s - elapsed) / max(1e-6, ramp_s)).clamp(0.0, 1.0)
    score = low * (0.5 + 0.5 * hands) * (0.5 + 0.5 * feet)
    return window * safe * score


def trip_impact_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    impact_impulse_ns: float = 2.0,
    window_steps: int = 4,
    substep_dt: float = 0.005,
    reach_m: float = 0.50,
    cooldown_s: float = 0.6,
    step_dt: float = 0.02,
) -> torch.Tensor:
    """扫腿命中对手小腿的事件奖励（2026-12-21，低姿扫腿战术）。

    刻意**不做距离/姿势塑形**：只看"对手小腿确实吃到水平冲量"这一个物理事实，
    所以不存在"脚贴着对手不动就能刷分"的梯度，对手本来就低姿态也不会白送分。

    - 冲击判据：对手 ankle/knee link 在**机器人-机器人接触**通道上的水平冲量
      （window_steps=4 个物理子步 = 20ms，与官方裁判口径一致）超过
      impact_impulse_ns。用冲量而不是瞬时力：单子步尖峰（5ms×60N=0.3N·s）动量
      微不足道却容易误触发；用 `net_robot_history` 而不是 `net_history`：后者包含
      对手自己蹬地的地面摩擦水平力，会伪装成"被踢"。
    - 距离门控：我方脚踝/膝到对手小腿 reach_m 内才算命中，避免远处身体碰撞误判。
    - 上升沿 + 冷却：一次接触只发一次，冷却 cooldown_s 秒，避免持续接触反复计分。

    Returns:
        [B] 张量，命中当步为 1.0，其余为 0.0。
    """
    agent = env.scene[asset_cfg.name]
    opponent = env.get_opponent(asset_cfg.name)
    device, num_envs = env.device, env.num_envs
    ego_role = 0 if asset_cfg.name == "robot_A" else 1
    opp_role = 1 - ego_role

    lower_names = (
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_knee_link",
    )
    opp_ids = [opponent.body_names.index(n) for n in lower_names]
    ego_ids = [
        agent.body_names.index(n)
        for n in (
            "left_ankle_roll_link",
            "left_knee_link",
            "right_ankle_roll_link",
            "right_knee_link",
        )
    ]

    # 对手小腿在机器人间接触通道上的 20ms 水平冲量 [B, 30]
    opp_force = env.physics.net_robot_history[:, :window_steps, opp_role]
    horiz = torch.sqrt(
        opp_force[..., 0] ** 2 + opp_force[..., 1] ** 2 + 1e-6
    )
    impulse = horiz.sum(dim=1) * float(substep_dt)
    impact = (impulse[:, opp_ids].amax(dim=-1) > impact_impulse_ns).float()

    ego_pos = agent.data.body_pos_w[:, ego_ids, :]
    opp_pos = opponent.data.body_pos_w[:, opp_ids, :]
    pair = ego_pos[:, :, None, :] - opp_pos[:, None, :, :]
    dist = torch.sqrt((pair**2).sum(-1) + 1e-6).amin(dim=(1, 2))
    near = (dist < reach_m).float()

    state = getattr(env, "trip_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.trip_state = {}
        env.trip_state[asset_cfg.name] = {
            "prev": torch.zeros(num_envs, device=device),
            "cool": torch.zeros(num_envs, device=device),
        }
    prev = env.trip_state[asset_cfg.name]

    hit = impact * near
    fresh = (hit > 0.5) & (prev["prev"] < 0.5) & (prev["cool"] <= 0)
    cool_steps = max(1.0, cooldown_s / max(1e-6, step_dt))
    prev["cool"] = torch.where(
        fresh,
        torch.full_like(prev["cool"], cool_steps),
        (prev["cool"] - 1.0).clamp_min(0.0),
    )
    prev["prev"] = hit
    return fresh.float()


def opponent_ko_bonus(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ko_confirm_s: float = 3.0,
    step_dt: float = 0.02,
    attribution: float = 1.0,
    attribution_s: float = 3.0,
    reach_m: float = 0.50,
) -> torch.Tensor:
    """对手被 KO 的一次性大奖（2026-12-21，与官方判定同口径）。

    官方规则（`evaluation/runtime/fall_rules.py` + `rules.py`）：
        pelvis / torso_link 高度 < floor + 0.30m，持续 ko_confirmation_s（3 秒）→ KO。
    环境已按求解器 xpos 维护 `env.fall_started[:, role]`，这里直接复用，不另设阈值。

    attribution > 0.5 时加归因门控：KO 前 attribution_s 秒内，我方脚踝/膝必须
    曾经出现在对手小腿 reach_m 以内——否则对手自己绊倒/自己坐下也给我们发钱。

    Returns:
        [B] 张量，KO 确认当步为 1.0，其余为 0.0。
    """
    agent = env.scene[asset_cfg.name]
    opponent = env.get_opponent(asset_cfg.name)
    device, num_envs = env.device, env.num_envs
    ego_role = 0 if asset_cfg.name == "robot_A" else 1
    opp_role = 1 - ego_role

    lower_names = (
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_knee_link",
    )
    opp_ids = [opponent.body_names.index(n) for n in lower_names]
    ego_ids = [
        agent.body_names.index(n)
        for n in (
            "left_ankle_roll_link",
            "left_knee_link",
            "right_ankle_roll_link",
            "right_knee_link",
        )
    ]

    step = env.episode_length_buf.float()
    started = env.fall_started[:, opp_role].float()
    low_now = started >= 0
    elapsed = (step - started.clamp_min(0.0)) * step_dt
    ko_now = low_now & (elapsed >= ko_confirm_s)

    ego_pos = agent.data.body_pos_w[:, ego_ids, :]
    opp_pos = opponent.data.body_pos_w[:, opp_ids, :]
    pair = ego_pos[:, :, None, :] - opp_pos[:, None, :, :]
    dist = torch.sqrt((pair**2).sum(-1) + 1e-6).amin(dim=(1, 2))

    state = getattr(env, "ko_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.ko_state = {}
        env.ko_state[asset_cfg.name] = {
            "given": torch.zeros(num_envs, device=device),
            "last_touch": torch.full_like(step, -1e9),
        }
    prev = env.ko_state[asset_cfg.name]

    touched = dist < reach_m
    prev["last_touch"] = torch.where(touched, step, prev["last_touch"])

    if attribution > 0.5:
        fresh_touch = (step - prev["last_touch"]) <= attribution_s / max(1e-6, step_dt)
    else:
        fresh_touch = torch.ones_like(ko_now)

    fire = ko_now & (prev["given"] < 0.5) & fresh_touch
    prev["given"] = torch.where(fire, torch.ones_like(prev["given"]), prev["given"])
    return fire.float()


def opponent_low_bonus(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    attribution: float = 1.0,
    attribution_s: float = 3.0,
    reach_m: float = 0.50,
    step_dt: float = 0.02,
) -> torch.Tensor:
    """对手首次跌入官方低位阈值（pelvis/torso < floor+0.30m）的一次性里程碑分。

    比 KO（需低位连续 3 秒）早 3 秒拿到钱，信号更密；仍是事件奖励、无姿势梯度。
    直接复用环境维护的 `env.fall_started[:, opp_role] >= 0`（与 `opponent_ko_bonus`
    同口径），每个回合最多发一次。

    attribution > 0.5 时加归因门控：倒下前 attribution_s 秒内，我方脚踝/膝必须
    曾经出现在对手小腿 reach_m 以内，防止对手自己绊倒也给我们发钱。

    Returns:
        [B] 张量，首次低位当步为 1.0，其余为 0.0。
    """
    agent = env.scene[asset_cfg.name]
    opponent = env.get_opponent(asset_cfg.name)
    device, num_envs = env.device, env.num_envs
    ego_role = 0 if asset_cfg.name == "robot_A" else 1
    opp_role = 1 - ego_role

    lower_names = (
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_knee_link",
    )
    opp_ids = [opponent.body_names.index(n) for n in lower_names]
    ego_ids = [
        agent.body_names.index(n)
        for n in (
            "left_ankle_roll_link",
            "left_knee_link",
            "right_ankle_roll_link",
            "right_knee_link",
        )
    ]

    step = env.episode_length_buf.float()
    low_now = env.fall_started[:, opp_role] >= 0

    ego_pos = agent.data.body_pos_w[:, ego_ids, :]
    opp_pos = opponent.data.body_pos_w[:, opp_ids, :]
    pair = ego_pos[:, :, None, :] - opp_pos[:, None, :, :]
    dist = torch.sqrt((pair**2).sum(-1) + 1e-6).amin(dim=(1, 2))

    state = getattr(env, "low_state", None)
    if state is None or asset_cfg.name not in state:
        if state is None:
            env.low_state = {}
        env.low_state[asset_cfg.name] = {
            "given": torch.zeros(num_envs, device=device),
            "last_touch": torch.full_like(step, -1e9),
        }
    prev = env.low_state[asset_cfg.name]

    touched = dist < reach_m
    prev["last_touch"] = torch.where(touched, step, prev["last_touch"])

    if attribution > 0.5:
        fresh_touch = (step - prev["last_touch"]) <= attribution_s / max(1e-6, step_dt)
    else:
        fresh_touch = torch.ones_like(low_now)

    fire = low_now & (prev["given"] < 0.5) & fresh_touch
    prev["given"] = torch.where(fire, torch.ones_like(prev["given"]), prev["given"])
    return fire.float()

# def tryagain(
#         env,
#         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
#         target_body_name: str = "torso_link",
#         sigma: float = 0.3,
# ) -> torch.Tensor:
#     """测试：左手腕离自己躯干越近，得分越高。"""
#     ego_agent = env.scene[asset_cfg.name]
#     torso_idx = ego_agent.body_names.index(target_body_name)
#     l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")

#     torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]
#     wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]

#     dist = torch.norm(wrist_pos - torso_pos, dim=-1)   # [B] 手腕到躯干的距离
#     reward = torch.exp(-dist / sigma)                   # 越近分越高
#     return reward
def complete_punch_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_steps: int = 40,
    v_start_thresh: float = 0.75,
    base_reward: float = 1.0,
    retract_ratio: float = 0.3,
    dist_rescale: bool = True,
    min_dist: float = 0.5,
    max_dist: float = 1.0,
    scale: float = 0.04,
    penalty_shift: float = 1.01,
    # return_debug: bool = False,
    # ) -> torch.Tensor | tuple[torch.Tensor, dict]:
) -> torch.Tensor:
    """Sparse reward for completing a fast out-and-back punch (velocity-based).

    This version implements a speed-window definition (per hand) on the XY plane:

    - We compute XY radial velocity relative to torso:
      ``v_r_xy = dot((v_wrist_xy - v_torso_xy), r_hat_xy)``.
      Positive means moving away from torso (punching out), negative means
      moving towards torso (retracting).

    - Start: ``v_r_xy > v_start_thresh``.
    - During the same time window (<= ``max_steps`` after start), track
      ``max_pos_speed = max(v_r_xy)``.
    - Complete: first time we see retracting strong enough:
      ``(-v_r_xy) >= retract_ratio * max_pos_speed``.

    Reward is emitted once at completion step and then the hand state resets.

    Notes:
    - ``guard_radius`` and ``min_extension`` are kept for backwards
      compatibility and debugging plots, but are not used in the completion
      condition in this speed-based definition.
    """

    device = env.device
    num_envs = env.num_envs

    ego_agent = env.scene[asset_cfg.name]

    torso_idx = ego_agent.body_names.index("torso_link")
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")

    torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]
    torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    if dist_rescale:
        distance_pen = (
            distance_penalty(
                env,
                asset_cfg=asset_cfg,
                min_dist=min_dist,
                max_dist=max_dist,
                scale=scale,
            )
            + penalty_shift
        )

    l_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    r_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    # Radial vectors (XY plane)
    l_vec = l_pos - torso_pos
    r_vec = r_pos - torso_pos
    l_vec_xy = l_vec[:, :2]
    r_vec_xy = r_vec[:, :2]

    # Unit radial directions (XY)
    l_dir_xy = l_vec_xy / (torch.norm(l_vec_xy, dim=-1, keepdim=True) + 1e-6)
    r_dir_xy = r_vec_xy / (torch.norm(r_vec_xy, dim=-1, keepdim=True) + 1e-6)

    # Radial velocity relative to torso on XY plane (remove body translation)
    l_rel_vel = l_vel - torso_vel
    r_rel_vel = r_vel - torso_vel
    l_rel_vel_xy = l_rel_vel[:, :2]
    r_rel_vel_xy = r_rel_vel[:, :2]
    l_radial_vel = torch.sum(l_rel_vel_xy * l_dir_xy, dim=-1)
    r_radial_vel = torch.sum(r_rel_vel_xy * r_dir_xy, dim=-1)

    if not hasattr(env, "punch_state"):
        env.punch_state = {}
    if asset_cfg.name not in env.punch_state:
        env.punch_state[asset_cfg.name] = {
            "phase": torch.zeros(num_envs, 2, device=device, dtype=torch.long),
            "steps": torch.zeros(num_envs, 2, device=device, dtype=torch.long),
            "max_pos_speed": torch.zeros(num_envs, 2, device=device),
        }
    state = env.punch_state[asset_cfg.name]
    phase, steps, max_pos_speed = (
        state["phase"],
        state["steps"],
        state["max_pos_speed"],
    )

    # Helper to process one hand (index 0: left, 1: right)
    def _process_hand(
        radial_vel: torch.Tensor, hand_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hand_phase = phase[:, hand_idx]
        hand_steps = steps[:, hand_idx]
        hand_max_pos = max_pos_speed[:, hand_idx]

        # Start: outward speed above threshold.
        start_mask = (hand_phase == 0) & (radial_vel > v_start_thresh)
        if start_mask.any():
            hand_phase[start_mask] = 1
            hand_steps[start_mask] = 0
            hand_max_pos[start_mask] = radial_vel[start_mask]

        # Update active punches.
        active_mask = hand_phase == 1
        if active_mask.any():
            hand_steps[active_mask] += 1
            # Track maximal positive speed during the window.
            hand_max_pos[active_mask] = torch.maximum(
                hand_max_pos[active_mask], radial_vel[active_mask]
            )

        # Completion: strong enough retract (negative radial speed)
        # within the same time window.
        success_mask = (
            active_mask
            & (radial_vel < 0.0)
            & ((-radial_vel) >= retract_ratio * hand_max_pos)
            & (hand_steps <= max_steps)
        )

        reward = torch.zeros_like(radial_vel)
        if success_mask.any():
            reward[success_mask] = base_reward

        # Timeouts: active too long without completion.
        timeout_mask = active_mask & (hand_steps > max_steps)

        # Reset state for finished (success or timeout) punches.
        reset_mask = success_mask | timeout_mask
        if reset_mask.any():
            hand_phase[reset_mask] = 0
            hand_steps[reset_mask] = 0
            hand_max_pos[reset_mask] = 0.0

        # Write back to global tensors.
        phase[:, hand_idx] = hand_phase
        steps[:, hand_idx] = hand_steps
        max_pos_speed[:, hand_idx] = hand_max_pos
        return reward, start_mask, success_mask

    reward_l, l_start, l_complete = _process_hand(l_radial_vel, hand_idx=0)
    reward_r, r_start, r_complete = _process_hand(r_radial_vel, hand_idx=1)

    # 供 alternating / hand_balance 使用：本步哪只手开始、哪只手完成
    state["l_start"] = l_start
    state["r_start"] = r_start
    state["l_complete"] = l_complete
    state["r_complete"] = r_complete

    total_reward = reward_l + reward_r

    return total_reward * distance_pen if dist_rescale else total_reward


def punch_trajectory_diversity_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_diff_m: float = 0.15,
    temperature: float = 20.0,
    bonus: float = 1.0,
) -> torch.Tensor:
    """出拳轨迹多样性奖励：每完成一次出拳，落点与上一次差异越大，给分越高。

    落点 = 出拳完成那一步，手腕在**躯干坐标系**下的位置 (x, y, z)（与朝向/位置无关，
    只刻画"这一拳打向哪个方位"）。与上一拳落点的欧氏距离 > ``min_diff_m`` 时给满
    ``bonus``，sigmoid 软门保证梯度连续。

    设计取舍：
      - 用"落点"而不是整条轨迹采样：complete_punch 只在完成瞬间发一次信号，记录整
        条轨迹需要额外 phase 缓存，成本高；落点差异已能区分"同角度直拳"与"换方位
        出拳"。
      - 左右手共用一条 last 记录：用户要求"不能和上一次重复"，换一只手本就不同方位，
        天然拿满；同一只手重复同一直拳 → 落点几乎重合 → 拿不到分。
      - 第一拳（无上次记录）只记录、不给分，避免开局白嫖。
      - 回合开始（episode_length_buf==0）清空记录，与 alternating_punch_reward 一致。

    依赖：必须排在 complete_punch_reward 之后（读 punch_state 的 l_complete / r_complete）。
    稀疏项：只在出拳完成那一步非零，其余步返回 0。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or "l_complete" not in state:
        return zero
    l_complete = state["l_complete"]
    r_complete = state["r_complete"]
    complete = l_complete | r_complete

    if not hasattr(env, "punch_div_state"):
        env.punch_div_state = {}
    if ego not in env.punch_div_state:
        env.punch_div_state[ego] = {
            "last_end": torch.full((num_envs, 3), float("nan"), device=device),
            "has_prev": torch.zeros(num_envs, device=device),
        }
    div = env.punch_div_state[ego]

    # 回合开始 → 忘掉上一拳（与 alternating_punch_reward 同口径）
    if hasattr(env, "episode_length_buf"):
        reset = env.episode_length_buf == 0
        div["last_end"][reset] = float("nan")
        div["has_prev"][reset] = 0.0

    agent = env.scene[ego]
    torso_i = agent.body_names.index("torso_link")
    l_wrist_i = agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = agent.body_names.index("right_wrist_yaw_link")

    torso_pos = agent.data.body_pos_w[:, torso_i, :3]
    torso_quat = agent.data.body_quat_w[:, torso_i, :4]

    l_world = agent.data.body_pos_w[:, l_wrist_i, :3]
    r_world = agent.data.body_pos_w[:, r_wrist_i, :3]

    # 躯干系落点：两手都算，complete 时按完成的那只手选
    l_end = quat_apply_inverse(torso_quat, l_world - torso_pos)
    r_end = quat_apply_inverse(torso_quat, r_world - torso_pos)
    cur_end = torch.where(l_complete.unsqueeze(-1), l_end, r_end)

    last = div["last_end"]
    has_prev = div["has_prev"]

    # NaN 安全的距离：上次为 NaN（首拳 / 刚重置）时 diff 置 0
    diff = cur_end - last
    diff = torch.where(torch.isnan(last), torch.zeros_like(diff), diff)
    dist = torch.norm(diff, dim=-1)

    gate = torch.sigmoid((dist - float(min_diff_m)) * float(temperature))
    reward = bonus * complete.float() * has_prev * gate

    # 只在出拳完成时更新落点记录
    div["last_end"] = torch.where(complete.unsqueeze(-1), cur_end, last)
    div["has_prev"] = torch.where(complete, torch.ones_like(has_prev), has_prev)
    return reward


def _asset_body_ids_for_sensor(asset, sensor, body_ids):
    names = _contact_body_names(sensor)
    selected = (
        names[body_ids]
        if isinstance(body_ids, slice)
        else [names[index] for index in body_ids]
    )
    return [asset.body_names.index(name) for name in selected]


def foot_slip_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Penalize foot planar (xy) slip when in contact with the ground"""
    asset = env.scene[asset_cfg.name]
    # extract the used quantities (to enable type-hinting)
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # check if contact force is above threshold
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),
            dim=1,
        )[0]
        > threshold
    )
    # Sensor and articulation body orders can differ after asset import.
    body_ids = _asset_body_ids_for_sensor(
        asset, contact_sensor, sensor_cfg.body_ids
    )
    foot_planar_velocity = torch.linalg.norm(
        asset.data.body_lin_vel_w[:, body_ids, :2], dim=2
    )

    reward = is_contact * foot_planar_velocity
    return torch.sum(reward, dim=1)


def foot_lift_reward(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 0.5,
    min_height: float = 0.02,
    max_height: float = 0.3,
) -> torch.Tensor:
    """
    Reward lifting feet off the ground to encourage proper stepping.
    This helps prevent feet from dragging/sliding on the ground.

    Args:
        contact_threshold: Force threshold below which foot is considered lifted
        min_height: Minimum height above ground to get reward (meters)
        max_height: Height at which reward saturates (meters)
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # Check if foot is in contact with ground
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # For each foot, check if contact force is below threshold (foot is lifted)
    # Shape: [B, num_feet] - True if foot is in contact
    is_contact = (
        torch.max(
            torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1),
            dim=1,
        )[0]
        > contact_threshold
    )
    is_lifted = ~is_contact  # Foot is lifted when NOT in contact

    # Get foot positions (z coordinate is height above ground, assuming ground at z=0)
    body_ids = _asset_body_ids_for_sensor(
        asset, contact_sensor, sensor_cfg.body_ids
    )
    foot_positions = asset.data.body_pos_w[:, body_ids, :]
    foot_heights = foot_positions[:, :, 2]  # [B, num_feet]

    # Reward based on height when foot is lifted
    # Normalize height to [0, 1] range between min_height and max_height
    # Height below min_height gives 0 reward, height at max_height gives 1.0 reward
    height_above_min = torch.clamp(foot_heights - min_height, min=0.0)
    normalized_heights = torch.clamp(
        height_above_min / (max_height - min_height + 1e-6), min=0.0, max=1.0
    )

    # Only give reward when foot is lifted AND above min_height
    # This encourages lifting feet properly instead of dragging them
    height_reward = is_lifted.float() * normalized_heights

    # Sum rewards across all feet (both left and right ankle)
    return torch.sum(height_reward, dim=1)


def alternating_punch_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bonus: float = 1.0,
    require_hit: bool = False,
) -> torch.Tensor:
    """左右手交替**命中**奖励。

    `require_hit=False`（默认，旧行为）：按"出拳动作完成"算，空挥也给钱。
      上一拳是左手命中、这一拳右手命中 → 给 bonus；空挥一次不给钱。
      依赖 offensive_hit_reward_punch 先写入 punch_state 的 l_complete / r_complete。

    `require_hit=True`（需显式开启）：只有真正打中（有效命中）的那一手才算数。
      命中信号优先用裁判口径（referee_hit_reward 写入，无速度门控），
      fallback 到 offensive_hit_reward_punch 写入的带 1.0 m/s 门控版本。

    注意：奖励管理器按列表顺序求值，本项必须排在对应写入者之后。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    state = getattr(env, "punch_state", {}).get(ego)
    if state is None:
        return zero
    if require_hit:
        # 优先裁判口径 per-hand 命中（无速度门控），fallback 到 punch_state
        l_complete, r_complete = _get_per_hand_hits(env, ego)
        if l_complete is None:
            return zero
    else:
        if "l_complete" not in state:
            return zero
        l_complete = state["l_complete"]
        r_complete = state["r_complete"]

    # 统一转 bool：referee 命中是 float（score.float()），punch_state 可能是 float，
    # 下游的位与 & / torch.where 条件需要 bool。>0.5 与 combo 的命中判定一致。
    l_complete = l_complete > 0.5
    r_complete = r_complete > 0.5

    if not hasattr(env, "punch_alt_state"):
        env.punch_alt_state = {}
    if ego not in env.punch_alt_state:
        env.punch_alt_state[ego] = {
            "last": torch.full((num_envs,), -1, device=device, dtype=torch.long)
        }
    last = env.punch_alt_state[ego]["last"]

    # 新回合开始，忘掉上一手
    if hasattr(env, "episode_length_buf"):
        last[env.episode_length_buf == 0] = -1

    # 上次是右手(<last==1>)这次左手完成，或反之 → 交替成功
    alt = (l_complete & (last == 1)) | (r_complete & (last == 0))
    reward = alt.float() * bonus

    # 更新"上一手"（同一只手的连续出拳也会覆盖）
    last = torch.where(l_complete, torch.zeros_like(last), last)
    last = torch.where(r_complete, torch.ones_like(last), last)
    env.punch_alt_state[ego]["last"] = last
    return reward


def combo_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bonus: float = 1.0,
    full_dt_s: float = 0.5,
    window_s: float = 1.0,
    floor_ratio: float = 0.2,
    dt: float = 0.02,
) -> torch.Tensor:
    """连击奖励：两记有效命中的时间间隔越短，给的钱越多。

    系数 = floor_ratio + (1 - floor_ratio) * clamp((window_s - t) / (window_s - full_dt_s), 0, 1)

        t <= full_dt_s            → 1.0     （0.5 秒内补拳，拿满）
        full_dt_s < t < window_s  → 线性衰减
        t >= window_s             → 0       （超过 1 秒算连击断裂，不给钱）

    只认有效命中（优先裁判口径 referee_hit_reward 的 per-hand 命中，无速度门控；
    fallback 到 offensive_hit_reward_punch 写入的带 1.0 m/s 门控版本），空挥一分不给；
    跨左右手算同一条链；第一记命中只建立链条、不付钱（结算的是"间隔"）。
    超过 window_s 没再命中 / 回合重置 / 摔倒 / KO 都会断链。

    命中信号必须排在 referee_hit_reward（或 offensive_hit_reward_punch）之后。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    state = getattr(env, "punch_state", {}).get(ego)
    if state is None:
        return zero

    # 命中信号：优先裁判口径 per-hand（无速度门控），fallback 到 punch_state
    # （offensive_hit_reward_punch 写入的带 1.0 m/s 速度门控版本）。
    l_hit, r_hit = _get_per_hand_hits(env, ego)
    if l_hit is None:
        return zero

    if "combo_t" not in state:
        state["combo_t"] = torch.zeros(num_envs, device=device)
        state["combo_on"] = torch.zeros(num_envs, device=device)

    hit = ((l_hit > 0.5) | (r_hit > 0.5)).float()

    span = max(float(window_s) - float(full_dt_s), 1e-6)
    # 距上一记有效命中的时间（本步命中记为 0，所以先加再按本步是否命中回写）
    t = state["combo_t"] + dt
    coef = float(floor_ratio) + (1.0 - float(floor_ratio)) * torch.clamp(
        (float(window_s) - t) / span, 0.0, 1.0
    )
    # 超窗即断链：地板只在窗口内有效，否则 20% 会一直给下去
    coef = coef * (t <= float(window_s)).float()

    # combo_on=0 表示这一回合还没命中过 → 第一记不付钱
    reward = bonus * hit * state["combo_on"] * coef

    state["combo_t"] = torch.where(
        hit > 0.5, torch.zeros_like(t), torch.clamp(t, max=float(window_s) + dt)
    )
    state["combo_on"] = torch.clamp(state["combo_on"] + hit, max=1.0)
    return reward


def hand_balance_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bonus: float = 1.0,
) -> torch.Tensor:
    """两只手使用均衡：落后那只手只要**开始**出拳就给分（不需打中）。

    动机：单手是局部最优。当惯用手被挡住时，策略宁可僵住也不换手，
    因为"换手"这件事没有任何奖励。本项按本回合内两只手的出拳次数算差额，
    直接给次数少的那只手付钱。

    依赖 complete_punch_reward 先写入 env.punch_state[agent]["l_start"/"r_start"]。
    必须排在其后。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or "l_start" not in state:
        return zero
    l_start, r_start = state["l_start"], state["r_start"]

    if not hasattr(env, "hand_balance_state"):
        env.hand_balance_state = {}
    st = env.hand_balance_state.get(ego)
    if st is None:
        st = {
            "l": torch.zeros(num_envs, device=device),
            "r": torch.zeros(num_envs, device=device),
        }
        env.hand_balance_state[ego] = st
    n_l, n_r = st["l"], st["r"]

    # 新回合清零
    if hasattr(env, "episode_length_buf"):
        fresh = env.episode_length_buf == 0
        n_l[fresh] = 0.0
        n_r[fresh] = 0.0

    total = n_l + n_r + 1.0
    # 落后程度：次数差越大，奖励越高；两条都为零时给 1.0（鼓励先出手）
    deficit_l = torch.clamp(n_r - n_l + 1.0, min=0.0) / total
    deficit_r = torch.clamp(n_l - n_r + 1.0, min=0.0) / total

    reward = torch.where(l_start, deficit_l, zero) + torch.where(
        r_start, deficit_r, zero
    )

    st["l"] = n_l + l_start.float()
    st["r"] = n_r + r_start.float()
    return reward * bonus


def impulse_hit_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    threshold_ns: float = 5.0,
    window_s: float = 0.02,
    vel_threshold: float = 1.0,
    gate_temperature: float = 10.0,
    max_ratio: float = 1.5,
    bonus: float = 1.0,
) -> torch.Tensor:
    """按**官方冲量口径**给分：力 × 20ms 窗口，除以门槛后截断。

    与官方一致：每只手最近 20ms 内的法向冲量 ≥ threshold_ns 才算一次有效命中。
    与官方不同的是：这里给的是**连续值**（impulse/threshold，上限 1.5），
    提供梯度，而不是 0/1 的稀疏奖励。

    速度门控：手腕相对躯干、朝对手躯干方向的投影速度必须超过 vel_threshold，
    防止“贴着推”也被算成重击。
    """
    ego = asset_cfg.name
    opponent = env.get_opponent(ego)
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    # 传感器语义：contact_sensor_{X}_torso 记录的是"别人打 X 的躯干"。
    # 我们要的是"我打对手"，所以必须读对手的传感器（之前读反了）。
    opponent_name = env.get_opponent_id(ego)
    # 躯干 / 头部 / 骨盆三个通道取每只手的最大冲量（头部焊在躯干上，骨盆是独立部位）
    substep_dt = 0.005
    impulse = None
    for part in ("torso", "head", "pelvis"):
        sensor = env.scene.sensors.get(f"contact_sensor_{opponent_name}_{part}")
        if sensor is None or not hasattr(sensor.data, "force_matrix_w"):
            continue
        force = sensor.data.force_matrix_w      # [B, 1, 2, 3] = 目标 / 手 / xyz
        if force.dim() != 4 or force.shape[1:] != (1, 2, 3):
            continue
        history = getattr(sensor.data, "force_matrix_w_history", None)
        if history is not None and history.dim() == 5 and history.shape[1] >= 4:
            # 官方口径：20ms 窗口内的法向冲量 = sum(力 × 子步长)
            recent = torch.norm(history[:, :4, 0], dim=-1)   # [B, 4, 2]
            part_impulse = recent.sum(dim=1) * substep_dt     # [B, 2] N·s
        else:
            part_impulse = torch.norm(force[:, 0], dim=-1) * window_s
        impulse = part_impulse if impulse is None else torch.maximum(impulse, part_impulse)
    if impulse is None:
        return zero

    # 速度门控：手腕朝对手躯干的投影速度
    ego_agent = env.scene[ego]
    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    wrists = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    wrist_vel = ego_agent.data.body_vel_w[
        :, [ego_agent.body_names.index(n) for n in wrists], :3
    ] - ego_torso_vel[:, None, :]                         # [B, 2, 3]
    wrist_pos = ego_agent.data.body_pos_w[
        :, [ego_agent.body_names.index(n) for n in wrists], :3
    ]
    tgt_idx = opponent.body_names.index(target_body_name)
    tgt_pos = opponent.data.body_pos_w[:, tgt_idx, :3]     # [B, 3]
    diff = tgt_pos[:, None, :] - wrist_pos                # [B, 2, 3]
    dist = torch.norm(diff, dim=-1) + 1e-6
    proj = torch.sum(wrist_vel * (diff / dist.unsqueeze(-1)), dim=-1)  # [B, 2]
    gate = torch.sigmoid((proj - vel_threshold) * gate_temperature)

    # max_ratio 决定"多重才拿满额"：1.5 = 7.5 N·s 封顶（旧默认），
    # 4.0 = 20 N·s 才封顶。动作空间实测能打出 19.57 N·s，旧封顶等于不奖励重拳。
    shaped = torch.clamp(impulse / threshold_ns, 0.0, max_ratio) * gate
    return shaped.max(dim=1).values * bonus


def left_hand_shaping(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 1.0,
    window_s: float = 0.02,
    vel_threshold: float = 0.5,
    gate_temperature: float = 10.0,
    min_impulse_ns: float = 0.0,
    hand: str = "left",
    bonus: float = 1.0,
) -> torch.Tensor:
    """左手接触的形状奖励：左手打到对手躯干或头，按 20ms 冲量连续给分。

    动机：atk 线五场实战左手 **0 次接触**，而判分门槛 5 N·s 太稀，
    左手拿不到任何梯度，于是永远停在"没用的第二只手"。

    与判分的分工：
      - 判分仍是 5 N·s（不改规则）；
      - 本项把门槛降到 1 N·s，**只认左手接触**，给"把左手伸出去"这一步连续梯度。

    防刷分：
      - 空挥拿不到（必须真的产生接触力）；
      - 再叠一道"左手确实在快速向前运动"的门控，防止靠贴住对手蹭分。

    两段式用法：
      - `min_impulse_ns=0`（默认）：只要碰到就给分，用来"把左手叫醒"；
      - `min_impulse_ns=5.0`：**只有冲量到 5 N·s 才给分**，用来"把左手打重"，
        此时 1-5 N·s 的轻碰一分不给（配合 threshold_ns=5，满分在 5 N·s 处）。
    """
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    opponent = env.get_opponent(ego)
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    # hand="left" → 传感器 hand 维第 0 列；"right" → 第 1 列（槽位按 ("left","right") 建）
    side = 0 if hand.startswith("l") else 1
    impulse = None
    for part in ("torso", "head", "pelvis"):
        sensor = env.scene.sensors.get(f"contact_sensor_{opponent_name}_{part}")
        if sensor is None or not hasattr(sensor.data, "force_matrix_w"):
            continue
        force = sensor.data.force_matrix_w
        if force.dim() != 4 or force.shape[1:] != (1, 2, 3):
            continue
        history = getattr(sensor.data, "force_matrix_w_history", None)
        substep_dt = 0.005
        if history is not None and history.dim() == 5 and history.shape[1] >= 4:
            recent = torch.norm(history[:, :4, 0], dim=-1)   # [B, 4, 2]
            hand_impulse = recent.sum(dim=1) * substep_dt     # [B, 2]
        else:
            hand_impulse = torch.norm(force[:, 0], dim=-1) * window_s
        one_hand = hand_impulse[:, side]
        impulse = one_hand if impulse is None else torch.maximum(impulse, one_hand)

    if impulse is None:
        return zero

    # 速度门控：该手腕相对躯干、朝对手躯干方向的投影速度
    ego_agent = env.scene[ego]
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    wrist_idx = ego_agent.body_names.index(f"{hand}_wrist_yaw_link")
    wrist_vel = ego_agent.data.body_vel_w[:, wrist_idx, :3] - torso_vel
    wrist_pos = ego_agent.data.body_pos_w[:, wrist_idx, :3]
    tgt_idx = opponent.body_names.index("torso_link")
    tgt_pos = opponent.data.body_pos_w[:, tgt_idx, :3]
    diff = tgt_pos - wrist_pos
    dist = torch.norm(diff, dim=-1) + 1e-6
    proj = torch.sum(wrist_vel * (diff / dist.unsqueeze(-1)), dim=-1)
    gate = torch.sigmoid((proj - vel_threshold) * gate_temperature)

    shaped = torch.clamp(impulse / threshold_ns, 0.0, 1.5) * gate
    if min_impulse_ns > 0.0:
        shaped = shaped * (impulse >= min_impulse_ns).float()
    return shaped * bonus


def pelvis_hit_diag(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 5.0,
    window_s: float = 0.02,
    vel_threshold: float = 1.0,
    gate_temperature: float = 10.0,
) -> torch.Tensor:
    """诊断：对手骨盆受到的 20ms 冲量 / 判分门槛（0-1.5），只为在日志里看见骨盆命中。"""
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)
    sensor = env.scene.sensors.get(f"contact_sensor_{opponent_name}_pelvis")
    if sensor is None or not hasattr(sensor.data, "force_matrix_w"):
        return zero
    force = sensor.data.force_matrix_w
    if force.dim() != 4 or force.shape[1:] != (1, 2, 3):
        return zero
    history = getattr(sensor.data, "force_matrix_w_history", None)
    if history is not None and history.dim() == 5 and history.shape[1] >= 4:
        impulse = torch.norm(history[:, :4, 0], dim=-1).sum(dim=1) * 0.005
    else:
        impulse = torch.norm(force[:, 0], dim=-1) * window_s
    return torch.clamp(impulse / threshold_ns, 0.0, 1.5).amax(dim=-1)


def left_hook_shaping(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bonus: float = 1.0,
    hit_bonus: float = 0.0,
    out_lat: float = 0.12,
    fwd_x: float = 0.15,
    inward_speed: float = 0.40,
    push_speed: float = 0.50,
    reach_m: float = 1.10,
    temperature: float = 10.0,
) -> torch.Tensor:
    """左钩拳形状奖励：奖励左手"从身体左外侧向内抡进来"的挥击路径。

    动机：直拳式的"左手朝对手方向有速度"会把左手练成右手的镜像平推；
    实战要的是从左侧外线绕进来打头/侧腹的钩拳。两者用几何区分。

    在**躯干坐标系**里判定（躯干朝向: x 前、z 上；"左"轴由左右肩实际位置算出，
    这样不依赖任何四元数符号约定）：

      外侧  : p_lat > out_lat          手在身体左侧外面（不是从胸前推出去）
      前伸  : p_fwd > fwd_x            手已在躯干前方
      内收  : -v_lat > inward_speed    正从外侧扫向中线  ← 钩拳的核心
      前扫  : v_fwd > push_speed       同时向对手方向推进
      够得着: 腕到对手躯干 < reach_m    防空挥

    五道门都用 sigmoid 软门相乘 → 连续梯度，不是只在命中时才有信号。
    `hit_bonus>0` 时额外对左手有效命中（punch_state 的 l_hit）给一份；
    那需要排在 offensive_hit_reward_punch 之后。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    agent = env.scene[ego]
    opponent = env.get_opponent(ego)
    data = agent.data

    torso_i = agent.body_names.index("torso_link")
    l_wrist_i = agent.body_names.index("left_wrist_yaw_link")
    l_sh_i = agent.body_names.index("left_shoulder_roll_link")
    r_sh_i = agent.body_names.index("right_shoulder_roll_link")
    opp_torso_i = opponent.body_names.index("torso_link")

    torso_pos = data.body_pos_w[:, torso_i, :3]
    torso_vel = data.body_vel_w[:, torso_i, :3]
    torso_quat = data.body_quat_w[:, torso_i, :4]

    wrist_pos = data.body_pos_w[:, l_wrist_i, :3]
    wrist_vel = data.body_vel_w[:, l_wrist_i, :3] - torso_vel

    # 躯干坐标系下的位置/速度（前 = x 分量）
    p = quat_apply_inverse(torso_quat, wrist_pos - torso_pos)
    v = quat_apply_inverse(torso_quat, wrist_vel)

    # "左"方向由左右肩的实际连线给出（单位向量，含正确的符号）
    left_axis = data.body_pos_w[:, l_sh_i, :3] - data.body_pos_w[:, r_sh_i, :3]
    left_axis = left_axis / left_axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    left_axis = quat_apply_inverse(torso_quat, left_axis)

    p_lat = torch.sum(p * left_axis, dim=-1)
    v_lat = torch.sum(v * left_axis, dim=-1)

    # 腕到对手躯干的距离
    opp_torso = opponent.data.body_pos_w[:, opp_torso_i, :3]
    reach = torch.norm(wrist_pos - opp_torso, dim=-1)

    def _gate(x):
        return torch.sigmoid(temperature * x)

    gate = (
        _gate(p_lat - out_lat)
        * _gate(p[:, 0] - fwd_x)
        * _gate(-v_lat - inward_speed)
        * _gate(v[:, 0] - push_speed)
        * _gate(reach_m - reach)
    )

    shaped = gate * bonus

    if hit_bonus > 0.0:
        state = getattr(env, "punch_state", {}).get(ego)
        if state is not None and "l_hit" in state:
            shaped = shaped + hit_bonus * (state["l_hit"] > 0.5).float()

    return shaped


def engagement_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stand_off_m: float = 1.05,
    sigma_m: float = 0.30,
    bonus: float = 1.0,
    hit_gate: bool = False,
    hit_floor: float = 1.0,
) -> torch.Tensor:
    """贴近奖励：站在"拳头够得着"的距离就给分。

    动机：奖励表里没有任何一项要求"必须靠近"。绕圈时 facing 照拿、惩罚不触发，
    策略会收敛到"保持距离、永不出手"的零风险解。本项直接为占据打击范围付钱。

    stand_off_m 是期望的对峙距离（略大于臂展），sigma_m 控制容忍度。

    hit_gate / hit_floor（2026-11-27）：防"停在打击范围边缘空挥刷分"。
    实测 sigma=0.60 时 [0.7,1.15]m 全是 >0.78 的高分平原，agent 会停在 ~1.0m
    全程领 ~0.9/步却不命中（占 task_reward 27% 的死平常数）。开启后：
        rew = proximity * (hit_floor + (1 - hit_floor) * hit)
    - hit_floor（默认 1.0 = 旧行为）：没命中时仍保留这部分 proximity，保住
      "靠近"的梯度，避免早期命中率≈0 时奖励塌成 0、退回永不出手的零风险解。
    - 剩余 (1 - hit_floor) 只在有效命中帧给付，命中信号读 punch_state[ego]["hit"]
      （由注册在前的 offensive_hit_reward_punch 同一步写入，weight=0 也照常执行）。
    建议 hit_floor=0.3：空挥帧 proximity 砍到 30%，命中帧拿满，拉开 3 倍以上差距。
    """
    ego = asset_cfg.name
    opponent = env.get_opponent(ego)
    agent, opp = env.scene[ego], opponent
    device, num_envs = env.device, env.num_envs

    torso_i = agent.body_names.index("torso_link")
    opp_i = opp.body_names.index("torso_link")
    delta = agent.data.body_pos_w[:, torso_i, :2] - opp.data.body_pos_w[:, opp_i, :2]
    dist = torch.norm(delta, dim=-1)

    proximity = torch.exp(-torch.square((dist - stand_off_m) / sigma_m))

    if hit_gate:
        state = getattr(env, "punch_state", {}).get(ego)
        if state is not None and "hit" in state:
            hit = state["hit"]  # [B] float {0,1}，offensive_hit_reward_punch 写入
        else:
            hit = torch.zeros(num_envs, device=device)
        gate = hit_floor + (1.0 - hit_floor) * hit
        return proximity * gate * bonus

    return proximity * bonus


def flank_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    origin_body_name: str = "torso_link",
    min_dist: float = 0.4,
    max_dist: float = 1.5,
    edge_m: float = 0.0,
    angle_cap: float = 0.0,
    min_opp_pelvis_z: float = 0.0,
    min_forward_2d: float = 0.0,
    bonus: float = 1.0,
) -> torch.Tensor:
    """绕侧/绕背奖励：鼓励 ego 占据对手的侧身或背身角度。

    动机（Trae.md §2.4 / deepseek §13.4 ④）：
      正对对手时对方护架/前手挡在前面，右手出拳被挡，转化率低。
      绕到侧身/背身时对手正面防御失效，出拳角度打开、命中率上升。
      本项给"占据角度"本身付钱，配合 referee_score（打中才是真得分）。

    几何：
      cos_angle = dot(对手前向_2d, (ego - 对手位置)_2d 归一化)
        ego 在对手正前方: cos≈+1 → 奖励 0
        ego 在对手侧身:   cos≈ 0 → 奖励 0.5
        ego 在对手背身:   cos≈-1 → 奖励 1.0
      只在 [min_dist, max_dist] 内给分：太近已贴身不需要绕，太远绕了也没意义。

    原点/朝向用哪个刚体（2026-11-18 实测结论，见 analysis/flank-reward-review-1118.md）：
      body_pos_w 是 MuJoCo 的 xpos（刚体坐标系原点），**不是质心/网格中心**。
      torso_link 的原点就在 waist_pitch 关节处，与 pelvis 原点在 2D 上只差
      约 5 mm（实测 replay 中 ≥0.4 m 距离帧：均值 5 mm、最大 1.6 cm），
      且弯腰是绕该点旋转，原点不随前倾平移。因此"torso 原点 + pelvis 朝向"
      与"pelvis 原点 + pelvis 朝向"在真实数据上的奖励差只有 0.0001–0.0007，
      不存在"前倾对手方位判反"；把朝向换成 torso_quat 反而会因为对手
      waist_yaw（实测 ±30°）把对手自身扭腰算成 ego 的绕侧收益（均值 +0.03，
      是原点误差的 40 倍），自博弈下双向付费。故默认沿用 root_quat +
      torso 原点；需要实验时可传 origin_body_name="pelvis" 统一到 root。

    与 facing_reward 的关系：两者是**独立相加**的两项，不是相乘——
      facing 管"ego 面朝对手"，flank 管"ego 站在对手的哪个方位"。
      （旧注释写的"两者相乘"与实现不符，已更正。）

    新增安全参数（默认值 = 旧行为，不影响已冻结的配方）：
      edge_m:        >0 时在 max_dist 附近做线性软过渡（max_dist±edge_m，
                     中点 50%），避免策略贴着硬门限站桩。
      angle_cap:     >0 时把角度奖励上限钳到该值（正背身不再比侧身贵）。
      min_opp_pelvis_z: >0 时要求对手骨盆高度≥该值才给分（防倒地白拿）。
      min_forward_2d:   >0 时要求对手 2D 前向分量≥该值才给分
                     （对手趴地时前向近竖直，2D 投影退化，old 代码会白送 0.5）。
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    ego_pos = ego_agent.data.root_pos_w
    opp_quat = opponent_agent.data.root_quat_w
    if origin_body_name in ("pelvis", "root"):
        opp_pos = opponent_agent.data.root_pos_w
    else:
        opp_idx = opponent_agent.body_names.index(origin_body_name)
        opp_pos = opponent_agent.data.body_pos_w[:, opp_idx]

    # 对手前向（世界系）：local +x 是前向（与 facing_reward 一致）
    fwd = torch.zeros_like(ego_pos)
    fwd[..., 0] = 1.0
    opp_forward = quat_apply(opp_quat, fwd)

    # 对手 → ego 方向（2D）
    to_ego = ego_pos - opp_pos
    to_ego[..., 2] = 0.0
    opp_forward_2d = opp_forward.clone()
    opp_forward_2d[..., 2] = 0.0

    eps = 1e-6
    to_ego_n = torch.nn.functional.normalize(to_ego, dim=-1, eps=eps)
    opp_fwd_n = torch.nn.functional.normalize(opp_forward_2d, dim=-1, eps=eps)

    cos_angle = torch.sum(opp_fwd_n * to_ego_n, dim=-1)
    # 映射：front(+1)→0, side(0)→0.5, back(-1)→1
    angle_rew = (1.0 - cos_angle) * 0.5
    if float(angle_cap) > 0.0:
        angle_rew = angle_rew.clamp(max=float(angle_cap))

    # 距离门控
    dist = torch.norm((ego_pos - opp_pos)[..., :2], dim=-1)
    if float(edge_m) > 0.0:
        edge = float(edge_m)
        far_gate = ((float(max_dist) + edge - dist) / (2.0 * edge)).clamp(0.0, 1.0)
        gate = (dist >= float(min_dist)).float() * far_gate
    else:
        gate = ((dist >= float(min_dist)) & (dist <= float(max_dist))).float()

    if float(min_opp_pelvis_z) > 0.0:
        gate = gate * (opponent_agent.data.root_pos_w[:, 2] >= float(min_opp_pelvis_z)).float()
    if float(min_forward_2d) > 0.0:
        fwd_norm = torch.norm(opp_forward_2d, dim=-1)
        gate = gate * (fwd_norm >= float(min_forward_2d)).float()

    return angle_rew * gate * bonus


def stall_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    interval_s: float = 5.0,     # 每 5 秒没打中就罚一次
    amount: float = 150.0,       # 每次罚多少（已含渐进倍率前）
    dt: float = 0.02,
    prefer_referee: bool = True,
) -> torch.Tensor:
    """僵持惩罚：超过 interval_s 没有有效命中，扣分。越久不打罚越重。

    命中口径（2026-11-18 修）：
      旧版只读 offensive_hit_reward_punch 写的 punch_state["hit"]，那是
      **1 m/s 速度门控的旧口径**，慢压命中（法向冲量够但拳速低）不算命中，
      会把慢压流的计时器一直点着误罚。现在优先读 referee_hit_reward 写入
      env.referee_state[agent]["hit"]（官方法向冲量+200ms 冷却口径）；
      只有该通道不存在（旧配方没开 referee_score_reward）时才退回旧口径。

    注册顺序：referee_score_reward 在前，stall_penalty 在末尾，读取的是
    本控制步刚算出的 referee 命中。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    hit = None
    if prefer_referee:
        ref_state = getattr(env, "referee_state", {}).get(ego)
        if ref_state is not None and "hit" in ref_state:
            hit = ref_state["hit"] > 0.5

    state = getattr(env, "punch_state", {}).get(ego)
    if hit is None:
        if state is None or "hit" not in state:
            return zero
        hit = state["hit"] > 0.5

    # 计时器（放在 punch_state 里 → 回合重置自动清零；
    # 若配方没注册旧 punch 通道则退回 env.stall_state，同样由 reset_punch_state 清）
    if state is None:
        stall_states = getattr(env, "stall_state", None)
        if stall_states is None:
            env.stall_state = {}
            stall_states = env.stall_state
        state = stall_states.setdefault(ego, {})
    if "stall_t" not in state:
        state["stall_t"] = torch.zeros(num_envs, device=device)
        state["stall_n"] = torch.zeros(num_envs, device=device)
    t = state["stall_t"]
    n = state["stall_n"]

    # 打中就清零，否则累加
    t = torch.where(hit, torch.zeros_like(t), t + dt)
    n = torch.where(hit, torch.zeros_like(n), n)

    trigger = t >= interval_s

    # 渐进：第 1 次 ×1，第 2 次 ×2，第 3 次起 ×3
    factor = torch.clamp(torch.pow(torch.full_like(n, 2.0), n), max=3.0)
    reward = -amount * factor * trigger.float()

    t = torch.where(trigger, t - interval_s, t)
    n = n + trigger.float()
    state["stall_t"] = t
    state["stall_n"] = n

    return reward




def score_diff_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    window_steps: int = 50,
    amount: float = 2.0,
) -> torch.Tensor:
    """每秒结算的比分差奖励：奖励"这一秒打得比对手多"。

    和 stall_penalty 的区别：
      - stall 只看我方有没有命中，双方都不得分也罚；
      - 本项看差值（我方命中 − 对手命中），0:0 不给分也不罚。

    为什么按秒结算：gamma=0.99 时 50Hz 的视野只有约 2 秒，
    60 秒的胜负折扣到零。把长周期目标切成 1 秒一片，信号就落在视野内了。

    依赖 offensive_hit_reward_punch 写 state["hit"]、
         defensive_hit_penalty_punch 写 state["hit_taken"]。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or "hit" not in state:
        return zero

    if "sd_our" not in state:
        state["sd_our"] = torch.zeros(num_envs, device=device)
        state["sd_them"] = torch.zeros(num_envs, device=device)
        state["sd_n"] = torch.zeros(num_envs, device=device)

    our = state["sd_our"] + state["hit"].float()
    them = state["sd_them"] + state.get("hit_taken", zero).float()
    n = state["sd_n"] + 1.0

    due = n >= float(window_steps)
    # 结算：出窗口的奖励差，然后清零
    reward = torch.where(due, amount * (our - them), torch.zeros_like(our))

    state["sd_our"] = torch.where(due, torch.zeros_like(our), our)
    state["sd_them"] = torch.where(due, torch.zeros_like(them), them)
    state["sd_n"] = torch.where(due, torch.zeros_like(n), n)
    return reward



def hand_hit_diag(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hand: str = "left",
) -> torch.Tensor:
    """诊断用：分别输出左右手的有效命中次数（权重 1 时指标 = 命中率 × 0.02）。

    只用来判断"左手到底有没有打中过"，确认后可以删掉。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    key = "l_hit" if hand.startswith("l") else "r_hit"   # 字典里是 l_hit / r_hit
    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or key not in state:
        return torch.zeros(num_envs, device=device)
    return state[key].float()


def punch_start_diag(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hand: str = "left",
) -> torch.Tensor:
    """诊断用：左手/右手的出拳启动次数（比命中密得多，适合判断偏好变化）。

    依赖 complete_punch_reward 写 state["l_start"] / state["r_start"]。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    key = "l_start" if hand.startswith("l") else "r_start"
    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or key not in state:
        return torch.zeros(num_envs, device=device)
    return state[key].float()


def head_hit_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "head_link",
    threshold_ns: float = 5.0,
    window_s: float = 0.02,
    vel_threshold: float = 1.0,
    bonus: float = 1.0,
) -> torch.Tensor:
    """头部命中奖励：用对手的 head 传感器读"我的手打在他头上"的冲量。

    官方判分认头（evaluation/runtime/hand_hit_rules.target_part），
    训练原来只检测 torso_link，打头等于白打。本项补上这条渠道。

    传感器语义与躯干一致：contact_sensor_{X}_head 记录"别人打 X 的头"，
    所以这里读对手的 head 传感器。
    """
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    sensor = env.scene.sensors.get(f"contact_sensor_{opponent_name}_head")
    if sensor is None or not hasattr(sensor.data, "force_matrix_w"):
        return zero
    force = sensor.data.force_matrix_w          # [B, 1, 2, 3] = 目标 / 手 / xyz
    if force.dim() != 4 or force.shape[1:] != (1, 2, 3):
        return zero

    # 官方口径：20ms 窗口内的法向冲量 = sum(力 × 子步长)，与 impulse_hit_reward 一致。
    # 原来用"单个 5ms 子步的力 × 0.02"高估 4 倍，轻碰就能拿满分。
    substep_dt = 0.005
    history = getattr(sensor.data, "force_matrix_w_history", None)
    if history is not None and history.dim() == 5 and history.shape[1] >= 4:
        recent = torch.norm(history[:, :4, 0], dim=-1)   # [B, 4, 2]
        impulse = recent.sum(dim=1) * substep_dt          # [B, 2] N·s
    else:
        hand_force = torch.norm(force[:, 0], dim=-1)      # 回退：[B, 2]
        impulse = hand_force * window_s

    # 速度门控：手腕相对躯干的运动速度（head_link 不在 body_names 里，
    # 拿不到头的位置，改用"手确实在快速运动"来排除贴着推）
    ego_agent = env.scene[ego]
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    wrist_idx = [
        ego_agent.body_names.index(n)
        for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")
    ]
    wrist_vel = ego_agent.data.body_vel_w[:, wrist_idx, :3] - torso_vel[:, None, :]
    speed = wrist_vel.norm(dim=-1)                    # [B, 2]
    gate = torch.sigmoid((speed - vel_threshold) * 10.0)

    shaped = torch.clamp(impulse / threshold_ns, min=0.0, max=1.5) * gate
    return shaped.max(dim=1).values * bonus


def head_hit_diag(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold_ns: float = 5.0,
    window_s: float = 0.02,
) -> torch.Tensor:
    """诊断：我方手打到对手头部且冲量过 5 N·s。"""
    ego = asset_cfg.name
    opponent_name = env.get_opponent_id(ego)
    sensor = env.scene.sensors.get(f"contact_sensor_{opponent_name}_head")
    if sensor is None or not hasattr(sensor.data, "force_matrix_w"):
        return torch.zeros(env.num_envs, device=env.device)
    impulse = sensor.data.force_matrix_w[:, 0].norm(dim=-1) * window_s
    return (impulse >= threshold_ns).float().max(dim=1).values


# ---------------------------------------------------------------------------
# ko_setup_reward (2026-11-18): 条件化 KO shaping
#
# 核心思想：KO 不是"推倒对手"的单一动作，而是"看对手状态 → 出对应拳法"的条件策略。
# 三条分支：
#   ① 对手蹲着 (torso_z < crouch_z)  → 上钩拳（从下往上打下巴）
#   ② 对手倾斜 (uprightness < tilt_upright) → 终结 cross（补一拳带走）
#   ③ 近身 (dist < close_dist) → body hook（削体力）
#
# 每条分支 = opponent 状态门控 × 拳法几何门控 × 可选 hit_bonus
# 拳法门控用 left_hook_shaping 的范式：躯干坐标系 + sigmoid 软门 × N 道
# ---------------------------------------------------------------------------

def ko_setup_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    weight: float = 0.8,
    # --- 对手状态门控阈值 ---
    crouch_z: float = 0.65,           # 对手 torso z 低于此值 = 蹲
    tilt_upright: float = 0.74,        # 对手 uprightness 低于此值 = 倾斜 (>15°)
    close_dist: float = 0.80,          # 双方躯干 2D 距离低于此值 = 近身
    # --- 三条分支的 hit_bonus ---
    uppercut_bonus: float = 15.0,      # 蹲姿上钩命中 +15
    finishing_bonus: float = 25.0,      # 倾斜终结命中 +25
    body_hook_bonus: float = 10.0,      # 近身 body hook 命中 +10
    # --- 拳法 shaping 强度 ---
    shaping_temp: float = 10.0,        # sigmoid 温度
    shaping_bonus: float = 1.0,        # 每道门连续 reward 上限
    # --- floor_height ---
    floor_height: float = 0.03,
) -> torch.Tensor:
    """条件化 KO shaping：看对手姿态出对应拳法。

    三条分支**互斥 + 优先级**：倾斜 > 蹲姿 > 近身。
    同一时刻只有最高优先级的分支生效，避免多门叠加稀释梯度。
    每条分支 = opponent 状态门（sigmoid 软门） × 拳法几何门（sigmoid 软门 × N） × hit_bonus（稀疏）。
    """
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    agent = env.scene[ego]
    opponent = env.get_opponent(ego)
    data = agent.data
    opp_data = opponent.data

    torso_i = agent.body_names.index("torso_link")
    l_wrist_i = agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = agent.body_names.index("right_wrist_yaw_link")
    opp_torso_i = opponent.body_names.index("torso_link")

    # --- 对手状态 ---
    opp_torso_pos = opp_data.body_pos_w[:, opp_torso_i, :3]
    opp_torso_z = opp_torso_pos[:, 2] - floor_height

    opp_torso_quat = opp_data.body_quat_w[:, opp_torso_i, :4]
    up = torch.tensor([0, 0, 1], dtype=torch.float, device=device).repeat(num_envs, 1)
    opp_up = quat_apply(opp_torso_quat, up)[:, 2]  # uprightness ∈ [0, 1]

    ego_torso_pos = data.body_pos_w[:, torso_i, :3]
    dist_2d = torch.norm(ego_torso_pos[:, :2] - opp_torso_pos[:, :2], dim=-1)

    # --- 拳法数据（躯干坐标系）---
    torso_pos = data.body_pos_w[:, torso_i, :3]
    torso_vel = data.body_vel_w[:, torso_i, :3]
    torso_quat = data.body_quat_w[:, torso_i, :4]

    l_wrist_pos = data.body_pos_w[:, l_wrist_i, :3]
    l_wrist_vel = data.body_vel_w[:, l_wrist_i, :3] - torso_vel
    r_wrist_pos = data.body_pos_w[:, r_wrist_i, :3]
    r_wrist_vel = data.body_vel_w[:, r_wrist_i, :3] - torso_vel

    l_p = quat_apply_inverse(torso_quat, l_wrist_pos - torso_pos)
    l_v = quat_apply_inverse(torso_quat, l_wrist_vel)
    r_p = quat_apply_inverse(torso_quat, r_wrist_pos - torso_pos)
    r_v = quat_apply_inverse(torso_quat, r_wrist_vel)

    # --- hit 状态（offensive_hit_reward_punch 写入 punch_state）---
    punch_state = getattr(env, "punch_state", {}).get(ego, {})
    l_hit = (punch_state.get("l_hit", torch.zeros(num_envs, device=device)) > 0.5).float()
    r_hit = (punch_state.get("r_hit", torch.zeros(num_envs, device=device)) > 0.5).float()

    def _gate(x):
        return torch.sigmoid(shaping_temp * x)

    total = zero.clone()

    # =============================================================
    # 分支 ①：对手蹲着 → 上钩拳（向上出拳，打下巴）
    # 条件门：opp_torso_z < crouch_z（越低门越大）
    # 拳法门：腕起始位置低 + 向上速度大 + 在躯干前方
    # =============================================================
    crouch_cond = _gate(crouch_z - opp_torso_z)  # z 越低，cond 越大

    def _uppercut_shaping(p, v):
        # p = 腕相对躯干的位置（躯干坐标系）
        # v = 腕相对躯干的速度（躯干坐标系）
        low_start = _gate(0.10 - p[:, 2])          # 拳起始低（躯干 z 附近或以下）
        up_speed = _gate(v[:, 2] - 0.60)            # 向上速度 ≥ 0.6
        fwd_pos = _gate(p[:, 0] - 0.10)             # 在躯干前方
        close_reach = _gate(0.90 - torch.norm(p, dim=-1))  # 别太远
        return low_start * up_speed * fwd_pos * close_reach

    l_up_shaped = _uppercut_shaping(l_p, l_v) * crouch_cond * shaping_bonus
    r_up_shaped = _uppercut_shaping(r_p, r_v) * crouch_cond * shaping_bonus

    l_up_hit = l_hit * crouch_cond * uppercut_bonus * (l_up_shaped > 0.05).float()
    r_up_hit = r_hit * crouch_cond * uppercut_bonus * (r_up_shaped > 0.05).float()

    # =============================================================
    # 分支 ②：对手倾斜 → 终结 cross（全力前冲直拳）
    # 条件门：opp_up < tilt_upright（越倾斜门越大）
    # 拳法门：前向速度大 + 手在躯干高度 + 够远（终结拳要打出距离）
    # =============================================================
    tilt_cond = _gate(tilt_upright - opp_up)

    def _finishing_shaping(p, v):
        fwd_speed = _gate(v[:, 0] - 1.0)            # 前向速度 ≥ 1.0（比普通 punch 快）
        at_height = _gate(0.15 - torch.abs(p[:, 2] - 0.05))  # 在躯干中上部高度
        fwd_pos = _gate(p[:, 0] - 0.20)             # 已经前伸
        return fwd_speed * at_height * fwd_pos

    l_fin_shaped = _finishing_shaping(l_p, l_v) * tilt_cond * shaping_bonus
    r_fin_shaped = _finishing_shaping(r_p, r_v) * tilt_cond * shaping_bonus

    l_fin_hit = l_hit * tilt_cond * finishing_bonus * (l_fin_shaped > 0.05).float()
    r_fin_hit = r_hit * tilt_cond * finishing_bonus * (r_fin_shaped > 0.05).float()

    # =============================================================
    # 分支 ③：近身 → body hook（削体力的侧腹拳）
    # 条件门：dist_2d < close_dist
    # 拳法门：侧向速度大（向内扫） + 在躯干中部高度 + 前向推进
    # =============================================================
    close_cond = _gate(close_dist - dist_2d)

    def _body_hook_shaping(p, v, side_sign):
        # side_sign: -1 for left hook (从左扫向右), +1 for right hook
        # 左侧向扫向右 = -v_lat > inward_speed（和 left_hook 一样）
        inward = _gate(-side_sign * v[:, 1] - 0.35)   # 向内扫速度
        at_body = _gate(0.20 - torch.abs(p[:, 2] + 0.05))  # 在躯干中下部（稍低一点打 body）
        fwd_push = _gate(v[:, 0] - 0.30)              # 向前推进
        return inward * at_body * fwd_push

    # 左手 body hook：从左向右扫 → side_sign = -1
    l_bh_shaped = _body_hook_shaping(l_p, l_v, side_sign=-1) * close_cond * shaping_bonus
    # 右手 body hook：从右向左扫 → side_sign = +1
    r_bh_shaped = _body_hook_shaping(r_p, r_v, side_sign=+1) * close_cond * shaping_bonus

    l_bh_hit = l_hit * close_cond * body_hook_bonus * (l_bh_shaped > 0.05).float()
    r_bh_hit = r_hit * close_cond * body_hook_bonus * (r_bh_shaped > 0.05).float()

    # =============================================================
    # 互斥优先级：倾斜 > 蹲姿 > 近身
    # 用 sigmoid 软门做互斥：高优先级 cond 大时压低低优先级
    # =============================================================
    # tilt 优先级最高 → tilt_cond 大时压低 crouch_cond
    crouch_adj = crouch_cond * (1.0 - tilt_cond)
    # tilt 或 crouch 大时压低 close_cond
    close_adj = close_cond * (1.0 - torch.maximum(tilt_cond, crouch_adj))

    # 重新计算 shaping（用调整后的 cond）
    total = (
        (l_up_shaped + r_up_shaped) * (crouch_adj / (crouch_cond + 1e-8))
      + (l_fin_shaped + r_fin_shaped)
      + (l_bh_shaped + r_bh_shaped) * (close_adj / (close_cond + 1e-8))
      + l_up_hit + r_up_hit
      + l_fin_hit + r_fin_hit
      + l_bh_hit + r_bh_hit
    )

    return total * weight


# ---------------------------------------------------------------------------
# block_reward (2026-11-18): 条件化防御
#
# 核心思想：看对手拳怎么来的 → 用对应手防。三条互斥分支：
#   ① 对手右手出拳 → 我左手抬起来挡（他右边=我左边）
#   ② 对手左手出拳 → 我右手抬起来挡
#   ③ 对手近身 body shot → 收肘护躯干
#
# 每条 = opponent 出拳门（start 状态 + 手腕速度）× 我方防御门（躯干坐标系）
# shaping 每步连续，save_bonus 稀疏（防住没被打中）
# ---------------------------------------------------------------------------

def block_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    weight: float = 1.0,
    punch_start_vel: float = 0.6,
    block_temp: float = 8.0,
    head_block_x_min: float = 0.15,
    head_block_z_min: float = 0.0,
    body_block_z_low: float = -0.10,
    body_block_z_high: float = 0.15,
    body_close_dist: float = 0.80,
    block_shaping: float = 1.0,
    save_bonus: float = 5.0,
) -> torch.Tensor:
    """条件化防御 reward：看对手拳方向用对应手防。"""
    ego = asset_cfg.name
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    agent = env.scene[ego]
    opponent = env.get_opponent(ego)
    data = agent.data
    opp_data = opponent.data

    torso_i = agent.body_names.index("torso_link")
    l_wrist_i = agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = agent.body_names.index("right_wrist_yaw_link")
    opp_l_wrist_i = opponent.body_names.index("left_wrist_yaw_link")
    opp_r_wrist_i = opponent.body_names.index("right_wrist_yaw_link")
    opp_torso_i = opponent.body_names.index("torso_link")

    # --- 对手出拳检测 ---
    opp_name = "robot_B" if ego == "robot_A" else "robot_A"
    opp_punch_state = getattr(env, "punch_state", {}).get(opp_name, {})
    opp_l_start = opp_punch_state.get("l_start", zero.clone())
    opp_r_start = opp_punch_state.get("r_start", zero.clone())
    opp_l_wrist_vel = opp_data.body_vel_w[:, opp_l_wrist_i, :].norm(dim=-1)
    opp_r_wrist_vel = opp_data.body_vel_w[:, opp_r_wrist_i, :].norm(dim=-1)
    opp_l_punching = torch.maximum(opp_l_start, (opp_l_wrist_vel > punch_start_vel).float())
    opp_r_punching = torch.maximum(opp_r_start, (opp_r_wrist_vel > punch_start_vel).float())

    # --- 近身检测 ---
    ego_pos = data.body_pos_w[:, torso_i, :3]
    opp_pos = opp_data.body_pos_w[:, opp_torso_i, :3]
    dist_2d = torch.norm(ego_pos[:, :2] - opp_pos[:, :2], dim=-1)
    close = torch.sigmoid(block_temp * (body_close_dist - dist_2d))

    # --- 我方手腕位置（躯干坐标系）---
    torso_pos = data.body_pos_w[:, torso_i, :3]
    torso_quat = data.body_quat_w[:, torso_i, :4]
    torso_vel = data.body_vel_w[:, torso_i, :3]

    def _to_torso_world(p_world, v_world):
        p_rel = quat_apply_inverse(torso_quat, p_world - torso_pos)
        v_rel = quat_apply_inverse(torso_quat, v_world - torso_vel)
        return p_rel, v_rel

    l_w_p, _ = _to_torso_world(
        data.body_pos_w[:, l_wrist_i, :3],
        data.body_vel_w[:, l_wrist_i, :3],
    )
    r_w_p, _ = _to_torso_world(
        data.body_pos_w[:, r_wrist_i, :3],
        data.body_vel_w[:, r_wrist_i, :3],
    )

    def _gate(x):
        return torch.sigmoid(block_temp * x)

    # --- 防御门控 ---
    # 左手防御位置：x 负（身体左侧）, z 正（躯干上方=头部高度）, y 正（前方）
    l_block_ready = (
        _gate(-l_w_p[:, 0] - head_block_x_min)
      * _gate(l_w_p[:, 2] - head_block_z_min)
      * _gate(l_w_p[:, 1] - 0.05)
    )
    r_block_ready = (
        _gate(r_w_p[:, 0] - head_block_x_min)
      * _gate(r_w_p[:, 2] - head_block_z_min)
      * _gate(r_w_p[:, 1] - 0.05)
    )

    # --- 我有没有被打中 ---
    my_punch_state = getattr(env, "punch_state", {}).get(ego, {})
    hit_taken = my_punch_state.get("hit_taken", zero.clone())

    # --- 分支 ①：对手右手出拳 → 我左手防（镜像：他的右边=我的左边）---
    block_r2 = opp_r_punching * l_block_ready
    save_r2 = block_r2 * (1.0 - hit_taken) * save_bonus

    # --- 分支 ②：对手左手出拳 → 我右手防 ---
    block_l2 = opp_l_punching * r_block_ready
    save_l2 = block_l2 * (1.0 - hit_taken) * save_bonus

    # --- 分支 ③：近身 body shot → 收肘护躯干 ---
    l_body_block = (
        _gate(0.20 - torch.abs(l_w_p[:, 0]))
      * _gate(body_block_z_high - l_w_p[:, 2]) * _gate(l_w_p[:, 2] - body_block_z_low)
    )
    r_body_block = (
        _gate(0.20 - torch.abs(r_w_p[:, 0]))
      * _gate(body_block_z_high - r_w_p[:, 2]) * _gate(r_w_p[:, 2] - body_block_z_low)
    )
    body_block = close * (l_body_block + r_body_block) * 0.5
    save_body = body_block * (1.0 - hit_taken) * save_bonus

    total = (
        (block_r2 + block_l2 + body_block) * block_shaping
      + save_r2 + save_l2 + save_body
    )

    return total * weight


def block_contact_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_threshold_ns: float = 0.3,
    punch_vel_threshold: float = 1.0,
    dist_threshold: float = 0.10,
    close_dist: float = 1.3,
    facing_min: float = 0.5,
    pitch_low_deg: float = -15.0,
    pitch_high_deg: float = 35.0,
    block_temp: float = 8.0,
    bonus: float = 1.0,
) -> torch.Tensor:
    """对方拳头物理接触我方前臂 = 格挡成功，加分（挡住即给固定分）。

    与旧 block_reward 的关键区别（2026-12-01，修复投机漏洞）：
    旧版只检查「我方手摆在某个固定空间盒」，可被策略 exploit——背对对手、蜷缩倒地、
    手摆固定位置仍持续刷分（实测 block 占 reward 96%、referee_defense_penalty 末段 0，
    但外战 0:22 全输、躯干 pitch med=-83° 倒地）。

    本版基于物理接触事件，全部满足才给分，无法靠静态姿势刷分：
      1) 我方前臂（left/right_elbow_link）20ms 净接触冲量 > contact_threshold_ns
         —— 对方拳真的碰到了我方手臂（读 contact_sensor_{ego} 的 net_forces_w_history）；
      2) 对方手腕（left/right_wrist_yaw_link）到该前臂距离 < dist_threshold
         且对方手腕朝该前臂的投影速度 > punch_vel_threshold
         —— 确认为「拳头在出拳」，而非其他部位接触或静止贴靠；
      3) 硬门防投机：
         - facing cos > facing_min（必须面向对手，对应旧 bug 的背对）
         - torso pitch ∈ [pitch_low, pitch_high]（必须站立，不倒地/不栽头）
         - 双方 dist_2d < close_dist（近身）
    输出 [0,1] 软值（sigmoid 门控带梯度），权重由注册层/JSON 施加。
    """
    ego = asset_cfg.name
    ego_agent = env.scene[ego]
    opponent = env.get_opponent(ego)
    device, num_envs = env.device, env.num_envs
    zero = torch.zeros(num_envs, device=device)

    forearm_names = ["left_elbow_link", "right_elbow_link"]
    wrist_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    ego_fidx = [ego_agent.body_names.index(n) for n in forearm_names]
    ego_torso_i = ego_agent.body_names.index("torso_link")
    opp_widx = [opponent.body_names.index(n) for n in wrist_names]
    opp_torso_i = opponent.body_names.index("torso_link")

    # 1) 我方前臂真实接触力（net contact force，含对方拳碰撞）
    sensor = env.scene.sensors.get(f"contact_sensor_{ego}")
    if sensor is None or not hasattr(sensor.data, "net_forces_w_history"):
        return zero
    nf = sensor.data.net_forces_w_history             # [B, H, 30, 3]
    fc = nf[:, :, ego_fidx, :]                          # [B, H, 2, 3]
    H = fc.shape[1]
    substep_dt = 0.005
    k = min(4, H)
    # 最近 4 个子步（20ms）冲量：与 referee_defense_penalty 同窗口
    forearm_impulse = fc[:, :k].norm(dim=-1).sum(dim=1) * substep_dt  # [B, 2]
    contact_gate = (forearm_impulse > contact_threshold_ns).float()   # [B, 2]

    # 2) 对方拳头 → 我方前臂的几何网格 [B, 2(我前臂), 2(对方拳)]
    ego_fpos = ego_agent.data.body_pos_w[:, ego_fidx, :3]             # [B, 2, 3]
    opp_wpos = opponent.data.body_pos_w[:, opp_widx, :3]              # [B, 2, 3]
    opp_wvel = opponent.data.body_vel_w[:, opp_widx, :3]              # [B, 2, 3]
    diff = ego_fpos.unsqueeze(2) - opp_wpos.unsqueeze(1)              # [B, 2, 2, 3]
    dist = diff.norm(dim=-1) + 1e-6                                   # [B, 2, 2]
    # 对方手腕朝我方前臂的投影速度（正=对方拳在冲向我前臂）
    proj = (opp_wvel.unsqueeze(1) * (diff / dist.unsqueeze(-1))).sum(-1)  # [B, 2, 2]

    def _gate(x):
        return torch.sigmoid(block_temp * x)

    punch_gate = _gate(proj - punch_vel_threshold)
    dist_gate = _gate(dist_threshold - dist)
    pair_valid = contact_gate.unsqueeze(2) * punch_gate * dist_gate   # [B, 2, 2]
    blocked_any = pair_valid.amax(dim=(1, 2))                          # [B]

    # 3) 硬门：面向 + 站立 + 近身（与 facing_reward / torso_pitch_reward 同约定）
    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_quat = ego_agent.data.root_quat_w
    opp_torso_pos = opponent.data.body_pos_w[:, opp_torso_i]
    tar_dir = opp_torso_pos - ego_root_pos
    tar_dir[:, 2] = 0.0
    tar_dir = torch.nn.functional.normalize(tar_dir, dim=-1)
    facing_cos = quat_apply_inverse(ego_root_quat, tar_dir)[:, 0].clamp(-1.0, 1.0)
    facing_gate = _gate(facing_cos - facing_min)

    R = matrix(ego_agent.data.body_quat_w[:, ego_torso_i])            # [B, 3, 3]
    fwd_z = R[:, 0, 2].clamp(-1.0, 1.0)                                # 前向轴世界 z
    pitch = torch.asin(-fwd_z)                                         # 正=前倾
    p_lo = pitch_low_deg * 0.017453292519943295
    p_hi = pitch_high_deg * 0.017453292519943295
    pitch_gate = _gate(pitch - p_lo) * _gate(p_hi - pitch)

    ego_torso_pos = ego_agent.data.body_pos_w[:, ego_torso_i, :3]
    opp_torso_pos3 = opponent.data.body_pos_w[:, opp_torso_i, :3]
    dist_2d = (ego_torso_pos[:, :2] - opp_torso_pos3[:, :2]).norm(dim=-1)
    close_gate = _gate(close_dist - dist_2d)

    # 挡住即给固定分（不按拳速梯度）
    reward = blocked_any * facing_gate * pitch_gate * close_gate * bonus
    return reward


# ──────────────────────────────────────────────────────────────────────
# 低姿态假想敌专用奖励（2026-11-19）
# 动机：自己的模型遇到蹲下对手打不到头，需要训练一个稳定的"蹲下对手"
# 放进 opponent pool，逼主模型学会上勾拳应对。两个姿态奖励让 checkpoint
# 收敛到 replay 里 370（pelvis 0.584 m）/ 254（前倾 38.6°）那种低姿态。
# ──────────────────────────────────────────────────────────────────────


def pelvis_height_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height_m: float = 0.55,
    sigma_m: float = 0.05,
    soft_floor_m: float = 0.45,
    floor_penalty_coef: float = 2.0,
) -> torch.Tensor:
    """骨盆高度塑形：高斯目标 + 低于阈值的软惩罚。

    replay 里 370 pelvis=0.584 m（低骨盆直立）、254 pelvis=0.630 m（高骨盆前倾）。
    目标取 0.55 m（比 370 略低，留 0.1 m 安全余量）。低于 soft_floor_m 开始线性
    惩罚，防止真蹲死自倒。
    量级：weight=1.0 × raw_max=1.0 × 0.02 = 0.02/步，与 engagement 同量级。
    """
    ego = env.scene[asset_cfg.name]
    pelvis_z = ego.data.root_pos_w[:, 2]
    floor_z = env.physics.floor_height
    h = pelvis_z - floor_z

    reward = torch.exp(-torch.square((h - float(target_height_m)) / float(sigma_m)))
    penalty = (float(soft_floor_m) - h).clamp_min(0.0) * float(floor_penalty_coef)
    return reward - penalty


def torso_tilt_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    target_deg: float = 25.0,
    sigma_deg: float = 10.0,
    hinge_deg: float = 0.0,
    hinge_coef: float = 0.0,
) -> torch.Tensor:
    """躯干前倾塑形：高斯目标，与 replay_fk.py 的 tilt_torso_deg 完全对齐。

    replay 里 254 前倾 38.6°（腕速最高），370 前倾 14.7°（腕速一般）。
    目标取 25°（中间值，温和前倾），避免头真栽下去自倒。

    hinge_deg / hinge_coef（默认关闭）：超出 target±hinge_deg 的部分按
    coef×(超出度数)² 扣分。高斯在 3σ 外梯度趋近 0（v3 实测躯干歪到 32.8°、
    高斯只有 0.03%，策略直接放弃倾角项），平方铰链在远处梯度持续增长，
    是防"弯腰刷前伸"的必要补充。

    量级：weight=1.0 × raw_max=1.0 × 0.02 = 0.02/步。
    """
    ego = env.scene[asset_cfg.name]
    body_names = ego.body_names
    torso_idx = body_names.index(target_body_name)
    torso_quat_w = ego.data.body_quat_w[:, torso_idx]

    R = matrix(torso_quat_w)                    # [B, 3, 3]
    z_body_in_world = R[:, 2, :]                # body Z-axis in world
    cos_angle = z_body_in_world[:, 2].clamp(-1.0, 1.0)
    tilt_rad = torch.acos(cos_angle)

    # 把 target_deg / sigma_deg 转弧度，全程避免 torch.degrees
    target_rad = float(target_deg) * (3.141592653589793 / 180.0)
    sigma_rad = float(sigma_deg) * (3.141592653589793 / 180.0)

    reward = torch.exp(-torch.square((tilt_rad - target_rad) / sigma_rad))
    if hinge_coef > 0.0 and hinge_deg > 0.0:
        tilt_deg_abs = tilt_rad * (180.0 / 3.141592653589793)
        excess = (torch.abs(tilt_deg_abs - float(target_deg)) - float(hinge_deg)).clamp_min(0.0)
        reward = reward - float(hinge_coef) * torch.square(excess)
    return reward


def torso_pitch_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    target_pitch_deg: float = 18.0,  # 目标前倾 ~18°：paired-160 实测已能稳定达到 +16~+21°，把中心从 6° 抬到 18° 才能给出有效梯度（原 6° 时策略已远超中心，奖励饱和/无方向）
    sigma_deg: float = 11.5,         # 高斯半宽 ~11.5°：pitch=0 时得分~0.086 强拉回，pitch=30° 时~0.336 抑制栽头
) -> torch.Tensor:
    """躯干前倾塑形（带符号，专门纠正后仰）。

    与 torso_tilt_reward 的关键区别：torso_tilt 用 acos 算躯干相对竖直的**总倾斜幅度**，
    前倾 25° 与后仰 25° 得分完全相同，方向无关，因此无法把「后仰」的策略拉回前倾。
    本项取 body 前向轴 (local x) 的世界 z 分量算**带符号俯仰角**：
        pitch = asin( -R[:,0,2] )   # 正=躯干前倾，负=躯干后仰，与航向无关
    以目标前倾为中心的高斯：既给后仰强梯度拉回，又对过度前倾（栽头/脸朝下）衰减，
    避免 reward hacking。输出 [0, 1]。

    靶点选 torso_link 而非 root/pelvis：下半身（骨盆、腿）由固定的 ONNX 站立控制器
    驱动，训练策略只控制上半身（腰 + 双臂）。torso_link 朝向 = 骨盆(固定) + 腰部(策略
    可控)，因此本项的梯度真正能被策略吸收——通过主动前弯腰部把躯干从后仰带回前倾。

    量级建议：默认注册权重 0，由 JSON 开启；当前 weight≈0.6（约 facing_reward 的 3/4），
    每步最大贡献 ≈ 0.6 × 1.0 × dt(0.02) = 0.012，仍低于 facing_reward(0.016)，不压制击打类主奖励。
    注意：target_pitch_deg 须设在策略已能达到的区间内才有梯度——paired-160 实测 pitch 已 +16~+21°，
    故中心取 18° 而非 6°；设得过低会让策略远超中心、奖励饱和失去方向。
    """
    ego = env.scene[asset_cfg.name]
    body_idx = ego.body_names.index(target_body_name)
    R = matrix(ego.data.body_quat_w[:, body_idx])   # [B, 3, 3] body->world
    # body x（前向轴）的世界 z 分量：前倾时前向轴下扎 → 该分量为负
    fwd_z = R[:, 0, 2].clamp(-1.0, 1.0)
    pitch_rad = torch.asin(-fwd_z)                  # [B]，正=前倾
    target_rad = float(target_pitch_deg) * (3.141592653589793 / 180.0)
    sigma_rad = float(sigma_deg) * (3.141592653589793 / 180.0)
    reward = torch.exp(-torch.square((pitch_rad - target_rad) / sigma_rad))
    return reward


def stance_width_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_width_m: float = 0.18,
    sigma_m: float = 0.08,
    left_body: str = "left_ankle_roll_link",
    right_body: str = "right_ankle_roll_link",
) -> torch.Tensor:
    """收窄两脚横向间距的塑形奖励。

    背景：骨盆高度卡在 ~0.60 m，怀疑是两腿分得太开导致深蹲受限。
    两脚踝在水平面上的距离越接近 target_width_m，奖励越高（高斯）。
    用水平欧氏距离而非单一轴，避免依赖朝向；输出 [0, 1]。
    """
    ego = env.scene[asset_cfg.name]
    names = ego.body_names
    li, ri = names.index(left_body), names.index(right_body)
    p = ego.data.body_pos_w
    width = torch.norm(p[:, li, :2] - p[:, ri, :2], dim=-1)
    return torch.exp(-torch.square((width - float(target_width_m)) / float(sigma_m)))


def conditional_stance_shaping(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    T: float = 0.02,                  # gate 温度 (m): 差值 0.05 m 时 gate 趋近 1
    uppercut_bonus: float = 0.5,      # 上勾拳分支权重
    jab_bonus: float = 0.5,           # 直拳分支权重
    pelvis_block_bonus: float = 0.3,  # 左手防骨盆权重
    torso_block_bonus: float = 0.3,   # 左手防躯干权重
    temperature: float = 10.0,        # 每个子 sigmoid 门的温度
    reach_m: float = 0.90,            # 上勾拳/直拳的有效打击距离上限
) -> torch.Tensor:
    """条件姿态-出拳-防御塑形：按对手躯干相对高度分流。

    用户需求（2026-11-19）：
      对手躯干 < 自己躯干  →  右手上勾拳（从下往上掏） + 左手防御自己骨盆
      对手躯干 ≈ 或 > 自己  →  右手直拳（水平前伸）   + 左手防御自己躯干

    条件 gate 用 sigmoid( (own_torso_z - opp_torso_z) / T )：
      opp 蹲低 (own - opp > 0) → gate → 1 → 上勾拳+骨盆防
      opp 正常 (own - opp ≈ 0) → gate → 0.5 → 两分支都有（平滑过渡）

    每个子项在**躯干坐标系**里判定（x 前、z 上、y 左），参考
    left_hook_shaping 的写法：用 sigmoid 软门相乘 → 连续梯度。

    量级：权重默认 1.0 → 满值 ~0.02/步（与 engagement 同量级）。
    """
    ego = asset_cfg.name
    agent = env.scene[ego]
    opponent = env.get_opponent(ego)
    data = agent.data
    opp_data = opponent.data

    # 索引
    torso_i = agent.body_names.index("torso_link")
    r_wrist_i = agent.body_names.index("right_wrist_yaw_link")
    l_wrist_i = agent.body_names.index("left_wrist_yaw_link")
    opp_torso_i = opponent.body_names.index("torso_link")
    pelvis_i = agent.body_names.index("pelvis")

    torso_pos = data.body_pos_w[:, torso_i, :3]
    torso_vel = data.body_vel_w[:, torso_i, :3]
    torso_quat = data.body_quat_w[:, torso_i, :4]

    # —— 条件 gate ——
    own_torso_z = torso_pos[:, 2]
    opp_torso_z = opp_data.body_pos_w[:, opp_torso_i, 2]
    delta_z = own_torso_z - opp_torso_z              # opp 蹲低 → 正值
    opp_low_gate = torch.sigmoid(delta_z / float(T))

    # —— 右手（上勾拳 / 直拳）——
    r_wrist_pos = data.body_pos_w[:, r_wrist_i, :3]
    r_wrist_vel = data.body_vel_w[:, r_wrist_i, :3] - torso_vel
    p_r = quat_apply_inverse(torso_quat, r_wrist_pos - torso_pos)  # 躯干系
    v_r = quat_apply_inverse(torso_quat, r_wrist_vel)

    # 腕到对手躯干的距离（世界系）
    reach_r = torch.norm(r_wrist_pos - opp_data.body_pos_w[:, opp_torso_i, :3], dim=-1)

    # 上勾拳: 向上掏
    #   腕在躯干以下 ~0.3m (p_z < 0.3) + 向上速度 (v_z > 0.5)
    #   + 前伸 (p_x > 0.15) + 在打击距离内
    #   阈值 0.3 比原 0 放松：atk30 起点手腕 p_z≈+0.17m，原 sigmoid(-0.17)=0.46 永远半开，
    #   改后 sigmoid(0.3-0.17)=0.53 梯度空间更大，手腕降到躯干中心即 p_z=0 时 sigmoid(0.3)=0.57。
    uppercut_wrist_thresh_m = 0.3
    uppercut = (
        torch.sigmoid(uppercut_wrist_thresh_m - p_r[:, 2])   # 腕降到阈值以下
        * torch.sigmoid(v_r[:, 2] - 0.5)                      # 向上速度 > 0.5 m/s
        * torch.sigmoid(p_r[:, 0] - 0.15)                     # 已前伸
        * torch.sigmoid(float(reach_m) - reach_r)             # 距离内
    )

    # 直拳: 水平前伸
    #   前伸 (p_x > 0.2) + 向前速度 (v_x > 0.5)
    #   + 无明显向上/向下速度 (|v_z| < 0.3) + 距离内
    jab = (
        torch.sigmoid(p_r[:, 0] - 0.2)               # 前伸到位
        * torch.sigmoid(v_r[:, 0] - 0.5)             # 向前速度 > 0.5 m/s
        * torch.sigmoid(0.3 - torch.abs(v_r[:, 2]))  # 非垂直运动
        * torch.sigmoid(float(reach_m) - reach_r)
    )

    # —— 左手（骨盆防 / 躯干防）——
    l_wrist_pos = data.body_pos_w[:, l_wrist_i, :3]
    p_l = quat_apply_inverse(torso_quat, l_wrist_pos - torso_pos)

    # 骨盆防: 左手在骨盆高度 (p_z < -0.15) + 身体左侧 (|p_y| < 0.15) + 贴身 (p_x < 0.1)
    pelvis_block = (
        torch.sigmoid(-p_l[:, 2] - 0.15)             # z 负方向（比躯干低）
        * torch.sigmoid(0.15 - torch.abs(p_l[:, 1])) # 左右不偏
        * torch.sigmoid(0.1 - p_l[:, 0])             # 贴身
    )

    # 躯干防: 左手在躯干高度附近 (|p_z| < 0.1) + 左侧 + 贴身
    torso_block = (
        torch.sigmoid(0.1 - torch.abs(p_l[:, 2]))    # z 接近躯干
        * torch.sigmoid(0.15 - torch.abs(p_l[:, 1]))
        * torch.sigmoid(0.05 - p_l[:, 0])            # 更贴身
    )

    # —— 分支加权 ——
    uppercut_score = uppercut * float(uppercut_bonus)
    jab_score = jab * float(jab_bonus)
    pelvis_score = pelvis_block * float(pelvis_block_bonus)
    torso_score = torso_block * float(torso_block_bonus)

    r_branch_a = uppercut_score + pelvis_score        # opp 低
    r_branch_b = jab_score + torso_score              # opp 高

    return opp_low_gate * r_branch_a + (1.0 - opp_low_gate) * r_branch_b


# ---------------------------------------------------------------------------
# range_adaptive_reach_reward (2026-11-26)：距离自适应出拳长度塑形
#
# 用户需求：训练成"离远了出长拳，离得近了出短拳"。
# 参数由蓝方得分回放（match_01M89EY…，蓝方 92:8，92 次得分全部匹配 contact）标定，
# 口径与奖励一致：躯干世界系 XY 距离 + 手腕-躯干 3D 伸展。
#   得分距离范围 0.52~0.93m（p10 0.625 / p50 0.775 / p90 0.846）
#   联合分布（距离→臂长 p50）：
#     [0.50,0.60) 0.403m  [0.60,0.70) 0.468m  [0.70,0.80) 0.546m  [0.80,0.90) 0.593m
#   距离-臂长相关系数 0.879；臂长 p90 0.605 / max 0.619（手臂伸直上限 ~0.62m）。
# 目标伸展 reach_target(d) 随双方躯干 2D 距离线性插值，曲线穿过上述数据点：
#   d ≤ close_dist (0.55) → reach_short (0.40，短拳)
#   d ≥ far_dist   (0.85) → reach_long  (0.60，长拳/手臂近伸直)
#   中间线性：d=0.70→0.50  d=0.775→0.55  d=0.825→0.58，与实测 p50 吻合。
#
# 只在"正在出拳"时给分：手腕 XY 径向向外速度 > v_thresh（sigmoid 软门），
# 防止"架着手不动刷分"。缠抱（d < min_dist）和超距（d > max_dist=0.90）都关断，
# 0.90m 以外出拳不算分（蓝方最远得分 0.927m，再远打不到，不该给塑形分）。
# 输出范围 [0, 2]（双手），weight 0.5 → 每步最多 ~0.02（dt 0.02），与 engagement 同量级。
# ---------------------------------------------------------------------------
def range_adaptive_reach_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    close_dist: float = 0.55,        # ≤ 此距离 → 短拳目标（实测近身得分 ~0.55m）
    far_dist: float = 0.85,          # ≥ 此距离 → 长拳目标（实测最远得分 ~0.93m）
    reach_short: float = 0.40,       # 短拳目标伸展 (m)（实测 <0.6m 得分 p50 0.403）
    reach_long: float = 0.60,        # 长拳目标伸展 (m)（实测 >0.8m 得分 p50 0.593，上限 0.62）
    sigma: float = 0.08,             # 高斯宽度 (m)：臂长实测 std 0.070，0.08 宽容度足够
    v_thresh: float = 0.75,          # 出拳径向速度门 (m/s)，同 complete_punch
    v_gate_temp: float = 8.0,        # 速度门 sigmoid 温度
    min_dist: float = 0.40,          # 缠抱距离以下不给分（实测最近得分 0.52m）
    min_dist_temp: float = 0.05,     # 近距离门温度
    max_dist: float = 0.90,          # 此距离以外出拳不算分（实测最远得分 0.927m）
    max_dist_temp: float = 0.02,     # 远距离门温度：0.90 处 gate≈0.5，0.93 处≈0.15
) -> torch.Tensor:
    """距离自适应的出拳长度塑形：远→长拳（伸展大），近→短拳（伸展小）。

    每步独立、无状态，左右手相加。必须配出拳速度门控，否则会被静态架拳刷分。
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    torso_i = ego_agent.body_names.index("torso_link")
    l_wrist_i = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = ego_agent.body_names.index("right_wrist_yaw_link")
    opp_torso_i = opponent_agent.body_names.index(target_body_name)

    torso_pos = ego_agent.data.body_pos_w[:, torso_i, :3]
    torso_vel = ego_agent.data.body_vel_w[:, torso_i, :3]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, opp_torso_i, :3]

    # 双方躯干 2D 距离（与 distance_penalty / ko_setup 一致）
    dist = torch.norm(opp_torso_pos[:, :2] - torso_pos[:, :2], dim=-1)  # [B]

    # 目标伸展：线性插值到 [reach_short, reach_long]
    dist_range = far_dist - close_dist + 1e-6
    norm = torch.clamp((dist - close_dist) / dist_range, 0.0, 1.0)
    reach_target = reach_short + (reach_long - reach_short) * norm       # [B]

    # 距离门：缠抱（dist < min_dist）和超距（dist > max_dist）都关断
    close_gate = torch.sigmoid((dist - min_dist) / min_dist_temp)            # [B]
    far_gate = torch.sigmoid((max_dist - dist) / max_dist_temp)              # [B]

    def _hand(wrist_pos: torch.Tensor, wrist_vel: torch.Tensor) -> torch.Tensor:
        vec = wrist_pos - torso_pos                       # [B, 3]
        reach = torch.norm(vec, dim=-1)                   # [B]  3D 伸展 = 拳长
        # XY 径向向外速度（相对躯干），与 complete_punch 同口径
        vec_xy = vec[:, :2]
        dir_xy = vec_xy / (torch.norm(vec_xy, dim=-1, keepdim=True) + 1e-6)
        v_radial = torch.sum((wrist_vel - torso_vel)[:, :2] * dir_xy, dim=-1)  # [B]
        v_gate = torch.sigmoid((v_radial - v_thresh) * v_gate_temp)            # [B]
        shape = torch.exp(-torch.square(reach - reach_target) / float(sigma))  # [B]
        return v_gate * shape

    l_reward = _hand(
        ego_agent.data.body_pos_w[:, l_wrist_i, :3],
        ego_agent.data.body_vel_w[:, l_wrist_i, :3],
    )
    r_reward = _hand(
        ego_agent.data.body_pos_w[:, r_wrist_i, :3],
        ego_agent.data.body_vel_w[:, r_wrist_i, :3],
    )
    return (l_reward + r_reward) * close_gate * far_gate


def guard_pose_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    left_reach_m: float = 0.42,
    right_reach_m: float = 0.39,
    left_height_m: float = 0.92,
    right_height_m: float = 0.89,
    sigma_reach_m: float = 0.20,
    sigma_height_m: float = 0.08,
    reach_weight: float = 0.5,
    height_weight: float = 0.5,
    lateral_weight: float = 0.0,
    left_lateral_m: float = 0.10,
    right_lateral_m: float = 0.10,
    sigma_lateral_m: float = 0.06,
    use_glove: bool = False,
    glove_local_x: float = 0.1197,
    glove_local_y: float = 0.00725,
    glove_local_z: float = 0.00283,
    max_dist: float = 1.30,
    dist_gate_temp: float = 0.05,
) -> torch.Tensor:
    """常态站架（双目标）：两手腕**相对骨盆**的前伸 + 世界高度，均不带速度门。

    标定来源：149/167 两场胜方（model 916）的全程 FK 中位——
      前伸（腕→躯干、朝对手水平方向）左 0.419 / 右 0.392 m，90% 帧 > 0.35；
      腕高 左 0.922 / 右 0.893 m，左右差仅 0.027~0.029 m。

    关键设计（防躯干前倾作弊）：
      • 起算点用 pelvis（根关节），不用 torso——躯干绕骨盆前倾时，肩带/手随躯干
        一起向前倒，用 torso 做参考点会让前伸被"作弊放大"。pelvis 是根，前伸
        只反映肩/肘/腕的真实伸展，不反映躯干姿态。
      • sigma_reach_m 放宽到 0.20（原 0.10）：原 v5 初始左 reach≈0.075，
        用 sigma=0.10 时高斯值≈4e-6，几乎没梯度，policy 根本没动力让左手伸。
        sigma=0.20 后 0.075 处衰减到 exp(-2.98)≈0.05，全程有梯度。
      • tilt_reward / pelvis_height_reward 必须同时约束，否则单独的前伸奖励
        会诱导躯干前倾/蹲低（探针实测冻结命令 +0.4 时 tilt 冲到 40°）。

    前伸用"腕 - 骨盆"在**朝对手水平方向**上的投影（不是模长）：
    侧向张开手臂拿不到分，必须朝对手伸。

    每只手 = reach_weight×前伸高斯 + height_weight×高度高斯 + lateral_weight×横向高斯，
    相加而非相乘。只要前伸就把 height_weight 设 0、reach_weight 设 1。
    最后乘双方躯干距离的远距软关断。

    横向项（lateral_weight > 0 时生效）：腕相对骨盆、沿**左向轴**的偏移。
    左腕目标 +left_lateral_m、右腕 −right_lateral_m（胜方实测 ±0.102 m），
    用来治"两只手都挤到中线上、28% 帧间距<5cm"的交叉姿态。
    横向与前伸正交（toward 与 left_axis 垂直），互不刷分。

    use_glove=True 时改用**拳套几何中心**。rubber_hand 相对 wrist_yaw_link 是
    无关节刚体，body_pos=(0.0415, ±0.003, 0)、quat=identity；glove_collision
    在 rubber_hand 下 (0.0782, ∓0.01025, 0.00283)，合起来拳套中心在腕坐标系
    前方 0.1197m —— 比腕再远约 0.12m，才是真正的打击点。
    默认 False 保持旧口径不变。

    Output range: [0, 3.0]（三个权重和为 1 时）
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    pelvis_i = ego_agent.body_names.index("pelvis")
    l_wrist_i = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = ego_agent.body_names.index("right_wrist_yaw_link")
    opp_torso_i = opponent_agent.body_names.index(target_body_name)

    pelvis_pos = ego_agent.data.body_pos_w[:, pelvis_i, :3]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, opp_torso_i, :3]
    delta_xy = opp_torso_pos[:, :2] - pelvis_pos[:, :2]
    dist = torch.norm(delta_xy, dim=-1)
    toward = delta_xy / (dist.unsqueeze(-1) + 1e-6)
    # 左向轴 = 前向水平旋转 +90°（右手系，x 前 / y 左）
    left_axis = torch.stack([-toward[:, 1], toward[:, 0]], dim=-1)
    far_gate = torch.sigmoid((float(max_dist) - dist) / dist_gate_temp)

    def _glove_center(wrist_i: int, y_sign: float) -> torch.Tensor:
        pos = ego_agent.data.body_pos_w[:, wrist_i, :3]
        quat = ego_agent.data.body_quat_w[:, wrist_i, :4]
        local = torch.tensor(
            [float(glove_local_x), float(y_sign) * float(glove_local_y),
             float(glove_local_z)],
            dtype=pos.dtype, device=pos.device,
        ).expand(pos.shape[0], 3)
        return pos + quat_apply(quat, local)

    if use_glove:
        l_point = _glove_center(l_wrist_i, -1.0)
        r_point = _glove_center(r_wrist_i, 1.0)
    else:
        l_point = ego_agent.data.body_pos_w[:, l_wrist_i, :3]
        r_point = ego_agent.data.body_pos_w[:, r_wrist_i, :3]

    def _hand(
        wrist_pos: torch.Tensor,
        reach_target: float,
        height_target: float,
        lateral_target: float,
    ) -> torch.Tensor:
        rel = wrist_pos[:, :2] - pelvis_pos[:, :2]
        reach = torch.sum(rel * toward, dim=-1)
        g_reach = torch.exp(
            -torch.square(reach - float(reach_target))
            / (float(sigma_reach_m) ** 2)
        )
        g_height = torch.exp(
            -torch.square(wrist_pos[:, 2] - float(height_target))
            / (float(sigma_height_m) ** 2)
        )
        g_lateral = torch.exp(
            -torch.square(torch.sum(rel * left_axis, dim=-1) - float(lateral_target))
            / (float(sigma_lateral_m) ** 2)
        )
        return (
            reach_weight * g_reach
            + height_weight * g_height
            + lateral_weight * g_lateral
        )

    l_reward = _hand(
        l_point, left_reach_m, left_height_m, left_lateral_m,
    )
    r_reward = _hand(
        r_point, right_reach_m, right_height_m, -right_lateral_m,
    )
    return (l_reward + r_reward) * far_gate


def arm_straight_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    straight_tol_deg: float = 10.0,
    bend_scale_deg: float = 35.0,
    sigma_level_m: float = 0.05,
    align_weight: float = 0.5,
    level_weight: float = 0.5,
) -> torch.Tensor:
    """手臂形态：肩-肘-腕共线 + 腕与肩同高（水平前伸）。

    与 guard_pose_reward 的分工：guard 管"伸出去多远"，本项管"手臂是什么形状"。

    共线项用**平方铰链惩罚**而不是高斯：实测策略肘弯曲 61° 时，
    σ=0.03 的高斯已衰减到 exp(-295)≈0，梯度完全消失，姿态永远收不回来。
    现在超过 straight_tol_deg 后按 ((bend-tol)/bend_scale)² 扣分，
    61° 时 -(51/35)²≈-2.1，梯度持续存在。

    水平度仍是高斯：|wrist_z - shoulder_z|，sigma_level_m=0.05 表示 5cm 容差。

    每只手 = align_weight×(-铰链) + level_weight×水平高斯，输出约 [-2.2, 0.5]。
    """
    ego = env.scene[asset_cfg.name]
    names = ego.body_names
    total = 0.0
    for side in ("left", "right"):
        shoulder = ego.data.body_pos_w[:, names.index(f"{side}_shoulder_pitch_link"), :3]
        elbow = ego.data.body_pos_w[:, names.index(f"{side}_elbow_link"), :3]
        wrist = ego.data.body_pos_w[:, names.index(f"{side}_wrist_yaw_link"), :3]
        v1 = elbow - shoulder
        v2 = wrist - elbow
        cos = torch.sum(v1 * v2, dim=-1) / (
            torch.norm(v1, dim=-1) * torch.norm(v2, dim=-1) + 1e-6
        )
        # 肘处夹角：0=完全伸直
        bend_deg = torch.rad2deg(torch.acos(torch.clamp(cos, -1.0, 1.0)))
        excess = torch.clamp(bend_deg - float(straight_tol_deg), min=0.0)
        align_term = -torch.square(excess / float(bend_scale_deg))
        g_level = torch.exp(
            -torch.square((wrist[:, 2] - shoulder[:, 2]) / float(sigma_level_m))
        )
        total = total + float(align_weight) * align_term + float(level_weight) * g_level
    return total


def punch_height_reward(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_body_name: str = "torso_link",
    target_height_m: float = 0.90,
    sigma_m: float = 0.06,
    v_thresh: float = 0.75,
    v_gate_temp: float = 8.0,
    min_dist: float = 0.35,
    max_dist: float = 1.00,
    dist_gate_temp: float = 0.02,
) -> torch.Tensor:
    """出拳高度塑形：只要"拳打到指定世界高度"，不要求打中。

    标定来源：149/167 两场对局胜方（model 916）的裁判命中回放 + MuJoCo FK：
      击中瞬间拳套世界高度 p50 = 0.917 / 0.923 m，p10~p90 = 0.86~0.97 m；
      拳套几何中心与 wrist_yaw_link 的高度差 ~0.00 m，故直接用腕 z。
    本项只复刻"打多高"，不塑造轨迹美感、不替代命中奖励。

    每只手：exp(-((wrist_z - target)/sigma)^2)
             × 相对躯干径向出拳速度门（防站立架拳刷分）
             × 双方躯干距离门（缠抱 / 超距关断）
    速度用「手腕 - 躯干」的相对速度，整体前冲（走路）不算出拳。

    Output range: [0, 2.0]（左右手相加，再乘距离门）
    """
    ego_agent = env.scene[asset_cfg.name]
    opponent_agent = env.get_opponent(asset_cfg.name)

    torso_i = ego_agent.body_names.index("torso_link")
    l_wrist_i = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_i = ego_agent.body_names.index("right_wrist_yaw_link")
    opp_torso_i = opponent_agent.body_names.index(target_body_name)

    torso_pos = ego_agent.data.body_pos_w[:, torso_i, :3]
    torso_vel = ego_agent.data.body_vel_w[:, torso_i, :3]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, opp_torso_i, :3]
    dist = torch.norm(opp_torso_pos[:, :2] - torso_pos[:, :2], dim=-1)

    # 距离门：缠抱（dist < min_dist）与超距（dist > max_dist）都关断
    close_gate = torch.sigmoid((dist - min_dist) / dist_gate_temp)
    far_gate = torch.sigmoid((max_dist - dist) / dist_gate_temp)

    def _hand(wrist_pos: torch.Tensor, wrist_vel: torch.Tensor) -> torch.Tensor:
        rel_v = wrist_vel - torso_vel
        vec_xy = (wrist_pos - torso_pos)[:, :2]
        dir_xy = vec_xy / (torch.norm(vec_xy, dim=-1, keepdim=True) + 1e-6)
        v_radial = torch.sum(rel_v[:, :2] * dir_xy, dim=-1)
        v_gate = torch.sigmoid((v_radial - v_thresh) * v_gate_temp)
        shape = torch.exp(
            -torch.square(wrist_pos[:, 2] - float(target_height_m))
            / (float(sigma_m) ** 2)
        )
        return v_gate * shape

    l_reward = _hand(
        ego_agent.data.body_pos_w[:, l_wrist_i, :3],
        ego_agent.data.body_vel_w[:, l_wrist_i, :3],
    )
    r_reward = _hand(
        ego_agent.data.body_pos_w[:, r_wrist_i, :3],
        ego_agent.data.body_vel_w[:, r_wrist_i, :3],
    )
    return (l_reward + r_reward) * close_gate * far_gate
