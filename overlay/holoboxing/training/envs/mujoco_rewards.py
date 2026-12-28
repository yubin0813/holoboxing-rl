"""Original sandbag reward functions with named MuJoCo state selections."""

from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.mdp import rewards
from holoboxing.training.tasks.combat.config.sandbag import (
    BODY_NAMES,
    JOINT_NAMES,
)


def entity(name, bodies=None):
    return SceneEntityCfg(
        name,
        body_names=bodies,
        body_ids=[BODY_NAMES.index(n) for n in bodies]
        if bodies
        else slice(None),
    )


def joint_limits(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    q, limits = data.joint_pos, data.soft_joint_pos_limits
    return (
        (limits[..., 0] - q).clamp_min(0) + (q - limits[..., 1]).clamp_min(0)
    ).sum(-1)


def terminate_reward(env, asset_cfg, minimum_height, opponent_bonus_scale=1.0):
    return rewards.terminate_reward(
        env,
        asset_cfg=asset_cfg,
        minimum_height=env.physics.floor_height + minimum_height,
        opponent_bonus_scale=opponent_bonus_scale,
    )


def recover_reward(env, asset_cfg, threshold, recover_bonus=50.0, ko_penalty=-30.0, window_s=3.0):
    return rewards.recover_reward(
        env,
        asset_cfg=asset_cfg,
        threshold=env.physics.floor_height + threshold,
        recover_bonus=recover_bonus,
        ko_penalty=ko_penalty,
        window_s=window_s,
    )


import json as _json
import os as _os

_OVERRIDES = None


def _reward_overrides():
    """读取 HOLOBOXING_REWARD_SET 指向的 JSON，按名字覆盖权重/参数。

    格式: {"facing_reward": 1.2, "stall_penalty": 0.0,
           "complete_punch_reward": {"weight": 0.05, "min_dist": 0.5}}
    目的：一个版本 = 一个 JSON，不用改代码就能迭代。
    """
    global _OVERRIDES
    if _OVERRIDES is not None:
        return _OVERRIDES
    path = _os.environ.get("HOLOBOXING_REWARD_SET", "")
    data = {}
    if path and _os.path.isfile(path):
        with open(path) as handle:
            data = _json.load(handle)
    _OVERRIDES = data
    return data


def _apply_overrides(items):
    overrides = _reward_overrides()
    if not overrides:
        return items
    result = []
    for name, weight, fn, params in items:
        entry = overrides.get(name)
        if entry is None:
            result.append((name, weight, fn, params))
            continue
        if isinstance(entry, dict):
            weight = entry.get("weight", weight)
            merged = dict(params)
            merged.update({k: v for k, v in entry.items() if k != "weight"})
            result.append((name, weight, fn, merged))
        else:
            result.append((name, float(entry), fn, params))
    return result


def terms(agent):
    own = entity(agent)
    other = "robot_B" if agent == "robot_A" else "robot_A"
    sensor = entity("contact_sensor_" + agent)
    opponent = entity("contact_sensor_" + other)
    # 注意：原来 robot_B 这里是"stand_still + balance"两项（站桩对手专用）。
    # paired 模式下双方都训练，必须给同一套拳击奖励，否则蓝方会被训成木桩。
    # selfplay 模式下蓝方奖励不参与训练，改动无影响。
    return _apply_overrides([
        (
            "action_rate_l2",
            -0.05,                   # -0.05 时"别动"是最大稳定收益
            rewards.custom_action_rate_l2,
            dict(asset_cfg=own),
        ),
        (
            "foot_slip_penalty",
            -0.05,
            rewards.foot_slip_penalty,
            dict(
                asset_cfg=own,
                sensor_cfg=entity(
                    sensor.name,
                    ["left_ankle_roll_link", "right_ankle_roll_link"],
                ),
                threshold=0.1,
            ),
        ),
        ("joint_limit", 0.0, joint_limits, dict(asset_cfg=own)),
        (
            "facing_reward",
            0.2,
            rewards.facing_reward,
            dict(asset_cfg=own, target_body_name="torso_link", sigma=0.5),
        ),
        (
            "vel_reward",
            1.5,                     # 实测前进速度只有 0.2m/s -> 接近奖励不够
            rewards.vel_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                sigma=0.25,
                tar_speed=1.2,
            ),
        ),
        (
            "strike_reward",
            0.25,
            rewards.strike_reward,
            dict(
                asset_cfg=own,
                sensor_cfg_ego=entity(sensor.name, ["torso_link"]),
                sensor_cfg_opponent=entity(opponent.name, ["torso_link"]),
                target_body_weights=[1.0],
            ),
        ),
        (
            # 精度塑形：历史设计意图是 sigma 0.15 + 权重 8（0.20m 给 0.042/步，交叉点约 0.30m）。
            # 当前注册实际为 weight 1.5 / sigma 1.0（几乎无梯度，0.36m 与 0.20m 只差 0.0037/步）——
            # 属于注释与实参漂移（deepseek §10 第 9 条）。需要精度梯度时用 JSON 覆盖，
            # 冰1 v2/v3 配方实测用 weight 4.0 / sigma 0.20 才生效。速度门控保证"贴住不动"拿不到分。
            "active_hit_shaping_reward",
            1.5,
            rewards.active_hit_shaping_reward,
            dict(
                asset_cfg=own,
                hit_body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
                target_body_names=["torso_link"],
                sigma=1.0,
                vel_threshold=0.8,
                gate_temperature=10.0,
            ),
        ),
        (
            "terminate_reward",
            6000.0,
            terminate_reward,
            dict(asset_cfg=own, minimum_height=0.3, opponent_bonus_scale=0.5),
        ),
        (
            # 防 KO 恢复奖励（2026-11-18）：倒下后 3 秒内站起来 +50；超时被 KO -30。
            # 训练韧性，对抗外部蹲姿对手。v10 配方开启。
            "recover_reward",
            0.0,
            recover_reward,
            dict(asset_cfg=own, threshold=0.5, recover_bonus=50.0, ko_penalty=-30.0, window_s=3.0),
        ),
        (
            # Turtle 式起身恢复奖励（2026-12-14）：安全守卫 + 逐帧进展塑形 + 首次起身大奖。
            # 默认关闭，由 JSON 配方开启（例如 "getup_reward": 10.0）。
            "getup_reward",
            0.0,
            rewards.getup_reward,
            dict(asset_cfg=own),
        ),
        (
            # 翻身后的跪撑阶段势函数塑形（2026-12-17）：双膝+双手撑地、骨盆抬高、
            # 大腿/上臂与地面夹角 60~90°。默认关闭，由 JSON 配方开启。
            "kneel_reward",
            0.0,
            rewards.kneel_reward,
            dict(asset_cfg=own),
        ),
        (
            # 跪撑 -> 站立阶段奖励（2026-12-18）：手臂+双腿协同蹬地力、
            # 骨盆/躯干高度势函数、首次起身大奖。默认关闭，由 JSON 配方开启。
            # opening_s > 0 时前 opening_s 秒清零，让开局低姿不被站立 hold 抵消。
            "rise_reward",
            0.0,
            rewards.rise_reward,
            dict(asset_cfg=own, opening_s=0.0, ground_tuck_push_w=0.0),
        ),
        (
            # 开局四足低姿（2026-12-22）：趴下、骨盆顶起、手脚贴地、骨盆/躯干 >= 0.30m，
            # 前 opening_s 秒有效（由观测时钟特征驱动 15s 后起身进攻）。默认关闭。
            "turtle_stance_reward",
            0.0,
            rewards.turtle_stance_reward,
            dict(asset_cfg=own),
        ),
        (
            # 扫腿命中对手小腿的事件奖励（2026-12-21）：只看机器人-机器人接触通道上
            # 对手小腿的 20ms 水平冲量（排除地面摩擦），不做距离/姿势塑形（无梯度可刷）。
            # 默认关闭，由 JSON 配方开启。
            "trip_impact_reward",
            0.0,
            rewards.trip_impact_reward,
            dict(asset_cfg=own),
        ),
        (
            # 对手首次跌入 0.30m 低位阈值的里程碑分（2026-12-21）：比 KO 早 3 秒拿到钱，
            # 带归因门控。默认关闭，由 JSON 配方开启。
            "opponent_low_bonus",
            0.0,
            rewards.opponent_low_bonus,
            dict(asset_cfg=own),
        ),
        (
            # 对手被 KO 的一次性大奖（2026-12-21）：与官方 0.30m/3s 判定同口径，
            # 带"我方小腿曾接近对手小腿"的归因门控。默认关闭，由 JSON 配方开启。
            "opponent_ko_bonus",
            0.0,
            rewards.opponent_ko_bonus,
            dict(asset_cfg=own),
        ),
        (
            "energy_saving_penalty",
            -1e-05,                  # 同上，拆掉"站着"的收益
            rewards.energy_saving_penalty,
            dict(
                asset_cfg=own,
                distance_threshold=0.75,
                std=0.5,
                joint_names=[
                    n
                    for n in JOINT_NAMES
                    if any(
                        part in n
                        for part in ("waist", "shoulder", "elbow", "wrist")
                    )
                ],
            ),
        ),
        (
            "offensive_hit_reward_punch",
            150.0,
            rewards.offensive_hit_reward_punch,
            dict(
                asset_cfg=own,
                sensor_cfg1=entity(
                    sensor.name,
                    ["left_wrist_yaw_link", "right_wrist_yaw_link"],
                ),
                # 进攻侧**只算躯干**（不打骨盆是刻意的策略选择）；
                # 骨盆只在防守侧计入（见 defensive_hit_penalty_punch）。
                sensor_cfg2=entity(opponent.name, ["torso_link"]),
                threshold=200.0,
                vel_threshold=1.0,
                relative_by_ego=True,
            ),
        ),
        (
            "impulse_hit_reward",
            150.0,                   # 现在连接触都没有，先别谈"打重"
            rewards.impulse_hit_reward,
            dict(asset_cfg=own, target_body_name="torso_link",
                 threshold_ns=5.0, window_s=0.02, vel_threshold=1.0,
                 max_ratio=1.5),
        ),
        (
            # 左手接触形状：门槛降到 1 N·s（判分仍是 5），只认左手，给"伸出左手"梯度。
            # 空挥拿不到（必须有接触力），速度门控防止贴住蹭分。
            "left_hand_shaping",
            0.0,                     # 左手不做进攻（清零），左手定位改为防守。
            rewards.left_hand_shaping,
            # threshold 2.0 / 硬门槛关掉：实战里左手只摸到 0.45~1.24 N·s，
            # 5 N·s 的硬门槛让这 98 次接触一分钱都拿不到，力度永远涨不上去。
            dict(asset_cfg=own, threshold_ns=2.0, window_s=0.02,
                 vel_threshold=0.5, min_impulse_ns=0.0),
        ),
        (
            # 右手塑形（与 left_hand_shaping 对称）：冰1-play 两场实战右手 0 有效命中，
            # 左手占 100%，需要给右手同样的"伸出去"梯度。默认权重 0。
            "right_hand_shaping",
            0.0,
            rewards.left_hand_shaping,
            dict(asset_cfg=own, threshold_ns=2.0, window_s=0.02,
                 vel_threshold=0.5, min_impulse_ns=0.0, hand="right"),
        ),
        (
            # 前压奖励（2026-11-16）：线性 ramp 接近速度，治"怕挨打、一直后退"。
            # vel_reward 的 exp 形状在低速段梯度太小，本项在 0 速度处梯度最大。默认权重 0。
            "advance_reward",
            0.0,
            rewards.advance_reward,
            dict(asset_cfg=own, target_body_name="torso_link",
                 tar_speed=0.8, max_dist=1.3),
        ),
        (
            # 距离自适应前进速度（2026-11-21）：远了猛冲、近了自然慢。
            # 替代 vel_reward 的固定 tar_speed。JSON 开 weight。
            "approach_speed_reward",
            0.0,
            rewards.approach_speed_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                far_dist=1.5,
                close_dist=0.5,
                far_speed=1.2,
                close_speed=0.3,
                sigma=0.30,
            ),
        ),
        (
            # 诊断：左手接触强度（不设硬门槛，看"离 5 N·s 还有多远"）。
            # 默认 0：诊断项不应默认生效，探通道时在配方里显式设 0.1~1000。
            "left_contact_diag",
            0.0,
            rewards.left_hand_shaping,
            dict(asset_cfg=own, threshold_ns=5.0, window_s=0.02,
                 vel_threshold=0.5, min_impulse_ns=0.0),
        ),
        (
            # 诊断：对手骨盆的命中强度（判分门槛 5 N·s）。
            # 默认 0：诊断项不应默认生效，探通道时在配方里显式开启。
            "pelvis_hit_diag",
            0.0,
            rewards.pelvis_hit_diag,
            dict(asset_cfg=own, threshold_ns=5.0, window_s=0.02, vel_threshold=1.0),
        ),
        (
            # 左钩拳形状：奖励"从身体左外侧向内抡进来"的挥击路径（外侧→内收→前扫，
            # 五道 sigmoid 软门），不要求命中 → 有连续梯度。
            # reach_m 0.80（原 1.10）：收紧到打击距离内，防止"架着左手刷分"。
            "left_hook_shaping",
            0.0,
            rewards.left_hook_shaping,
            dict(asset_cfg=own, bonus=1.0, hit_bonus=0.0, reach_m=0.80),
        ),
        (
            # 左手有效命中一次性加分（钩拳打中的稀疏奖励）。
            "left_hook_hit",
            0.0,
            rewards.left_hook_shaping,
            dict(asset_cfg=own, bonus=0.0, hit_bonus=1.0),
        ),
        (
            "engagement_reward",
            1.2,
            rewards.engagement_reward,
            # sigma 0.30 时 1.6m 处只有 0.005，2m 处为 0 -> 接近过程没有梯度。
            # 0.55 让 2m 处也有 ~0.13，能一路引导到 0.9m。
            dict(asset_cfg=own, stand_off_m=1.05, sigma_m=0.30),
        ),
        (
            # 绕侧/绕背奖励（2026-11-17）：鼓励 ego 占据对手侧身或背身角度。
            # 正对对手时前手/护架挡拳、右手被挡（Trae.md §2.4），绕开后命中率上升。
            # 默认权重 0，由 JSON 开启（v8 配方）。与 facing_reward 独立相加：
            # facing 管"面朝对手"，flank 管"站在对手哪一侧"（旧注释写"相乘"是错的）。
            # 2026-11-18 新增参数默认全关（= 旧行为）：
            #   edge_m 软过渡 / angle_cap 封顶 / min_opp_pelvis_z 倒地门控 /
            #   min_forward_2d 前向退化门控 / origin_body_name="pelvis" 统一原点。
            "flank_reward",
            0.0,
            rewards.flank_reward,
            dict(asset_cfg=own, target_body_name="torso_link",
                 origin_body_name="torso_link", min_dist=0.4, max_dist=1.5,
                 edge_m=0.0, angle_cap=0.0, min_opp_pelvis_z=0.0,
                 min_forward_2d=0.0),
        ),
        (
            # 骨盆高度塑形（2026-11-19）：高斯目标 + 软下限惩罚，训练低姿态假想敌。
            # 默认权重 0，由 JSON 开启。replay 370 pelvis=0.584 m / 254 pelvis=0.630 m。
            "pelvis_height_reward",
            0.0,
            rewards.pelvis_height_reward,
            dict(asset_cfg=own, target_height_m=0.55, sigma_m=0.05,
                 soft_floor_m=0.45, floor_penalty_coef=2.0),
        ),
        (
            # 躯干前倾塑形（2026-11-19）：高斯目标，与 replay_fk.py tilt_torso_deg 对齐。
            # 默认权重 0，由 JSON 开启。replay 254 前倾 38.6°（腕速最高）。
            "torso_tilt_reward",
            0.0,
            rewards.torso_tilt_reward,
            dict(asset_cfg=own, target_body_name="torso_link",
                 target_deg=25.0, sigma_deg=10.0,
                 hinge_deg=0.0, hinge_coef=0.0),
        ),
        (
            # 躯干前倾塑形-带符号（2026-11-30）：纠正比赛中观测到的全程躯干后仰。
            # 与 torso_tilt_reward 的关键区别：用带符号俯仰角（正=前倾、负=后仰），
            # 前倾得分、后仰扣分，而不是只算倾斜总幅度。下半身由 ONNX 固定不可训，
            # 故靶点选 torso_link（腰部由策略可控）。默认权重 0，由 JSON 开启。
            "torso_pitch_reward",
            0.0,
            rewards.torso_pitch_reward,
            dict(asset_cfg=own, target_body_name="torso_link",
                 target_pitch_deg=6.0, sigma_deg=11.5),
        ),
        (
            # 收窄两脚间距：验证"腿分太开导致蹲不下去"的假设。默认关闭。
            "stance_width_reward",
            0.0,
            rewards.stance_width_reward,
            dict(asset_cfg=own, target_width_m=0.18, sigma_m=0.08),
        ),
        (
            # 条件姿态-出拳-防御塑形（2026-11-19）：按对手躯干相对高度分流。
            # opp 蹲低 → 右手上勾拳 + 左手防骨盆；opp 正常/高 → 右手直拳 + 左手防躯干。
            # 默认权重 0，由 JSON 开启。
            "conditional_stance_shaping",
            0.0,
            rewards.conditional_stance_shaping,
            dict(asset_cfg=own, T=0.02, uppercut_bonus=0.5, jab_bonus=0.5,
                 pelvis_block_bonus=0.3, torso_block_bonus=0.3, reach_m=0.90),
        ),
        (
            "defensive_hit_penalty_punch",
            -150.0,                  # 每次有效受击 -3.0（约等于打中一拳的一半），
                                     # 原 -1.0 只有 -0.02，跟 +6.0 差 300 倍等于没教。
            rewards.defensive_hit_penalty_punch,
            dict(
                asset_cfg=own,
                sensor_cfg1=entity(
                    opponent.name,
                    [
                        "left_ankle_roll_link",
                        "right_ankle_roll_link",
                        "left_wrist_yaw_link",
                        "right_wrist_yaw_link",
                    ],
                ),
                sensor_cfg2=entity(
                    sensor.name,
                    [
                        "right_hip_roll_link",
                        "left_hip_roll_link",
                        "torso_link",
                        "pelvis",
                    ],
                ),
                threshold=1.0,
                vel_threshold=1.0,
                relative_by_ego=True,
            ),
        ),
        (
            # 条件化防御 reward（2026-11-18）：看对手拳方向用对应手防。
            # 三条分支：对手右手出拳→我左手防；对手左手→我右手防；近身→收肘护躯干。
            # 默认 0：旧空间盒版有背对刷分漏洞（优先用 block_contact_reward），
            # 且 59/66 配方未显式列它会被偷激活；需格挡的配方必须显式设权重。
            "block_reward",
            0.0,
            rewards.block_reward,
            dict(
                asset_cfg=own,
                punch_start_vel=0.6,
                block_temp=8.0,
                head_block_x_min=0.15,
                head_block_z_min=0.0,
                body_block_z_low=-0.10,
                body_block_z_high=0.15,
                body_close_dist=0.80,
                block_shaping=1.0,
                save_bonus=5.0,
            ),
        ),
        (
            # 物理接触式格挡（2026-12-01）：替代旧 block_reward 的空间盒投机漏洞。
            # 对方拳头物理接触我方前臂 + 面向/站立/近身硬门 → 挡住即给固定分。
            # 默认权重 0，由 JSON 开启。详见 rewards.block_contact_reward 文档。
            "block_contact_reward",
            0.0,
            rewards.block_contact_reward,
            dict(
                asset_cfg=own,
                contact_threshold_ns=0.3,
                punch_vel_threshold=1.0,
                dist_threshold=0.10,
                close_dist=1.3,
                facing_min=0.5,
                pitch_low_deg=-15.0,
                pitch_high_deg=35.0,
                block_temp=8.0,
                bonus=1.0,
            ),
        ),
        (
            # 裁判口径（2026-11-16）：20ms 法向冲量标量和 ≥5 N·s、每手 200ms 冷却、无速度门控。
            # 与官方计分完全同口径；用来替代旧 impulse/offensive 的“合力矢量 + 速度门控”。
            "referee_score_reward",
            0.0,
            rewards.referee_hit_reward,
            dict(asset_cfg=own, threshold_ns=5.0, cooldown_s=0.2, phases=4),
        ),
        (
            "referee_impulse_shaping",
            0.0,
            rewards.referee_impulse_shaping,
            dict(asset_cfg=own, threshold_ns=5.0, max_ratio=1.5, phases=4),
        ),
        (
            "referee_defense_penalty",
            0.0,
            rewards.referee_defense_penalty,
            dict(asset_cfg=own, threshold_ns=5.0, cooldown_s=0.2, phases=4),
        ),
        (
            # 保底战术（2026-11-28）：末 trigger_s 秒开窗口，落后 score_gap 分起步(权重1.0)、
            # 每多输1分权重+1（软加权），俯身冲撞把对手压倒。
            # 必须排在 referee_score_reward 之后，才能读到当步 referee_state hit 来累计分差。
            # 默认 weight 0，JSON 开启。raw = 4项加权和 × score_mult × time_gate，
            # 注册后实际贡献 = raw * weight * 0.02（reward manager 的 dt 缩放）。
            "comeback_charge",
            0.0,
            rewards.comeback_charge_reward,
            dict(
                asset_cfg=own,
                trigger_s=7.0,
                score_gap=8.0,
                charge_vel_ref=1.5,
                fall_center_m=0.55,
                fall_temp_m=0.10,
                lean_ref=0.5,
                still_sigma=0.5,
                charge_weight=1.0,
                fall_weight=2.0,
                lean_weight=1.0,
                still_weight=0.5,
            ),
        ),
        (
            "complete_punch_reward",
            0.8,
            rewards.complete_punch_reward,
            dict(
                asset_cfg=own,
                max_steps=40,
                v_start_thresh=0.75,
                retract_ratio=0.3,
                dist_rescale=True,
                # 原来 0.5/1.0/0.05：1.5m 处系数 ~3e-7，等于把出拳奖励乘没
                max_dist=1.0,
                min_dist=0.5,
                scale=0.05,
                penalty_shift=1.0,
            ),
        ),
        (
            # 出拳轨迹多样性：每完成一次出拳，落点（躯干系手腕位置）与上一拳差异越大
            # 给分越高，惩罚"永远同一直拳"的固定套路。读 complete_punch 写的
            # l_complete / r_complete，必须排在其之后。默认 weight 0，JSON 开启。
            "punch_trajectory_diversity_reward",
            0.0,
            rewards.punch_trajectory_diversity_reward,
            dict(asset_cfg=own, min_diff_m=0.15, temperature=20.0, bonus=1.0),
        ),
        (
            # 距离自适应出拳长度（2026-11-26）：远→长拳、近→短拳。
            # 参数由蓝方 92 次得分回放标定（躯干XY距离 + 手腕-躯干3D伸展）：
            #   得分距离 0.52~0.93m；联合分布 距离→臂长 p50：
            #   <0.6m→0.40  0.6-0.7→0.47  0.7-0.8→0.55  0.8-0.9→0.59，相关系数 0.879。
            # 出拳速度门控防架拳刷分；缠抱距离以下关断。默认 weight 0，JSON 开启。
            # 配用时建议把 complete_punch 的 max_dist 调到 ~1.5（JSON override），
            # 否则远距离完成出拳会被 distance_rescale 清零，与本项方向冲突。
            "range_adaptive_reach_reward",
            0.0,
            rewards.range_adaptive_reach_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                close_dist=0.55,
                far_dist=0.85,
                reach_short=0.40,
                reach_long=0.60,
                sigma=0.08,
                v_thresh=0.75,
                v_gate_temp=8.0,
                min_dist=0.40,
                min_dist_temp=0.05,
                max_dist=0.90,
                max_dist_temp=0.02,
            ),
        ),
        (
            # 出拳高度塑形（2026-12-10）：只塑造"拳打到多高"，不认命中。
            # 参数标定自 149/167 两场胜方（model 916）的命中回放 + FK：
            # 击中时腕/拳套世界高度 p50 = 0.917/0.923 m，p10~p90 = 0.86~0.97 m。
            # 默认 weight 0（不影响其它配方）；站桩单练攻击高度时用 JSON 开启。
            "punch_height_reward",
            0.0,
            rewards.punch_height_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                target_height_m=0.90,
                sigma_m=0.06,
                v_thresh=0.75,
                v_gate_temp=8.0,
                min_dist=0.35,
                max_dist=1.00,
                dist_gate_temp=0.02,
            ),
        ),
        (
            # 常态站架（2026-12-10 v6：防躯干前倾作弊）：同一步管
            # "双手朝对手伸多远 + 举多高"，无速度门。前伸从 pelvis（根关节）起算，
            # 不用 torso——躯干前倾时手随躯干一起倒，用 torso 做参考会让 reach 被
            # 作弊放大。sigma_reach_m=0.20 保证初始 reach≈0.075 处仍有 5% 梯度。
            # tilt_reward / pelvis_height_reward 必须同时强约束。默认 weight 0。
            "guard_pose_reward",
            0.0,
            rewards.guard_pose_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                left_reach_m=0.42,
                right_reach_m=0.39,
                left_height_m=0.92,
                right_height_m=0.89,
                sigma_reach_m=0.20,
                sigma_height_m=0.08,
                reach_weight=0.5,
                height_weight=0.5,
                lateral_weight=0.0,
                left_lateral_m=0.10,
                right_lateral_m=0.10,
                sigma_lateral_m=0.06,
                use_glove=False,
                glove_local_x=0.1197,
                glove_local_y=0.00725,
                glove_local_z=0.00283,
                max_dist=1.30,
                dist_gate_temp=0.05,
            ),
        ),
        (
            # 手臂形态：肩-肘-腕共线 + 腕与肩同高。服务"双手伸直平行往前"的
            # 姿态目标，与 guard_pose_reward（管伸多远）互补。默认 0。
            "arm_straight_reward",
            0.0,
            rewards.arm_straight_reward,
            dict(
                asset_cfg=own,
                straight_tol_deg=10.0,
                bend_scale_deg=35.0,
                sigma_level_m=0.05,
                align_weight=0.5,
                level_weight=0.5,
            ),
        ),
        (
            "alternating_punch_reward",
            5.0,
            rewards.alternating_punch_reward,
            dict(asset_cfg=own, bonus=1.0, require_hit=False),
        ),
        (
            # 连击：两记有效命中间隔 <=0.5s 拿满，线性衰减到 1.0s 归零，
            # 只认有效命中（空挥 0 分），跨左右手算一条链。
            "combo_reward",
            150.0,
            rewards.combo_reward,
            dict(asset_cfg=own, bonus=1.0, full_dt_s=0.5, window_s=1.0, floor_ratio=0.2),
        ),
        (
            "hand_balance_reward",
            2.0,
            rewards.hand_balance_reward,
            dict(asset_cfg=own, bonus=1.0),
        ),
        (
            # 保底：超过 interval_s 没有有效命中就扣分（防 atk10 那种绕圈不打）
            # 间隔必须落在 gamma=0.99 的 ~2 秒视野内，5 秒只能拿到 8% 权重
            "stall_penalty",
            0.0,
            rewards.stall_penalty,
            dict(asset_cfg=own, interval_s=2.0, amount=40.0),
        ),
        (
            # 翻转力矩奖励：对手躯干倾斜越大 bonus 越高。平移冲量只推后退（uprightness 几乎不变），
            # 翻转力矩才让他倾斜。weight=0.5 → 倾斜到 0.6 upright 时每步 0.25 reward。
            "opponent_tilt_reward",
            0.0,
            rewards.opponent_tilt_reward,
            dict(asset_cfg=own, max_upright=1.0, min_upright=0.3),
        ),
        (
            # 条件化 KO shaping（2026-11-18）：看对手姿态出对应拳法。
            # 三条互斥分支（倾斜>蹲姿>近身），每条=对手状态门×拳法门×hit_bonus。
            # 替代 opponent_tilt_reward：后者只奖励"对手倾斜"（结果），
            # 本项奖励"在正确时机打出正确拳"（原因）。
            # 默认 0：纯进攻项，59/66 配方未显式列会被偷激活；进攻配方必须显式设 0.8。
            "ko_setup_reward",
            0.0,
            rewards.ko_setup_reward,
            dict(
                asset_cfg=own,
                crouch_z=0.65,
                tilt_upright=0.74,
                close_dist=0.80,
                uppercut_bonus=15.0,
                finishing_bonus=25.0,
                body_hook_bonus=10.0,
                shaping_temp=10.0,
                shaping_bonus=1.0,
            ),
        ),
        ("diag_left", 0.0, rewards.hand_hit_diag, dict(asset_cfg=own, hand="left")),
        ("diag_l_start", 0.0, rewards.punch_start_diag, dict(asset_cfg=own, hand="left")),
        ("diag_r_start", 0.0, rewards.punch_start_diag, dict(asset_cfg=own, hand="right")),
        ("diag_right", 0.0, rewards.hand_hit_diag, dict(asset_cfg=own, hand="right")),
        (
            # 头部命中单独通道。注意：head_link 焊在 torso_link 上，
            # 打头本来就已经走躯干槽位拿到 150 档的钱；本项是"在躯干价之上
            # 再加多少"，权重 0 = 只计数不加价（配 diag_head 观察出数）。
            "head_hit",
            0.0,
            rewards.head_hit_reward,
            dict(asset_cfg=own, threshold_ns=5.0, vel_threshold=1.0, bonus=1.0),
        ),
        # 诊断：头部冲量过 5 N·s 的次数（每步最多 1，权重 1 = 每次约 +0.02）
        ("diag_head", 0.0, rewards.head_hit_diag, dict(asset_cfg=own)),
        (
            # 引擎：每秒结算一次"我方命中 − 对手命中"，推动进攻且不被 gamma 削
            # 1 次差值 = 2.0 x 0.02 = 0.04；一局净差 18 次 ≈ +43 分
            "score_diff",
            0.0,
            rewards.score_diff_reward,
            dict(asset_cfg=own, window_steps=50, amount=2.0),
        ),
    ])
