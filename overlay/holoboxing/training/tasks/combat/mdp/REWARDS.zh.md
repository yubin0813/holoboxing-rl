# 拳击奖励函数逐行拆解

覆盖两个文件（行号对应当前工作区版本，2026-11-06 15:59 之后）：

- `holoboxing/training/tasks/combat/mdp/rewards.py` —— **1283 行**，函数实现
- `holoboxing/training/envs/mujoco_rewards.py` —— **253 行**，奖励表 + 调度

文中 `Lxx` 表示该行。**代码正在被改动，若行号对不上先看函数名再找。**

---

## 0. 读代码前的 6 个硬约定

不懂这 6 条，后面每一行都会读错。

### 0.1 奖励的求值方式

`mujoco_env.py:594-599`：

```python
self.reward_terms[agent] = {
    name: weight * fn(self, **params) * 0.02
    for name, weight, fn, params in terms(agent)
}
rewards[agent] = sum(self.reward_terms[agent].values())
```

- `fn(self, **params)` 的返回值是 **`[num_envs]` 的逐环境张量**，不是标量。
- 乘 `0.02` 是控制步长 `dt`，所以 **weight 的量纲是"每秒"**。
- 一个 term 的返回值可以是**任意实数**（不裁剪），上不封顶下不保底。
- `reward_terms` 同时是日志：`on_policy_runner.py:493-500` 把每项按 `{role}/reward/{name}` 记录，**这是你唯一能在线看到的逐项信号**。

### 0.2 顺序即语义

`terms()` 返回的是**列表**，环境按顺序 `for` 循环求值。因此：

> **写状态的 term 必须排在读状态的 term 前面。**

状态载体是 `env.punch_state[agent]`（一个 dict of tensors）。依赖关系见第 3 节。

### 0.3 张量布局（全靠它，没有类型提示）

| 名字 | 形状 | 含义 |
|---|---|---|
| `data.body_pos_w` | `[B, 30, 3]` | 30 个刚体在世界系的**原点**位置 |
| `data.body_quat_w` | `[B, 30, 4]` | 四元数，**wxyz** 顺序 |
| `data.body_lin_vel_w` | `[B, 30, 3]` | 刚体**质心(COM)** 线速度 |
| `data.body_ang_vel_w` | `[B, 30, 3]` | 刚体角速度 |
| `data.body_vel_w` | `[B, 30, 6]` | `cat(com_velocity, omega)`，前 3 线速度后 3 角速度 |
| `data.root_pos_w` | `[B, 3]` | = `body_pos_w[:, 0]`，pelvis **原点** |
| `data.joint_pos` | `[B, 29]` | 关节角 |
| `data.joint_acc` | `[B, 29]` | 关节角加速度 |
| `sensor.net_forces_w_history` | `[B, 6, 30, 3]` | **6 帧历史** × 30 刚体净接触力 |
| `sensor.force_matrix_w_history` | `[B, 6, 1, 2, 3]` | 6 帧 × 1 个目标(torso) × 2 只手 × xyz |

`30` 就是 `BODY_NAMES` 的顺序（`config/sandbag.py`），所以 `body_names.index("torso_link")` 这种写法在 30 个位置上永远一致，**传感器和 articulation 共用同一套索引**。

### 0.4 "6 帧历史"到底是多少秒

物理子步 `timestep = 0.005 s`，一个控制步 `step()` 里跑 **4 个子步**（`mujoco_env.py:579`）。

`mujoco_physics.py:405-408` 每个子步把历史右移一格、写入最新值：

```python
self.net_history[:, 1:] = self.net_history[:, :-1].clone()
self.net_history[:, 0] = wp.to_torch(self.net)
```

所以 `history[0]` 是**最新**，6 帧 = **30 ms ≈ 1.5 个控制步**。

> 推论：`max over history` 得到的"命中"标志会**跨 2 个控制步为真**。这是所有"按步计数"的奖励（`score_diff`、`stall`、`hand_bias`）系统性多算一倍的根源。

### 0.5 两种接触力的区别

- `net_forces_w_history`：每个刚体与**所有东西**的净接触力，按 30 刚体槽位累加（`contact_forces` kernel 的 `net`）。合并了脚、地、对手、自己。
- `force_matrix_w_history` / `force_matrix_w`：**语义化的成对力**，由 `slots` 矩阵筛出"某人的 torso ↔ 对方的 wrist"这一种配对（`mujoco_physics.py:232-244`），共 `2(role) × 2(hand)` 个槽。

奖励里凡是想知道"我的手有没有打到对方躯干"，**只能用后者**。`paired_contact_forces()` 的作用就是把后者"伪装"成前者的形状，好让从 IsaacLab 抄来的代码不改就能跑。

### 0.6 四元数工具

`geometry.py` 转出：

- `quat_apply_wxyz(q, v)`：用 wxyz 四元数旋转向量（展开成旋转矩阵乘，见 `link_observation.py:209-224`，**不对 q 做归一化**）。
- `quat_conjugate_wxyz(q)`：`[w, -x, -y, -z]`，对单位四元数等于逆。

于是 `rewards.py:12-13`：

```python
def quat_apply_inverse(q, v):
    return quat_apply(quat_conjugate_wxyz(q), v)
```

= 把世界系向量转到**机体系**。

---

## 1. `mujoco_rewards.py`：奖励表

### 1.1 `entity()` L11-18

```python
def entity(name, bodies=None):
    return SceneEntityCfg(
        name, body_names=bodies,
        body_ids=[BODY_NAMES.index(n) for n in bodies] if bodies else slice(None),
    )
```

- `SceneEntityCfg` 只是个 4 字段的 dataclass（`envs/entities.py`），字段是 `name / body_ids / joint_ids / body_names / joint_names`。
- `bodies` 给 `None` 时 `body_ids = slice(None)` —— 表示"全部 30 个刚体"，此时绝大多数函数根本不看 `body_ids`（它们只用 `name` 去 `env.scene[name]`）。
- 给了名字时，`body_ids` 是 **`BODY_NAMES` 里的下标**，不是"这个列表里的第几个"。这一点很关键：`offensive_hit_reward_punch` 里 `sensor_cfg1.body_ids[0]` 之所以是左手，是因为列表恰好按 `[左腕, 右腕]` 顺序写的，下标 0/1 正好对上；而 `defensive_hit_penalty_punch` 传的是 4 元素列表，所以它用 `[2]`/`[3]` 取手腕（L382-399）。**这是隐式耦合，改参数顺序会静默错位。**

### 1.2 `joint_limits()` L21-26

```python
q, limits = data.joint_pos, data.soft_joint_pos_limits
return ((limits[..., 0] - q).clamp_min(0) + (q - limits[..., 1]).clamp_min(0)).sum(-1)
```

- `soft_joint_pos_limits` 是 `[B, 29, 2]`，由 env 在初始化时用 `[mid-0.9*half, mid+0.9*half]` 生成（`mujoco_env.py:240-248`）。
- **软限位 = 真实限位的 90%**，所以它惩罚的是"往限位靠"，不只是"超限"。
- 输出 `[B]`，单位 rad 数量级。

### 1.3 `terminate_reward()` 包装 L29-34

```python
def terminate_reward(env, asset_cfg, minimum_height):
    return rewards.terminate_reward(
        env, asset_cfg=asset_cfg,
        minimum_height=env.physics.floor_height + minimum_height,
    )
```

多包一层的唯一目的：把"相对地面的高度"换成绝对 z。`floor_height` 在 `mujoco_physics.py:151-153` 由地板 geom 的 `zpos + size_z` 算出（不是 0）。

### 1.4 `terms(agent)` L37-253

#### `robot_B` 分支 L42-56

```python
if agent == "robot_B":
    return [("stand_still", 1.0, stand_still_reward, ...),
            ("balance",    1.0, balance_reward, ...)]
```

**沙袋表**。注意两点：

1. `stand_still_reward` 返回的是 `-|v_xy|²`（L66-76），权重却是 `+1.0` —— 靠函数自己带负号，权重只是"每秒"的单位换算。
2. 只有在 `training_mode == "paired"`（双方都训）时这张表才真的产生梯度；`standing` / `selfplay` 下 `active_roles = ("ego",)`（`on_policy_runner.py:143`），B 的奖励算了但直接丢掉。**B 的动作来自 `standing_reference` 或对手池，与这张表无关。**

#### `robot_A` 主表 L57-253

逐项拆。格式：`name / weight / fn / 关键参数 → 物理含义 → 实际量级`。

**L58-63 `action_rate_l2` / -0.05 / `custom_action_rate_l2`**

`sum((action - prev_action)²)`，29 个关节的目标位姿增量平方和。
注意 `env.action_managers[agent]` 存的是**发给底层的关节目标**，不是策略输出的 225 维动作（`mujoco_env.py:575-578`）。
量级：Δ=0.05 rad 时 29×0.0025=0.0725 → 每步 -7e-5，基本可忽略。

**L64-76 `foot_slip_penalty` / -0.05 / threshold=0.1 N**

脚踝触地（净力 >0.1 N）时，制的 XY 平面速度。防"脚在地上滑着走"。
量级：滑 0.5 m/s → 每步 -5e-4。

**L77 `joint_limit` / -2.0**

见 1.2。量级：每关节过软限位 0.2 rad → 每步 -0.008。

**L78-83 `facing_reward` / 0.2**，`target_body_name="torso_link", sigma=0.5`

`exp(-(1-cosθ)/0.5)`，θ 是机体系 x 轴与"指向对手躯干"方向的夹角。
θ=0 → 1.0；θ=25°(cos 0.906) → 0.83；θ=60°(cos 0.5) → 0.37；θ=90° → 0.14。
**每步最大 0.004，每秒 0.2。** 权重从 1.2 调到 0.2，说明"朝向"不再是主要信号。

**L84-94 `vel_reward` / 1.5**，`sigma=0.25, tar_speed=1.2`

```python
err = clamp(1.2 - v_proj, min=0)
rew = exp(-err² / 0.25);  rew[v_proj <= 0] = 0
```

`v_proj` 是 pelvis 线速度在"指向对手 XY 方向"上的投影。
- 达到 1.2 m/s → 1.0（每秒 1.5）
- 0.6 m/s → exp(-1.44)=0.24
- 往后走 → **硬 0**

注意 `sigma` 实际是**方差**（除以 0.25，不是除以 √0.25），这是历史写法，别当成 std。

**L95-105 `strike_reward` / 0.25**

```python
forces[i] = |sum_hands force_matrix|   # i=0 我方躯干传感器，i=1 对方躯干传感器
return forces[1] - forces[0]
```

**对称的瞬时力差**：打到人 +，被打 -。量级：250 N 的命中每步 +1.25。
两个坑：(a) 先对两只手做**向量和**再取模，双手受力反向时会抵消；(b) 它与 `offensive_hit_reward_punch` 报的是同一件事，重复计费。

**L106-118 `active_hit_shaping_reward` / 1.5**，`sigma=1.0, vel_threshold=0.8, gate_temperature=10`

`exp(-d/sigma) × sigmoid((v_proj - 0.8) × 10)`，按手平均。
**距离形状 × 出手速度门**。sigma=1.0 m 很宽松：d=0.3 → 0.74，d=1.0 → 0.37。
设计意图（docstring）：防止自博弈里"对手送上门 = 白拿距离奖励"。

**L119-124 `terminate_reward` / 1000.0**，`minimum_height=0.4`

`opp_fallen - ego_fallen`，±1。**每步 ±20。**
倒地判定用的是 `root_pos_w[:,2] < floor+0.4`，而官方规则是 pelvis/torso `< 0.30` 且确认 3 s。**两个阈值不一致**，见第 4 节。

**L125-142 `energy_saving_penalty` / -1e-5**

`sum(qacc²) × (1 - exp(-max(0, d-0.75)/0.25))`，只统计 waist/shoulder/elbow/wrist。
距离越远、惩罚越重。量级 1e-5，纯粹是正则。

**L143-158 `offensive_hit_reward_punch` / 150.0**，`threshold=200 N, vel_threshold=1.0, relative_by_ego=True`

返回 0/1。**每步 +3.0**，配合 0.4 节的跨步效应，一次接触实际 **~+6.0**。

**L159-165 `impulse_hit_reward` / 150.0**，`threshold_ns=5.0, window_s=0.02, vel_threshold=1.0`

返回 `clamp(impulse/5, 0, 1.5) × gate`。瞬时力（1 个子步），不跨步。
满值每步 `150×1.5×0.02 = 4.5`。

**L166-171 `engagement_reward` / 1.2**，`stand_off_m=1.05, sigma_m=0.30`

`exp(-((d-1.05)/0.30)²)`，躯干-躯干 XY 距离。d=1.05 → 1.0（每秒 1.2）；d=1.35 → 0.37；d=1.5 → 0.105。
**这是"必须靠近"的唯一持续信号**，也是全表量级最大的连续项。

**L172-199 `defensive_hit_penalty_punch` / -1.0**，`threshold=1.0 N`

角色对调版，返回 0/1，**每步 -0.02**。从 -8/-40 一路收到 -1，目前几乎无惩罚力度。

**L200-215 `complete_punch_reward` / 0.8**

状态机（见 2.7），返回 0/1 再乘距离门。
`dist_rescale=True` 时乘 `distance_penalty(min_dist=0.5, max_dist=1.0, scale=0.05) + 1.0`。
**当 d≈1.05 时这个系数是 0.0025**，等效于关闭。

**L216-221 `alternating_punch_reward` / 5.0**

左右手交替完成出拳，**每事件 +0.1**。

**L222-227 `hand_balance_reward` / 2.0**

落后那只手"开始"出拳就给分，每步 ≤0.04。

**L228-235 `stall_penalty` / 1.0**，`interval_s=2.0, amount=40`

**每 2 秒没命中扣 0.8**，连续触发时倍率 2×、3×（封顶）。
（行内注释写的是 5 秒，是旧值，**已过期**。）

**L236-244 `hand_bias` / 80.0**（新增），`prefer="left", bonus=1.0, penalty=0.0`

**左手命中额外 +1.6/步**（80 × 1.0 × 0.02），比一次普通命中（3.0）多 53%。
动机（注释）：当前所有模型命中 100% 是右手（left 0 / right 42），逼它学左手。
`penalty=0` → 右手不受罚，纯加分项。

**L245-252 `score_diff` / 1.0**，`window_steps=50, amount=2.0`

每 50 步（1 s）结算 `2.0 × (我方命中帧数 − 对方命中帧数)`，每帧差 +0.04。

---

## 2. `rewards.py`：函数实现

### 2.1 基础设施 L1-51

**L12-13 `quat_apply_inverse`**：见 0.6。

**L16-22 `_contact_body_names(sensor)`**

```python
names = getattr(sensor, "_holoboxing_body_names", None)
if names is None:
    names = tuple(sensor.body_names)
    sensor._holoboxing_body_names = names
return names
```

给 `SimpleNamespace` 传感器**挂缓存属性**。因为 `body_names` 是个 30 元 tuple，每次 `.index()` 都是线性扫描，而这里面第步要调好几次。副作用：往环境对象上写属性，不是纯函数。

**L25-44 `paired_contact_forces`（全文件最关键的黑魔法）**

```python
force = sensors[f"contact_sensor_{defender}_torso"].data.force_matrix_w_history[:, :, 0]
```

- 为什么取 `_torso` 传感器：只有这个传感器的 `slots` 里存的是"我的躯干 ↔ 你的手腕"（`mujoco_physics.py:236-243`，`slots[torso, wrist] = role*2 + hand`）。
- `[:, :, 0]` 去掉 target 轴（只有 1 个目标），得到 `[B, 6, 2, 3]`。

```python
attack = torch.zeros_like(attack_sensor.data.net_forces_w_history)   # [B,6,30,3]
defend = torch.zeros_like(defend_sensor.data.net_forces_w_history)
for i, name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link")):
    attack[:, :, _contact_body_names(attack_sensor).index(name)] = force[:, :, i]
defend[:, :, _contact_body_names(defend_sensor).index("torso_link"), 2] = force.norm(dim=-1).sum(dim=-1)
```

- `attack`：造一个"**只有两只手腕有值**"的 30 刚体力张量。
- `defend`：**只有躯干有值，而且只写在 z 通道上**，值为双手力模长之和。
  为什么只写 z：后面判命中用的是 `norm(..., dim=-1) > threshold`，如果只写 z，`norm` 正好等于那个标量，不需要改判定代码——一个**为复用旧代码而做的形状 hack**。
- 返回 `(attack, defend)`，行为顺序是 `(attacker 的手, defender 的躯干)`。

**L47-50 `reset_punch_state(env, env_ids)`**

```python
for state in getattr(env, "punch_state", {}).values():
    for value in state.values():
        value[env_ids] = 0
```

- 只清 `env.punch_state`，**不清** `punch_alt_state` / `hand_balance_state`（见第 4 节的 bug）。
- `value[env_ids] = 0` 对标量/布尔/long 张量都合法，所以能一把清掉 `phase/steps/max_pos_speed/stall_t/sd_*` 等异质张量。
- 由 `mujoco_env.py:503` 在 `_reset` 里调用。

**L53-63 `custom_action_rate_l2`**

```python
action_manager = env.action_managers[asset_cfg.name] if hasattr(...) else env.action_manager
return torch.sum(torch.square(action_manager.action - action_manager.prev_action), dim=1)
```

`action_managers` 是 env 上的 dict（按 agent），标准 IsaacLab 是单数 `action_manager`，所以有兼容分支。
`prev_action` 在 `mujoco_env.py:576` 每步同步。

**L66-76 `stand_still_reward`**

```python
vel_xy = body_vel_w[:, torso_idx][..., :3][..., :2]
return -torch.sum(torch.square(vel_xy), dim=-1)
```

名不副实的小坑：`[..., :3][..., :2]` 取的是**线速度的 x,y**（COM 速度），返回 `-|v|²`。这是沙袋的"别动"项。

### 2.2 `offensive_hit_reward_punch` L79-299（进攻判定）

按代码里的 1-7 段走。

**L96-102 取成对力**

```python
net_contact_forces_ego, net_contact_forces_opponent = paired_contact_forces(
    env, asset_cfg.name, env.get_opponent_id(asset_cfg.name),
    sensor_cfg1.name, sensor_cfg2.name,
)
```

- 传参顺序 = `(attacker=ego, defender=opponent, ego_sensor, opp_sensor)`。
- 注意返回值叫 `_ego` / `_opponent`：`_ego` 是**我方手腕受力**，`_opponent` 是**对方躯干受力**。名字对，但含义容易读反。

**L106-108 刚体下标**

```python
l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
```

从 `BODY_NAMES` 取。与 `sensor_cfg*.body_ids` 是**同一套下标空间**（0.3 节），所以下文两者可以混用。

**L112-121 位置与速度**

`ego_torso_vel`（我方躯干 COM 线速度）、两腕 `pos/vel`、`opp_torso_pos/vel`。
注意 `body_vel_w[..., :3]` 是 **COM 线速度**（`mujoco_env.py:282-287` 做的原点→COM 换算）。

**L126-130 相对速度**

```python
l_rel_vel = l_wrist_vel - ego_torso_vel     # 去掉整体位移
l_oprel_vel = opp_torso_vel - ego_torso_vel # 对手相对我的接近速度
```

`l_oprel_vel` 和 `r_oprel_vel` 写成了一样的表达式（复制粘贴冗余），因为"对手速度"与"哪只手"无关。

**L135-150 目标位置堆叠**

```python
for body_name in sensor_cfg2.body_names: ... opp_target_positions.append(pos[i])
opp_target_positions_tensor = torch.stack(..., dim=0)   # [T, B, 3]
```

本项只配了 `["torso_link"]`，所以 T=1。保留 T 维是为了将来能打头/腹。

**L155-168 单位方向**

`l_dir_norms = (target - wrist) / |target - wrist|`，`[T, B, 3]`。

**L172-184 有效速度 = 投影**

```python
l_effective_speeds = sum(l_rel_vel[None] * l_dir_norms, dim=-1)   # [T, B]
```

**拳头"朝目标收敛"的速度分量**，而不是速度模长。这一行是本函数防作弊的核心：绕圈跑得快但不对着目标 → 投影小。

**L189-203 目标被击中**

```python
is_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, body_id], dim=-1), dim=1)[0] > threshold
```

- `[B, 6, 3] → norm → [B, 6] → max over dim=1(历史 6 帧) → [B]`。
- 作用在 `defend` 张量上：值 = 双手力模长之和，只写在躯干 z 通道。
- 于是 `norm` 就是那个和值，`>200 N` 才算接触。

**L207-235 拳头受力**

```python
is_ego_lwrist_hit = max(|net_contact_forces_ego[:, :, sensor_cfg1.body_ids[0]]|, dim=1) > threshold
```

作用在 `attack` 张量上，`body_ids[0]`/`[1]` = 左/右腕。`else` 分支返回全 False——**参数配错会静默变成"永远打不中"**，不报错。

**L244-286 三者取交**

```python
is_l_valid_hit_per_target = is_opp_body_hit_tensor & is_ego_lwrist_hit.unsqueeze(0) & (l_effective_speeds > vel_threshold)
is_l_valid_hit = is_l_valid_hit_per_target.any(dim=0)
total_hit = (is_l_valid_hit | is_r_valid_hit).float()
```

- 逐目标 AND → 对目标 any → 对手 any。
- 关键点：躯干受力和手腕受力来自**同一个 paired 槽**，所以 AND 在语义上恒等（一次接触两边必然同时 >0，阈值也相同）。真正起筛选作用的是 `vel > 1.0` 和两处阈值。
- `relative_by_ego=False` 分支换成"对手朝我扑过来"的速度——那是给"迎击"用的口径。

**L291-299 写共享状态**

```python
_state = getattr(env, "punch_state", {}).get(asset_cfg.name)
if _state is not None:
    _state["hit"] = total_hit
    _state["l_hit"] = is_l_valid_hit      # 供 hand_bias_reward 使用
    _state["r_hit"] = is_r_valid_hit
return total_hit
```

- **只写不建**。原因见 L794-807：`complete_punch` 才是建字典的人，且它假设"没有 phase 键就是新建"。若这里抢先建空 dict，`complete_punch` 会跳过初始化直接 `state["phase"]` → `KeyError`。
- 代价：**第一步**（`punch_state` 还不存在）本项不写 `hit`，`stall/score_diff/hand_bias` 那一步返回 0。
- `l_hit`/`r_hit` 是**逐手**的有效命中标志（bool），给 `hand_bias_reward` 用；`hit` 是两者之或。

### 2.3 `defensive_hit_penalty_punch` L302-430（挨打判定）

结构与 2.2 完全镜像，差异点：

**L319-325 角色对调**

```python
net_contact_forces_opponent, net_contact_forces_ego = paired_contact_forces(
    env, env.get_opponent_id(asset_cfg.name), asset_cfg.name,
    sensor_cfg1.name, sensor_cfg2.name,
)
```

注意这里返回值故意**换了名字**：第一个是"对方手腕"（attack），第二个是"我方躯干"（defend）。函数体里就按这个名字用。

**L337-341 用对手的手**

```python
l_wrist_pos = opponent_agent.data.body_pos_w[:, l_wrist_idx, :3]
```

`l_wrist_idx` 是拿 `ego_agent.body_names` 查的，但作用在 `opponent_agent.data` 上。因为两边是**同一个机器人模型**、`BODY_NAMES` 完全相同，所以合法。**这是"两个 agent 同构"的隐含假设**，换异构对手会静默错位。

**L374-380 我躯干是否被击**

```python
is_ego_torso_hit = max(norm(net_contact_forces_ego[:, :, sensor_cfg2.body_ids[2]]), dim=1) > threshold
```

`body_ids[2]`——这里**不是**按名字取 torso，而是硬编码"传入列表第 3 个元素是 torso"（表中顺序是 `[right_hip, left_hip, torso]`）。同理 L384/L394 用 `[3]`/`[2]` 取右/左手腕。**改 `terms()` 里那个列表的顺序会静默错位，不报错。**

**L403-420 组合**：`我躯干被打 & 对方某手受力 & 对方该手的投影速度 > 1.0`。

**L426-428 写 `hit_taken`**：同样的"只写不建"。

### 2.4 姿态 / 距离 / 朝向 / 能量 L433-632

**L433-471 `balance_reward`**

```python
torso_up = quat_apply(torso_quat, [0,0,1])   # 世界系里"躯干上方"
uprightness = torso_up[:, 2]                  # = cos(倾斜角)
upright_reward = where(uprightness > 0.7, uprightness, 0)
```

- 0.7 是**硬门**：倾角 >45.6° 直接 0，无梯度。这是"倒下去不呼吸"式设计。
- `with_angular=True` 时再加 `exp(-|ω|)`——注意是 `exp(-ω)`，ω=1 rad/s 就掉到 0.37，比 `exp(-ω²/σ)` 敏感得多。

**L474-497 `distance_penalty`**

```python
error = sum(square(torso_pos - opp_torso_pos), dim=-1)   # [B,1]
distance = sqrt(error[..., :2])                          # [B,1]（:2 是无效切片）
midpoint = (min_dist + max_dist) / 2
reward = -sigmoid((distance - midpoint) / scale)
return reward.mean(-1)                                    # [B]
```

- 返回 `(-1, 0)`。**它不是"惩罚距离"，而是一条 sigmoid 门**：d 远小于中点 → 0（好），远大于 → -1（差）。
- `scale` 越小，过渡越陡。`scale=0.05` 意味着**±0.15 m 内完成过渡**，在 1 m 尺度上等于阶跃。
- L497 那句 `return torch.clamp(...)` 是**死代码**（在 `return` 之后）。

**L500-528 `energy_saving_penalty`**

```python
k_distance = 1 - exp(-clamp(d - 0.75, min=0) / std**2)   # std=0.5 → 0.25
return sum(square(qacc), dim=-1) * k_distance
```

反直觉：**距离越远惩罚越重**。语义是"离得远时别乱抖"；贴近时才允许大幅加速。

**L532-551 `facing_reward`**

```python
tar_dir_3d = opp_torso_pos - root_pos;  tar_dir_3d[:,2] = 0
tar_dir_local = quat_apply_inverse(root_quat, tar_dir_3d)
rew = exp(-(1 - tar_dir_local[:, 0]) / sigma)
```

- 用 **root(pelvis)** 姿态，不是 torso。
- `tar_dir_local[:, 0]` = 目标方向在机体系的前向分量 = cos(偏航误差)。
- 只惩罚偏航，因为 z 被清零了。

**L554-579 `vel_reward`**

```python
tar_dir_speed = sum(root_lin_vel_w[:, :2] * tar_dir_2d, dim=-1)
rew = exp(-clamp(tar_speed - v, min=0)² / sigma);  rew[v <= 0] = 0
```

- `v <= 0` 硬置零 → **后退永远 0 分**，不是负分。
- 超过 `tar_speed` 也不再加分（`clamp_min`）。

**L582-599 `strike_reward`**

```python
for agent in (ego, opponent):
    force = sensors[f"contact_sensor_{agent}_torso"].data.force_matrix_w   # [B,1,2,3]
    forces.append(force[:, 0].sum(dim=1).norm(dim=-1))
return (forces[1] - forces[0]) * target_body_weights[0]
```

- `forces[0]` = 打我躯干的力（对手打的），`forces[1]` = 打对手躯干的力（我打的）。
- `target_body_weights` 长度必须为 1，否则抛错——因为已经固定成 torso 了，参数是历史遗留。

**L602-632 `hit_reward`**

当前表里**没有调度**（legacy 形状奖励）。逻辑：两腕到所有目标的距离 → 先对目标平均再对手平均 → `exp(-mean/σ)`。留作备用。

### 2.5 `active_hit_shaping_reward` L635-691

**L661-672**

```python
ego_torso_vel = body_vel_w[:, torso_idx, :3]
wrist_vel = body_vel_w[:, ego_body_ids, :3] - ego_torso_vel[:, None, :]   # [B,H,3]
```

速度和 2.2 一样是"相对自己的躯干"，剔除整体冲刺。

**L674-679 最近目标**

```python
diff = targets_pos.unsqueeze(1) - wrist_pos.unsqueeze(2)   # [B,H,T,3]
dist = norm(diff, dim=-1)                                   # [B,H,T]
min_dist = dist.min(dim=-1)[0]                              # [B,H]
```

**L681-684 最好的收敛速度**

```python
proj_speed = sum(wrist_vel.unsqueeze(2) * dir_norm, dim=-1)  # [B,H,T]
best_proj_speed = proj_speed.max(dim=-1)[0]                  # [B,H]
```

取 max 而不是 mean：只要有任何一只手朝任何目标猛冲，就算数。

**L686-691 平滑门 + 形状**

```python
gate = sigmoid((best_proj_speed - 0.8) * 10)
hand_reward = exp(-min_dist / 1.0) * gate
return hand_reward.mean(dim=-1)
```

- 温度 10 让门在 ±0.3 m/s 内从 0.05 到 0.95，基本是软的阶跃。
- `sigma=1.0` 让 `exp(-d)` 极其平缓：d=0.5 → 0.61，d=1.5 → 0.22。**距离本身几乎不提供梯度，主要信息在门上。**
- 按手 `mean`：**两只手各出一半**。只有一只手猛冲，上限 0.5。

### 2.6 `terminate_reward` L694-707

```python
ego_fallen = root_pos_w[:, 2] < minimum_height
opponent_fallen = opponent_agent.data.root_pos_w[:, 2] < minimum_height
return opponent_fallen.float() - ego_fallen.float()
```

- `root_pos_w` = pelvis **原点** z（不是 COM，也不含 torso）。
- 官方规则是 pelvis **和** torso 取 `any`（`fall_rules.py:6`）；这里只看 pelvis，且阈值 0.4 vs 0.30。
- 返回 ±1 → 乘 1000 × 0.02 = **每步 ±20**。

### 2.7 `complete_punch_reward` L710-873（状态机）

**L748-758 准备**

`device/num_envs`，`torso_pos/vel`。刚体下标同 2.2。

**L759-769 距离门**

```python
distance_pen = distance_penalty(...min_dist, max_dist, scale) + penalty_shift
```

`distance_penalty ∈ (-1,0)`，加 `penalty_shift=1.0` 后 ∈ `(0,1)`。
**只有"完成出拳"的奖励被它缩放**，`l_complete` 标志不受影响。

**L771-792 径向速度**

```python
l_vec = l_pos - torso_pos                    # 躯干→手的向量
l_dir_xy = l_vec_xy / |l_vec_xy|             # 水平单位径向外
l_rel_vel = l_vel - torso_vel                # 去掉整体平移
l_radial_vel = sum(l_rel_vel[:, :2] * l_dir_xy, dim=-1)
```

`radial_vel > 0` = 手在**离躯干远去**（出拳），`< 0` = 收回。
**关键设计**：出拳方向定义是"相对自己躯干"，不是"朝向对手"。所以转身甩手也可能被判成出拳——这是有意的（不依赖对手），也是它便宜的原因。

**L794-807 惰性建状态**

```python
if not hasattr(env, "punch_state"): env.punch_state = {}
if asset_cfg.name not in env.punch_state:
    env.punch_state[asset_cfg.name] = {
        "phase": zeros(B,2,long), "steps": zeros(B,2,long), "max_pos_speed": zeros(B,2),
    }
```

- 二维第二轴是**手**（0 左 1 右），两只手各自独立跑状态机。
- 这个函数是 `punch_state` 的**唯一合法创建者**（见 L294 的注释）。

**L810-860 `_process_hand`（单只手的 4 个状态转移）**

```python
start_mask = (phase == 0) & (radial_vel > v_start_thresh)     # 0 -> 1
if start_mask.any(): phase[start_mask]=1; steps[start_mask]=0; max_pos[start_mask]=radial_vel[start_mask]

active_mask = phase == 1
if active_mask.any(): steps[active_mask] += 1; max_pos[active_mask] = maximum(max_pos, radial_vel)

success = active_mask & (radial_vel < 0) & (-radial_vel >= retract_ratio * max_pos) & (steps <= max_steps)
timeout = active_mask & (steps > max_steps)
reset   = success | timeout  ->  phase=0, steps=0, max_pos=0
```

逐条：

1. **出发**：`v_r > 0.75 m/s`（手向外甩得够快）。
2. **追踪峰值**：记录窗口内最大外甩速度。
3. **完成**：向外之后**反向收回**，且收回速度 ≥ `0.3 × 峰值`，且总步数 ≤ 40（0.8 s）。
4. **超时**：0.8 s 内没收回来 → 状态清零，**不给分也不罚**。

注意 `success` 里的 `radial_vel < 0` 在 `max_pos > 0` 时其实已被 `-v >= 0.3*max_pos` 蕴含（v>0 时 `-v<0` 恒不成立），写出来只是让条件自解释、并防 `max_pos=0` 的退化情形。

**L842-844 发钱**

```python
reward = zeros_like(radial_vel); reward[success_mask] = base_reward
```

`base_reward=1.0`，权重 0.8，再乘距离门 → **实际支付 = 0.016 × 距离门**。

**L856-859 写回**

```python
phase[:, hand_idx] = hand_phase      # 视图回写（其实 hand_phase 就是视图，冗余但无害）
```

**L862-873 汇总 + 暴露标志**

```python
state["l_start"]=l_start; state["r_start"]=r_start
state["l_complete"]=l_complete; state["r_complete"]=r_complete
total = reward_l + reward_r
return total * distance_pen if dist_rescale else total
```

这四个键是 `alternating_punch_reward` / `hand_balance_reward` 的**唯一输入**，每步覆盖写，不需要 reset。

### 2.8 脚部两项 L876-971

**L876-883 `_asset_body_ids_for_sensor`**

```python
selected = names[body_ids] if isinstance(body_ids, slice) else [names[i] for i in body_ids]
return [asset.body_names.index(name) for name in selected]
```

把"传感器里的下标"翻译成"articulation 里的下标"。当前两边都是 `BODY_NAMES`，是恒等映射；写成这样是为了 `mujoco_env.py:904` 那句注释的情况（传感器和 articulation 顺序可能不一致）。

**L886-915 `foot_slip_penalty`**

```python
is_contact = max(norm(net_contact_forces[:, :, body_ids], dim=-1), dim=1)[0] > threshold
foot_planar_velocity = norm(body_lin_vel_w[:, ids, :2], dim=2)
return sum(is_contact * foot_planar_velocity, dim=1)
```

`[B,6,2,3] → norm → [B,6,2] → max over 6 → [B,2]`，然后逐脚乘、求和。**只有"触地且在滑"才罚。**

**L918-971 `foot_lift_reward`**

未调度。`is_lifted = ~contact`，`(z - min_height)/(max-min)` 截断到 `[0,1]`，逐脚求和。奖励"抬脚"，与 `foot_slip` 互补。

### 2.9 `alternating_punch_reward` L974-1016

**L990-994 读状态**

```python
state = getattr(env, "punch_state", {}).get(ego)
if state is None or "l_complete" not in state: return zero
```

防御性返回 0，保证列表顺序调错时不崩。

**L996-1002 上次是哪只手**

```python
env.punch_alt_state[ego]["last"] = full((B,), -1, long)   # -1 未知 / 0 左 / 1 右
```

**L1004-1006 回合重置**

```python
if hasattr(env, "episode_length_buf"):
    last[env.episode_length_buf == 0] = -1
```

**这行永远不会触发**（见第 4 节 #3）。

**L1008-1015 判定与更新**

```python
alt = (l_complete & (last == 1)) | (r_complete & (last == 0))
reward = alt.float() * bonus
last = where(l_complete, 0, last); last = where(r_complete, 1, last)
```

"上次右手、这次左手"才算交替。同一只手连着打不付钱。

### 2.10 `hand_balance_reward` L1019-1070

**设计动机**（docstring）：单手是局部最优；惯用手被挡住时策略宁可僵住，因为"换手"没有奖励。所以给"少用的那只手**开始**出拳"付钱——**不要求打中**。

**L1046-1050 计数器**

```python
st = {"l": zeros(B), "r": zeros(B)}   # 本回合左右手出拳次数
```

**L1053-1057 回合清零**：`n_l[fresh]=0`，`fresh = episode_length_buf==0`，**同样永不触发**。

**L1059-1062 落后程度**

```python
total = n_l + n_r + 1.0
deficit_l = clamp(n_r - n_l + 1.0, min=0) / total
```

- `n_l == n_r` 时两者都是 `1/(2n+1)` —— 均衡时也付钱（"鼓励先出手"）。
- `n_l >> n_r` 时 `deficit_l ≈ 0`，`deficit_r ≈ 1`。
- **分母随次数增长**：`n_l=n_r=50` 时单次奖励掉到 `1/101 ≈ 0.01`。这是"随时间自动退火"的隐含机制，但也让长期训练里这项衰减——本意是每回合重来，而重置坏了（见 #3）。

**L1064-1070 发放**

```python
reward = where(l_start, deficit_l, 0) + where(r_start, deficit_r, 0)
st["l"] += l_start; st["r"] += r_start
return reward * bonus
```

### 2.11 `impulse_hit_reward` L1073-1127

**docstring 意图**：对齐官方的"20 ms 法向冲量 ≥ 5 N·s"口径，但给**连续值**（有梯度）而不是 0/1。

**L1097-1103 取瞬时力**

```python
force = sensor.data.force_matrix_w         # [B,1,2,3]，最新一个子步
if force.dim() != 4 or force.shape[1:] != (1,2,3): return zero
```

形状不符就返回 0 —— **静默降级**，方便换模型时不崩。

**L1105-1106 冲量估计**

```python
hand_force = norm(force[:, 0], dim=-1)     # [B,2]
impulse = hand_force * window_s           # N·s
```

**坑**：`force_matrix_w` 是**一个物理子步（5 ms）**的力，乘 `0.02` 相当于假设它持续 20 ms → **高估 4 倍**；而且用的是**合力模长**，含切向摩擦分量，不是官方的法向分量。

**L1108-1124 速度门**（与 2.2 同口径）

```python
wrist_vel = body_vel_w[ wrists ] - ego_torso_vel
proj = sum(wrist_vel * (tgt - wrist)/|...|, dim=-1)
gate = sigmoid((proj - 1.0) * 10)
```

**L1126-1127 成形与取最大**

```python
shaped = clamp(impulse / 5.0, 0.0, 1.5) * gate
return shaped.max(dim=1).values * bonus
```

- `clamp` 上限 1.5 → 一拳最多 1.5×权重。
- `max` 而不是 `sum`：**一次只算一只手**，双手同时打不叠，避免"抱脸双拳"被过度奖励。

### 2.12 `engagement_reward` L1130-1155

```python
delta = agent.body_pos_w[:, torso_i, :2] - opp.body_pos_w[:, opp_i, :2]
rew = exp(-((|delta| - 1.05) / 0.30)²)
```

**"站进打击距离"给钱**。1.05 m 是略大于臂展的对峙距离。σ=0.30 → d=1.35 时 0.37，d=0.75 时也是 0.37（**对称**）。
注意它**对称惩罚过近**：贴到 0.75 m 反而掉分。与 `facing/vel` 一起构成"逼近但在射程内停留"的势场。

### 2.13 `stall_penalty` L1157-1201

**L1173-1177**

```python
state = getattr(env, "punch_state", {}).get(ego)
if state is None or "hit" not in state: return zero
hit = state["hit"] > 0.5
```

**L1179-1184 惰性建计时器**

```python
state["stall_t"] = zeros(B); state["stall_n"] = zeros(B)
```

因为它们建在 `punch_state` 里，`reset_punch_state` 会自动清 ✓。

**L1186-1188**

```python
t = where(hit, 0, t + dt)   # 命中就清零，否则累加
n = where(hit, 0, n)        # 连续触发次数也清零
```

**L1190-1199 触发与倍率**

```python
trigger = t >= interval_s          # 2.0
factor = clamp(2.0 ** n, max=3.0)  # 1, 2, 3, 3, ...
reward = -amount * factor * trigger.float()   # -40 / -80 / -120
t = where(trigger, t - interval_s, t)         # 扣掉一个间隔继续累计（不归零）
n = n + trigger.float()
```

- 倍率 `2**n` 封顶 3：第 1 次 ×1、第 2 次 ×2、第 3 次起 ×3。
- `t - interval_s` 而不是 `=0`：允许"一帧补一次"，不丢时间。
- 权重 1.0 → **每次 -0.8 / -1.6 / -2.4**。

**为什么 interval 是 2 s 而不是 5 s**：`gamma=0.99`、50 Hz → 有效视野约 `1/(1-γ)/50 ≈ 2 s`。5 s 的惩罚折现后只剩 `0.99^250 ≈ 8%`，几乎学不到。**这条注释（L1160）是旧值，代码里是 2.0。**

### 2.14 `score_diff_reward` L1206-1249

**docstring 的核心论证**：60 s 的一局，`gamma=0.99` 下终局收益折现到几乎 0（`0.99^3000 ≈ 8e-14`），所以把长周期目标**切成 1 秒一片**，让信号落在视野内。

**L1228-1235**

```python
state = ...get(ego); if None or "hit" not in state: return zero
state["sd_our"], state["sd_them"], state["sd_n"] = zeros(B), zeros(B), zeros(B)
```

**L1237-1243 累加与结算**

```python
our  = sd_our  + state["hit"].float()
them = sd_them + state.get("hit_taken", zero).float()
n    = sd_n + 1.0
due  = n >= window_steps                       # 50 步 = 1 s
reward = where(due, amount * (our - them), 0)
```

**L1245-1247 清窗**

```python
sd_our = where(due, 0, our); sd_them = where(due, 0, them); sd_n = where(due, 0, n)
```

注意清的是**本步已累加过的值**，所以结算的这一帧本身也被计入（`due` 那步的 `our` 包含当前帧）。

---

### 2.15 `hand_bias_reward` L1252-1283（新增：左右手偏好）

```python
def hand_bias_reward(env, asset_cfg=..., prefer="left", bonus=1.0, penalty=0.0):
    state = getattr(env, "punch_state", {}).get(ego)
    if state is None or "l_hit" not in state:
        return zero
    l_hit = state["l_hit"].float()
    r_hit = state["r_hit"].float()
    if prefer == "left":
        return l_hit * bonus - r_hit * penalty
    return r_hit * bonus - l_hit * penalty
```

- **输入**：`offensive_hit_reward_punch` 在 L297-298 写的**逐手**有效命中标志（bool）。
- **输出**：偏好手命中 → `+bonus`，非偏好手命中 → `-penalty`（当前 0）。
- **量级**：权重 80 × bonus 1.0 × 0.02 = **左手命中每步 +1.6**。因 0.4 节的跨步效应，**一次左手接触实付 ~3.2**——而右手同样的接触只值 6.0（无额外）。注释说"+53%"是按单步算的，按整次接触算其实约 +53% 也对（3.2/6.0）。
- **与 `hand_balance` 的分工**：`hand_balance` 奖励"落后手**开始**出拳"（不要求打中），`hand_bias` 奖励"偏好手**打中**"。两者叠加时，左手从"开始"到"命中"整条路径都被加钱。
- **风险**：`prefer` 是固定值，训练早期若左手命中长期为 0，这 3.2 分是拿不到的，等于没有；后期一旦学会，左手会**过量使用**（没有对称的右手补偿）。

## 3. 求值顺序与状态依赖

`terms("robot_A")` 每一帧实际的执行序（= 列表顺序）：

```
1  action_rate_l2          R: action_managers
2  foot_slip_penalty       R: net_forces_w_history
3  joint_limit             R: joint_pos, soft_limits
4  facing_reward           R
5  vel_reward              R
6  strike_reward           R: force_matrix_w
7  active_hit_shaping      R
8  terminate_reward        R
9  energy_saving_penalty   R
10 offensive_hit_reward_punch   R: force_matrix_w_history   W: punch_state.hit / l_hit / r_hit
11 impulse_hit_reward           R: force_matrix_w
12 engagement_reward            R
13 defensive_hit_penalty_punch  R: force_matrix_w_history   W: punch_state.hit_taken
14 complete_punch_reward        R: body_pos/vel              W(建): punch_state + phase/steps/max_pos,
                                                                W: l_start/r_start/l_complete/r_complete
15 alternating_punch_reward     R: l_complete/r_complete     W: punch_alt_state
16 hand_balance_reward          R: l_start/r_start           W: hand_balance_state
17 stall_penalty                R: hit                       W: stall_t/stall_n
18 hand_bias                    R: l_hit / r_hit             （无状态）
19 score_diff_reward            R: hit, hit_taken            W: sd_our/sd_them/sd_n
```

四条硬约束：

1. **10 必须在 14 之前**（否则 `hit` 不存在 → `stall`/`score_diff` 恒 0）。
2. **14 必须最先碰 `punch_state`**（否则 `10` 建空 dict → `14` 崩 `KeyError: 'phase'`）。
3. **15/16 必须在 14 之后**（否则读不到 `l_complete`/`l_start`）。
4. **18 必须在 10 之后**（否则读不到 `l_hit`/`r_hit`）。

一个容易忽略的时序：`env.step()` 里 **奖励在 `_reset` 之前算**（`mujoco_env.py:594-599` vs `633`），所以"本步结束的回合"仍然拿完整奖励，随后 `reset_punch_state` 清零。

---

## 4. 已确认的坑（改奖励前先看这个）

**#1 `terminate_reward` 的量级压过一切**
`mujoco_env.py:589` 的终止条件是 `fallen`，而 `fallen` 需要 `ko_confirmation_s=3` 秒确认（`mujoco_env.py:543-550`）。这 3 秒里 `terminate_reward` **每步都在付 ±20**，合计可达 **±3000**，而一次干净命中约 +10。且它用的是 `root_z < 0.4`，官方是 `pelvis/torso < 0.30`（`fall_rules.py`），**低于 0.4 但没到 0.3 时也会付钱**。

**#2 `complete_punch` 的距离门在实战距离上是 0**
`min_dist=0.5, max_dist=1.0, scale=0.05` → 中点 0.75 m、过渡宽 0.05。`engagement_reward` 鼓励的 1.05 m 处系数是 **0.0025** → 0.8 权重实付 `1.6e-4`。两项的"理想距离"自相矛盾。

**#3 `episode_length_buf == 0` 在求值时永假**
`mujoco_env.py:583` 先 `episode_length_buf += 1`，`633` 才 `_reset` 置 0，而奖励在 `594` 算。故 `rewards.py:1005-1006` 与 `1054-1057` 的跨回合清零**是死代码**：`hand_balance` 的 `n_l/n_r` 会在整个训练里单调累加，`deficit` 逐渐趋 0（自动退火，但不是设计意图）；`alternating` 的 `last` 跨回合残留。

**#4 命中标志跨 2 个控制步**
历史 6 帧 × 5 ms，每控制步推进 4 帧（0.4 节）→ `max over history` 的命中在**两个连续控制步**都为真。所以：
- `offensive_hit_reward_punch` 一次接触实付 ~6.0（不是 3.0）；
- `hand_bias` 一次左手接触实付 ~3.2；
- `score_diff` 一次接触计 2 帧（注释里"1 次 = 0.04"实际 ~0.08）；
- 想让"每次命中只付一次"，得自己加 `prev_hit` 边沿检测。

**#5 `impulse_hit_reward` 的窗口口径偏大**
`force_matrix_w` 是 5 ms 子步的力 × `window_s=0.02`（`rewards.py:1106`）→ 相对官方 20 ms 法向积分**高估 4 倍**，且含切向。想让数值和官方的 5 N·s 对齐，应乘 `0.005` 并只取法向，或直接按 4 个子步累加。

**#6 硬编码下标**
`defensive_hit_penalty_punch` 用 `sensor_cfg2.body_ids[2]` 当 torso、`sensor_cfg1.body_ids[2]/[3]` 当左右腕（`rewards.py:376-399`）。`terms()` 里那两个列表**顺序不能动**。

**#7 `stall_penalty` 注释过期**
L1160 写 "每 5 秒"，实际 `interval_s=2.0`（`mujoco_rewards.py:234`）。注释里的折现论证是对的，数值是旧的。

**#8 `hand_bias` 没有对称项**
`penalty=0` 时右手命中不扣分，所以最优解是"左手猛打 + 右手也别停"，而不是"改用左手"。若目标是纠正 100% 右手，这项目前只会**增加总出拳量**，未必改变偏好比例。要改比例得让 `penalty>0` 或把 bonus 改成按"本回合左手占比"给。

---

## 5. 改奖励时的检查清单

1. **量级**：`每秒贡献 = weight × 典型返回值`。写进表之前先算一遍，和现有项比一个数量级内。
2. **状态**：新 term 若读写 `punch_state`，确认 (a) 谁创建、(b) 排在被依赖者之后、(c) 键名会被 `reset_punch_state` 清掉。
3. **边沿**：任何"按步计数/触发"的命中判定，都要考虑 #4 的 2 步重复。
4. **形状**：`force_matrix_w` 只对 `_torso` 传感器有意义；`net_forces_w_history` 是全刚体合并力。
5. **门控**：`exp(-x/σ)` 里 σ 常常是方差不是 std；`sigmoid((x-thr)*T)` 里 T=10 基本等于阶跃。
6. **日志**：新名字会直接出现在 `{role}/reward/{name}`，看训练曲线就能验证量级。
7. **对称性**：凡是 hardcode `prefer`/`left` 的项，都要问"另一侧是否有等价的补偿"。