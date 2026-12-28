# ice1 训练手册（[256,128] 新 ice 血统 + 头部奖励）

> 目标：从 `ice-1` 监督学习检查点重训一条 ice 血统，**先木桩学会打重，再自博弈学会打头**，
> 最后用实战验收：`behavior_report` 的【部位】里 `head` 有效命中 > 0，总命中不下降、零摔倒。
>
> 本文所有命令都在 `~/robot_boxing` 下执行；训练一律用本机 venv，**不要套 docker**。
> 关联文档：`命令速查.md`（命令/奖励/契约）、`交接-训练ice加头部奖励.md`（头部奖励设计）、
> `交接-训练失败原因总表.md`（按报错查修法）。

---

## 0. 为什么选这条路线（和交接文档原计划的差异）

交接文档原计划从 `v0-heavy/model_256.pt`（[512,256]）加头部奖励，但：

1. **[512,256] 只能拿自己当陪练**。阵中唯一的 [512,256] 检查点就是 v0-heavy 本身，
   而 atk4/atk6/atk13/atk14 **全是 [256,128]**，混用会报 `size mismatch`（失败总表 A1，
   `ice3-head` 就是这么挂的）。
2. **原方案已经跑过**：`ice4-head`（v0-heavy 起点、对手 v0-heavy、head 400、256 轮）。
   训练指标是历史最好（末轮 hit 0.00472、head 0.0718），但实战 vs atk4 是 **0:1001 被 KO**。
   用 `behavior_report` 复盘这场（`match-1109-144920`）得到很有价值的结论：
   - 它确实学会了**只打头**：72 次接触 **100% 落在 head**；
   - 但**打不动**：head 冲量 P50 只有 **0.91 N·s**（门槛 5.0）；
   - **左手 0%**；10.6 秒就摔倒被 KO。
   → 头部通道和「找头」都没问题，**缺的是「打得重 + 抗摔 + 双手」**。

所以本方案改用 [256,128] 的 **ice-1（监督学习，人类示范）** 为起点：
- 宽度与整个 atk 血统一致 → **可以拿 atk4/atk6/atk13/atk14 当陪练**（A1 陷阱不存在）；
- 训练配方改用 `rewards-atk14.json` 的定稿结构（[256,128] 上实测能打赢 atk4：
  atk14-stable 三场 33:7 / 12:0 / 3:0、零摔倒，其中对 atk4 是 33:7），它自带「打重 + 出拳形态 + 左右交替 + 落后手」；
- 在此基础上叠加交接文档的头部奖励 `head_hit=400`。

两条血统的独有价值仍然保留：ice 的动作来自人类示范（正规、双手），atk 的战术/力量来自 RL。

---

## 1. 训前已核对（2026-11-11 09:12）

| 检查项 | 结果 | 结论 |
|---|---|---|
| `results/ice-1/epoch_000008.pt` | `hidden_dims=(256,128)`，SL 格式 | ✅ 唯一可用起点 |
| `atk4/model_96.pt` / `atk6/model_239.pt` / `atk13/model_73.pt` / `atk14-stable/model_64.pt` | 全部 `(256,128)` | ✅ 可当陪练，不会 A1 |
| `rewards-ice1-stand.json` / `-play.json` / `-play-head150.json` | 26/26 项、无未知键、无漏项、无参数签名冲突 | ✅ 可加载 |
| 头部奖励代码 | `head_hit`/`diag_head` 已注册；`head_hit_reward` 已是 20ms 积分口径 | ✅ 无需改奖励代码 |
| 头部传感器 | mujoco_physics/mujoco_env 的 sha256 与 `ice4-head`（head 非零那次）完全一致；`smoke-head` 当年 `head_hit`=0.0122、`diag_head`=4.9e-6 | ✅ 通道通了 |
| 对手 ONNX（验收用） | `atk4-c96-bpu.onnx`、`atk6-v3-bpu.onnx`、`atk14.onnx` 都在 | ✅ |
| 磁盘 | `/` 剩 16 G（单炉约 130 MB） | ✅ |
| 显存 | RTX 4060 8 GB，512 envs ≈ 4.9 GB 是上限，1024 必 OOM | 全流程用 512 |
| `results/ice1-stand`、`results/ice1-play` | 不存在 | ✅ OUT 不冲突（A4） |

随时可重跑宽度自检：

```bash
cd ~/robot_boxing && source train/env.sh && cd HoloMotion
.venv-holoboxing/bin/python - <<'PY'
import torch
for p in ("results/ice-1/epoch_000008.pt", "results/atk4/model_96.pt",
          "results/atk6/model_239.pt", "results/atk13/model_73.pt"):
    d = torch.load(p, map_location="cpu", weights_only=False)
    print(f"{p:42s} {tuple(d['config']['hidden_dims'])}")
PY
```

> 注意：`boxing train rl` 脚本内部会 `cd HoloMotion/`，所以它后面的 `results/...`、
> `holoboxing/training/configs/...` 都是**相对 HoloMotion/** 写。`boxing match` 不 cd，
> 所以要写 `HoloMotion/results/xxx.onnx`。

---

## 2. 流程总览

| 阶段 | 做什么 | 关键变量 | 预计耗时 | 产物 |
|---|---|---|---|---|
| 4.1 冒烟 | 确认 atk 线改代码后头部通道仍通 | 128 envs × 8 轮 | ~2 min | `results/ice1-smoke` |
| 4.2 阶段1 | 木桩热身：从 SL 学会出重拳 | 512 envs × 256 轮（不够可续训） | ~25 min（+12～25 min 续训） | `results/ice1-stand` |
| 4.3 阶段2 | 自博弈：对 atk4+atk6，加 head 400 | 512 envs × 256 轮 | ~26 min | `results/ice1-play` |
| 4.4 挑点 | 按 imp/head/摔倒率挑检查点 | — | 1 min | 选中某个 `model_N.pt` |
| 4.5 导出 | 检查点 → ONNX | — | ~2 min | `HoloMotion/results/ice1.onnx` |
| 4.6 验收 | 打 atk4 / atk14，看 head 有效命中 | — | ~8 min | `match-*` + 报告 |

总 GPU 时间 **约 60–70 分钟**；若阶段1 需要续训可能到 **~90 分钟**。中途可停（每 150 秒存一次档，见 4.2）。

---

## 3. 开新终端先做

```bash
cd ~/robot_boxing && source train/env.sh
```

---

## 4. 逐段命令

### 4.1 冒烟（约 2 分钟，**必做**）

atk 血统这几周一直在改 `rewards.py`/`mujoco_rewards.py`，先花 2 分钟证明头部通道没被改坏。
用 v0-heavy（[512,256]）+ 现成的 `rewards-ice-head.json`（head 400 + `diag_head` 1.0）：

```bash
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice-head.json \
INIT=policy CKPT=results/v0-heavy/model_256.pt \
CONFIG=holoboxing/training/configs/ice-rl-big2.json \
NUM_ENVS=128 UPDATES=8 MODE=standing OUT=results/ice1-smoke \
CHECKPOINT_SECONDS=100 boxing train rl
```

看数（不占显卡）：

```bash
boxing summary results/ice1-smoke --all | sed -n '/奖励分项/,$p'
```

判读：

| 结果 | 结论 | 下一步 |
|---|---|---|
| `head_hit` 非零（历史 1e-3～1e-2 量级，非零即可） | ✅ 头部通道通 | 进 4.2 |
| `head_hit` = 0 但 `offensive_hit_reward_punch` 非零 | ❌ 头通道又断了 | 先查 `git diff` 有没有把 `head` 传感器/注册改回；仍不行走交接文档 §6 几何代理兜底 |
| 两个都 0 | ice 这 8 轮没打到人 | 加到 `UPDATES=16` 或 `NUM_ENVS=512` 再冒一次 |

> `diag_head` 是「头部冲量 ≥5 N·s 的步数占比」，数值极小（历史 2e-6～5e-6）很正常，
> 只要非 0 就算通过。`head_hit` 对任何头部接触都非零（不设 5 N·s 门槛）。

### 4.2 阶段1：木桩热身（约 25 分钟）

从**监督学习**检查点起（`INIT=sl`，不是 `policy`），配置必须是 [256,128] 的 `explore2.json`：

```bash
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-stand.json \
INIT=sl CKPT=results/ice-1/epoch_000008.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=standing \
CHECKPOINT_SECONDS=150 OUT=results/ice1-stand \
boxing train rl
```

- 这一阶段 `strike_reward=0`、`head_hit=0`：唯一目标是**从人类示范里学出「打得重」**。
- 每 150 秒存档一次（256 轮约 25 分钟 → 约 10 个 `model_N.pt`）。
- 进度：

```bash
boxing summary results/ice1-stand
```

健康区间（说实话：木桩阶段是慢的。官方链从 SL 起累计 **480 轮**木桩才 hit 0.0017，
之后 v0-heavy 再练 256 轮才 hit 0.0037 / imp 0.013）：

| 指标 | 期望 | 说明 |
|---|---|---|
| `hit` | 从 0 涨到 **≥0.0005 算在学**，**≥0.001 算健康** | 对照标准见下 |
| `imp`（`boxing summary --all` 里 `impulse_hit_reward`） | 从 0 涨到 **≥0.002**（健康 0.005+） | 打重的直接信号 |
| `fallen_fraction` | **≤0.5%** | 涨了先降 `vel_reward`（见 §6） |
| `stall_penalty` | 应一直 0（本阶段权重 0） | 别被 0 吓到 |
| `fail`/NaN | 无 | 有就查失败总表 |

**阶段1 出口标准**：最后一个存档 `hit ≥0.001` 且 `imp ≥0.002`。
不满足就按 §8 续训 128～256 轮（不要换配方、不要从零重来）。

挑阶段1出口（**别默认最后一轮**）：

```bash
python3 tools/pick_checkpoint.py HoloMotion/results/ice1-stand
```

规则：**`imp` 峰值 + 摔倒率 ≤0.5%**，且 `hit ≥0.001`。把选中的 `model_N.pt` 记下来。

### 4.3 阶段2：自博弈 + 头部奖励（约 26 分钟）

起点 = 4.2 挑出的检查点；陪练 = atk4（v2）+ atk6（v3），**同宽 [256,128]**：

```bash
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-play.json \
INIT=policy CKPT=results/ice1-stand/model_<4.2选中的轮次>.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=selfplay \
OPPONENT_MIX=results/atk4/model_96.pt,results/atk6/model_239.pt \
OPPONENT_REFRESH=32 OPPONENT_POOL=2 \
CHECKPOINT_SECONDS=150 OUT=results/ice1-play \
boxing train rl
```

- `head_hit=400`（比躯干 offensive 150 高 2.7 倍），`diag_head=0`（头部命中看 `head_hit` 就够）。
- 想更狠的陪练可把 `OPPONENT_MIX` 追加 `results/atk13/model_73.pt`（难度更高，建议第一炉先不加）。
- 进度（每 32 轮看一次）：

```bash
python3 - <<'PY'
import json
rows=[json.loads(l) for l in open('HoloMotion/results/ice1-play/metrics.jsonl')]
for r in rows[::32]+[rows[-1]]:
    print(r['iteration'],
          'hit %.5f' % r.get('ego/reward/offensive_hit_reward_punch',0),
          'head %.5f' % r.get('ego/reward/head_hit',0),
          'imp %.5f' % r.get('ego/reward/impulse_hit_reward',0),
          'stall %+.4f' % r.get('ego/reward/stall_penalty',0),
          'fall %.3f' % r.get('ego/fallen_fraction',0))
PY
```

| 指标 | 含义 | 判据 |
|---|---|---|
| `head` | 头部命中（已乘权重 400） | **从 0 涨起来就算通**（对照：ice4-head 中后段 0.05～0.07） |
| `hit` | 躯干命中 | 不能掉到阶段1末的一半以下，否则就是「偏科只打头」 |
| `imp` | 20ms 积分命中 | 继续涨，说明还在往「打重」走 |
| `fall` | 摔倒率 | ≈0；涨了见 §6 |
| `stall` | 本配方权重 0，恒 0 正常 | — |

### 4.4 挑点（**最重要的一步**）

```bash
python3 tools/pick_checkpoint.py HoloMotion/results/ice1-play --top 3
```

选择规则（ice4-head 的血泪教训：那炉实战 0:1001，但指标上 `imp` 峰值其实出现在 93 轮附近，最后一轮并不是最好）：

1. `imp` 峰值优先；
2. `head > 0`（说明打到过头）；
3. `fallen_fraction ≤ 0.5%`（超过就宁可退一档）；
4. **不要**默认 `model_256.pt`。

### 4.5 导出 ONNX

先快速导（验收用，不剪枝）：

```bash
bash train/04_export.sh results/ice1-play/model_<4.4选中的轮次>.pt results/ice1.onnx --no-bpu
```

验收通过、准备交付时再导端侧版并跑门禁（预检脚本会逐帧验证剪枝一致性）：

```bash
bash train/04_export.sh results/ice1-play/model_<轮次>.pt results/ice1-bpu.onnx
bash tools/preflight.sh HoloMotion/results/ice1-bpu.onnx
```

看到 `✅`/退出码 0 才算可交付；有 `⚠️` 说明这个检查点不适合剪枝，换 4.4 的次优档再试。

### 4.6 实战验收（**必须**，训练指标好 ≠ 实战强）

```bash
# 主判据对手：atk4（和 ice4-head 被打 0:1001 的同一对手，可直接对比）
boxing match HoloMotion/results/ice1.onnx HoloMotion/results/atk4-c96-bpu.onnx

# 第二场：和更强的 atk14 打（看差距）
boxing match HoloMotion/results/ice1.onnx HoloMotion/results/atk14.onnx
```

找到最新一场并出报告：

```bash
M=$(ls -dt HoloMotion/results/match-* | head -1)
python3 tools/match_stats.py "$M/match.json"                          # 比分/命中/冲量
.venv-holoboxing/bin/python tools/behavior_report.py "$M" --json      # 【部位】head/torso 有效数
```

> ⚠️ 你手头这版 `tools/match_stats.py` **不打印「有效命中打哪」**。
> 看 head/torso 要用 `tools/behavior_report.py` 的【部位】段（它按 `target_body` 统计：
> 接触数、有效数、P50/最大冲量）。两个工具都是纯 CPU，不占显卡。

验收判据（对照交接文档 §5）：

| 指标 | 目标 | 现基线（ice4-head vs atk4） |
|---|---|---|
| **【部位】head 有效命中** | **> 0** | 0（ice 血统全是 0） |
| head 接触次数 | ≥30（占接触比例看得见） | 72 次但 0 有效（P50 0.91） |
| 总命中 | ≥7 左右（不低于 ice 基线） | 0（被 KO） |
| 摔倒 | **0** | 1 次 → 被 KO |
| 左手占比 | ≥20%（保留双手机制） | 0% |

**判据只有一条硬线：`behavior_report` 的【部位】里 `head` 的「有效」> 0。**
其余是「不许退步」的护栏。

---

## 5. 时间 / 显存

| 项 | 值 |
|---|---|
| 512 envs 每轮 | 5.5–5.9 s（实测 v0-heavy/ice4-head/atk24） |
| 256 轮 | ≈25 min |
| 128 envs 冒烟 8 轮 | ≈1.5 min |
| 显存 | 512 envs ≈4.9 GB（8 GB 卡上限），128 envs ≈1.3 GB |
| 每炉磁盘 | 约 130 MB（`.runtime` 1.6 GB 训练后自动删） |
| **训练时禁止**跑 match/bench/validate | 会抢显存把训练撑爆（失败总表 A5） |

---

## 6. 参数旋钮（一次只改一个，跑 100 轮看方向）

| 症状 | 改哪个 JSON 的哪一项 | 怎么改 |
|---|---|---|
| 打头太偏、总命中掉 | `rewards-ice1-play.json` 的 `head_hit` 400 | 改用现成的 `rewards-ice1-play-head150.json`（head 150 = 与躯干同档） |
| 还是打得轻（imp 不涨） | `impulse_hit_reward` | 150 → 300；先看 `match_stats` 的 P50/P90 再定 |
| 左手消失（match 左手 0%） | 加 `left_hand_shaping` | 30～50，`threshold_ns: 1.0`，`vel_threshold: 0.5`（照 `rewards-atk17-left.json`） |
| 绕圈/被动（stall 一直负、距离 >1.2 m） | `stall_penalty` | 0 → 1.0；或 `engagement_reward` 1.2 → 1.5 |
| 摔倒多 | `vel_reward` | `weight 1.5, tar_speed 1.2` → `weight 0.5, tar_speed 0.5`（ice 官方基线值）；仍多再把 `terminate_reward` 3000 → 5000 |
| 阶段1 学不会出拳（hit <0.001） | 先延轮数 | 见 §8 续训 128～256 轮；别急着换配方 |

> 纪律（命令速查 §12.5）：一次只改一个数；JSON 必须写全表（本文两份已是全表）；
> 改完另存新文件名（如 `rewards-ice1-play-v2.json`），命令里同步换路径。

---

## 7. 异常对照（按终端关键词查）

| 看到 | 原因 / 修法 |
|---|---|
| `size mismatch for latent_policy.0.weight` | 宽度混了。本方案起点/对手全是 [256,128] 且 §1 已核对；若手动换了检查点，先跑 §1 的宽度自检 |
| `输出目录已存在且非空` / 退出码 2 | 换 `OUT` 名（加日期），例如 `OUT=results/ice1-stand-$(date +%m%d-%H%M)` |
| `CUDA out of memory` | `NUM_ENVS` 降到 256；确认没在同时跑 match/bench |
| `KeyError: 'phase'` | 奖励顺序问题（`complete_punch_reward` 建 state，自定义项要排它后面）；本方案注册顺序已正确 |
| `head_link` 相关 `tuple.index(x): x not in tuple` | 有人在代码里用了 `body_names.index("head_link")`；头只能走 `self.host.body("p1_head_link").id` 或 head 传感器 |
| `TypeError: head_hit_reward() got an unexpected keyword argument` | 改了函数签名但注册表参数没跟上；跑 §1 的校验脚本（本次已过） |
| `Regenerate the supervised checkpoint...` | SL 来源校验（失败总表 B1，已打过补丁）；改用 `results/ice-1/epoch_000008.pt` 并确认 `supervised/training.py` 的放行仍在 |
| 训练正常但所有奖励都是 0 | 静默为零（失败总表 D1）。用 `boxing summary <run> --all` 逐项看，先证明非零再谈训练 |
| `head_hit` 恒 0 而 `offensive_hit` 非零 | 头通道问题：重跑 4.1 冒烟；仍 0 则走交接文档 §6 几何代理兜底 |
| 磁盘满 | `rm -rf HoloMotion/results/*/.runtime`（脚本正常退出会自动删） |

---

## 8. 不够好时怎么续（不要从零重来）

阶段1 出拳不够猛（`hit` 停在小数点后 4 位）→ 续训（`resume` 保留优化器和对手池，轮次累计）：

```bash
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-stand.json \
INIT=resume CKPT=results/ice1-stand/model_256.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=128 MODE=standing \
CHECKPOINT_SECONDS=150 OUT=results/ice1-stand2 \
boxing train rl
```

阶段2 头部有了但打不重 / 想多练一炉 → 同样用 `INIT=resume` 从挑中的档续 128～256 轮
（`OUT` 换新名；注意续训**不要**改奖励 JSON，否则按失败总表的纪律应换 `INIT=policy` 重开）。

> `resume` 会校验代码/奖励快照，若期间改过 `.py` 需要 `--allow-resume-code-change`；
> 只改 JSON 时用 `INIT=policy` 更省事（优化器重置，轮次从 0 计）。

---

## 9. 复现与记录

- 训练启动时 `train/03_rl.sh` 会把奖励**代码 + JSON** 一起存进 `results/<run>/reward-config/`
  （本次已补上 JSON 快照，以前只存 `.py`，见命令速查 §12.6 的坑）。
  复现一炉：
  ```bash
  ls HoloMotion/results/ice1-play/reward-config/
  ```
- 跑完把「起点 / JSON / 轮数 / 挑中的检查点 / 对战胜负 / head 有效命中」记一笔到
  `版本总表.md`（或交接文档），否则一周后没人知道这炉在测什么。

---

## 10. 一页版命令（确认 §1 全绿后照抄）

```bash
cd ~/robot_boxing && source train/env.sh

# 0) 冒烟（head_hit 非零才继续）
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice-head.json \
INIT=policy CKPT=results/v0-heavy/model_256.pt \
CONFIG=holoboxing/training/configs/ice-rl-big2.json \
NUM_ENVS=128 UPDATES=8 MODE=standing OUT=results/ice1-smoke \
CHECKPOINT_SECONDS=100 boxing train rl
boxing summary results/ice1-smoke --all | sed -n '/奖励分项/,$p'

# 1) 阶段1：木桩（约 25 min）
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-stand.json \
INIT=sl CKPT=results/ice-1/epoch_000008.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=standing \
CHECKPOINT_SECONDS=150 OUT=results/ice1-stand boxing train rl
python3 tools/pick_checkpoint.py HoloMotion/results/ice1-stand

# 2) 阶段2：自博弈 + head 400（约 26 min；CKPT 换成上一步挑的）
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-play.json \
INIT=policy CKPT=results/ice1-stand/model_XXX.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=selfplay \
OPPONENT_MIX=results/atk4/model_96.pt,results/atk6/model_239.pt \
OPPONENT_REFRESH=32 OPPONENT_POOL=2 \
CHECKPOINT_SECONDS=150 OUT=results/ice1-play boxing train rl
python3 tools/pick_checkpoint.py HoloMotion/results/ice1-play --top 3

# 3) 导出 + 验收（CKPT 换成本步挑的）
bash train/04_export.sh results/ice1-play/model_XXX.pt results/ice1.onnx --no-bpu
boxing match HoloMotion/results/ice1.onnx HoloMotion/results/atk4-c96-bpu.onnx
M=$(ls -dt HoloMotion/results/match-* | head -1)
python3 tools/match_stats.py "$M/match.json"
.venv-holoboxing/bin/python tools/behavior_report.py "$M"
```

---

## 11. 双手进攻版（2026-11-16 起，从打靶子开始）

> 用户目标变更：不再优先"加头部奖励"，而是把 ice1 先改成**双手进攻**，从木桩（standing）阶段开始。

### 11.1 阶段1：打靶子（standing）

配方：`holoboxing/training/configs/rewards-ice1-2hand-stand.json`（30 项全表，不依赖 `.py` 默认）。

| 相对默认的关键改动 | 值 | 原因 |
|---|---|---|
| `strike_reward` | 0 | 木桩不还手，否则推木桩白拿钱 |
| `defensive_hit_penalty_punch` | 0 | 木桩不攻击，防守项无意义（也避免噪声） |
| `left_hand_shaping` | **50**（threshold 2.0 N·s / vel 0.5） | 唤醒左手，给"伸左手"连续梯度 |
| `alternating_punch_reward` | 5 | 左右交替 |
| `hand_balance_reward` | 2 | 补落后手 |
| `combo_reward` | 150（full_dt 0.5 / window 1.0） | 两拳间隔越短越值钱，练连击节奏 |
| `head_hit` / `diag_head` | 0 | 打头留到阶段2；先练双手直拳 |
| `diag_left`/`diag_right`/`diag_l_start`/`diag_r_start` | 0.1 | 只为在日志里看左右手次数（奖励可忽略） |

命令（从 ice-1 监督学习权重起，`INIT=sl`）：

```bash
cd ~/robot_boxing && source train/env.sh
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ice1-2hand-stand.json \
INIT=sl CKPT=results/ice-1/epoch_000008.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=standing \
CHECKPOINT_SECONDS=150 OUT=results/ice1-2hand-stand \
boxing train rl
```

看数（每 32 轮）：

```bash
python3 - <<'PY'
import json
rows=[json.loads(l) for l in open('HoloMotion/results/ice1-2hand-stand/metrics.jsonl')]
for r in rows[::32]+[rows[-1]]:
    print(r['iteration'],
          'hit %.5f' % r.get('ego/reward/offensive_hit_reward_punch',0),
          'imp %.5f' % r.get('ego/reward/impulse_hit_reward',0),
          'left %.4f' % r.get('ego/reward/left_hand_shaping',0),
          'diagL %.2e' % r.get('ego/reward/diag_left',0),
          'diagR %.2e' % r.get('ego/reward/diag_right',0),
          'combo %.5f' % r.get('ego/reward/combo_reward',0),
          'fall %.4f' % r.get('ego/fallen_fraction',0),
          'task %+.4f' % r.get('ego/task_reward',0))
PY
```

**阶段1 验收（打靶子）**：
1. `hit` 从 0 涨到 ≥0.001（最好 0.003+）；
2. **左手参与**：`diag_left > 0` 且和 `diag_right` 同量级（目标左右有效命中比 ≤2:1）；
3. `left_contact_diag` 从 0 涨起来（左手接触强度在增长）；
4. `fallen_fraction ≤0.5%`；`kl` 稳定。
达不到 → 先加轮数/调 `left_hand_shaping`，别急着上自博弈。

### 11.2 阶段2（等阶段1结果后再开）：自博弈双手 + 打头

- 起点：阶段1 挑 `imp` 峰值且左右均衡的 `model_N.pt`；
- 配方：阶段1 的全表 + `head_hit` 打开（先 150，再视情况 400）+ `defensive` 恢复 -1~-150；
- 对手：`OPPONENT_MIX=results/atk4/model_96.pt,results/atk6/model_239.pt`（[256,128]，同宽）；
- 命令框架同 `README-ice1.md §4.3`，把 `HOLOBOXING_REWARD_SET` 换成阶段2的 JSON 即可。
