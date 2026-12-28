# atk 训练谱系（atk1 → atk34）

> 更新：2026-11-16
> 作用：**每个版本试了什么、结论是什么、证据在哪**。数值细节看 `版本总表.md`（自动生成）与 `deepseek.md`。
> 路径相对 `HoloMotion/`（`boxing train rl` 会在仓库内 `cd`），导出/对战类命令相对仓库根。

---

## 0. 三代划分

| 代 | 时间 | 主线 | 结果 |
|---|---|---|---|
| **第一代** | 11-03 ~ 11-07 | 打桩 → 自博弈 → 找到"能用"的奖励口径 | 产出 v2 / v3 / atk11 / **atk13（线上 9:1，第 3）** / **atk14（5 战全胜）** |
| **第二代** | 11-09 ~ 11-11 | 左手线 + 多对手池 + 噪声/熵小实验 | 左手失败（0 命中）；池化与 engagement 有小幅收益；产出 **atk24-eng082** |
| **第三代** | 11-11 ~ 11-16 | 连击 → 摔倒惩罚 → 钩拳 → 骨盆防守 + 冰1 双手线 | 产出 **atk34-defpelvis（当前最强）**；冰1 双手线打靶成功 |

---

## 1. 第一代（11-03 ~ 11-07）

| 日期 | 版本 | 模式 | 起点 | 对手 | 轮数 | imp 峰 | 命中峰 | 结论 |
|---|---|---|---|---|---|---|---|---|
| 11-03 | atk1（已删） | standing | prior | 木桩 | 256 | 0 | 0 | sample.json 噪声 0.1 → **完全不动** |
| 11-03 | atk2（已删） | standing | prior | 木桩 | 256 | 0 | 0.00146 | 噪声 0.25 → **第 182 轮首次命中**（8e-05） |
| 11-03 | atk3 | standing | atk2/model_256（resume） | 木桩 | 768 | 0 | 0.00521 | 打桩能中，**上真人 0 胜** |
| 11-04 | **atk4 = v2** | selfplay | atk3/model_1024 | 自己 | 512 | 0 | 0.01017 | 11:8，**只因对手走进射程** |
| 11-04 | atk5（已删） | selfplay | atk4/model_96 | 自己 pool8 | 512 | — | — | 并发 bench **OOM 崩**，无产物 |
| 11-04 | **atk6 = v3** | selfplay | atk4/model_96 | atk3/model_1024 | 384 | 0 | 0.01053 | 10:9，P90 2.14，0 摔 |
| 11-04 | atk7 | selfplay | atk6/model_239 | atk3/model_1024 | 384 | 0 | 0.00857 | 砍塑形 → **只剩 3 命中**（2:1） |
| 11-05 | atk8 = v4 | selfplay | atk6/model_239 | atk3/model_1024 | 384 | 0 | 0.03142 | 训练 0.024，实战 **3:1000 自摔 / 5:13 输** |
| 11-05 | atk9 | — | — | — | — | — | — | 无记录 |
| 11-05 | atk10 | selfplay | atk8/model_384 | atk4/model_96 | 256 | 0.00743 | 0.00443 | 首加 impulse/terminate → **0:0 绕圈不打** |
| 11-05 | atk11 | selfplay | atk8/model_384 | atk4/model_96 | 256 | 0.00745 | 0.00508 | impulse→150、terminate→1000 → **34:4 胜 v2** |
| 11-05 | atk12（已删） | selfplay | atk11/model_101 | MIX v2+atk11 | 256 | — | — | 首次多对手混合，无有效结论 |
| 11-05 | **atk13** | selfplay | atk11/model_101 | MIX v2+v3 | 256 | **0.03030** | 0.01001 | **线上 9 胜 1 负，排名第 3**（用 model_73） |
| 11-07 | **atk14-stable** | selfplay | atk13/model_73 | MIX v3+v2 | 64 | 0.00777 | 0.00708 | terminate 3000 + 判定高 0.30 + 20ms 积分 → **5 战全胜 0 摔** |

**这一代学到的三件事**

1. **网络宽度不是瓶颈**：`[256,128]` 足够；升到 `[512,256]`（ice 线）反而更差，还断掉与 atk 系列的互练能力。
2. **奖励口径 > 塑形强度**：atk10 0:0 → atk11 34:4，唯一变化是 impulse 权重 40→150、terminate 5→1000、加 engagement。
3. **训练指标≠战绩**：atk8 训练命中 0.024（当时最高），实战 3:1000 自摔。

---

## 2. 官方奖励 / SL 线（11-06 ~ 11-09，全灭，留档警示）

| 日期 | 版本 | 起点 | 结果 |
|---|---|---|---|
| 11-06 | v0-official / -b / -c | ice-2 SL | 命中始终 0~0.0012，**练不出来** |
| 11-06 | v4-prior-control | prior | 0.00008，证明"官方奖励 + prior 起点"不行 |
| 11-07 | v5-atk3-long | ice-1 SL | 0.00016，SL 起点 + 官方奖励仍打不动 |
| 11-07 | v0-official-d | 续训 | 0.00236，慢但方向对 |
| 11-07 | v0-heavy | v0-official-d | 20ms 积分 + 重 impulse → 0.00415，但**实战 1:1001 自摔被 KO** |
| 11-09 | ice6-sl-warm / ice6-sl-rl | ice-2 SL | 0.0004，**实战 0:8** |
| 11-09 | ice4-head | v0-heavy | **0:1001** 自摔 |
| 11-09 | ice3-head | — | 宽度不匹配（`[512,256]` vs `[256,128]`）崩 |

**结论**：官方原始奖励 + AMP style（style 实际主导）+ SL 起点 = 学不出拳。
这条线在 11-09 终止，11-16 只保留了 ice1 的 **SL 起点 + 双手打靶**（不沿用官方奖励）。

---

## 3. 第二代（11-06 单变量批次 ~ 11-11）：左手线 + 池化

| 日期 | 版本 | 模式 | 起点 | 对手 | 轮数 | imp 峰 | 命中峰 | 结论 |
|---|---|---|---|---|---|---|---|---|
| 11-09 | atk17-left | selfplay | atk14/model_64 | MIX v2+v3+atk13 | 45 | 0.01144 | 0.00806 | 手动停，只作探路 |
| 11-09 | atk17-left-stand | standing | atk14/model_64 | 木桩 | 128 | 0.01144 | 0.01123 | 左手塑形 50 起效，指标高于 atk14 |
| 11-09 | atk17-left-sp2 | selfplay | atk17-stand/model_128 | MIX v2+v3+atk13 | 128 | 0.01343 | 0.01172 | 接活对手后可保持 |
| 11-09 | atk17-left-sp3 | selfplay | atk17-stand/model_128 | MIX atk3+v3 | 128 | 0.03070 | 0.02051 | 换强对手后冲量上去了 |
| 11-10 | atk17-stand.onnx | — | — | v2 | — | — | — | **3:9 输**，左手线暂不如 atk14 |
| 11-10 | atk18-left5-stand（目录已删） | standing | atk17-stand/model_128 | 木桩 | 128 | — | 0.01392 | 左手 5 N·s 硬门槛，训练命中历史最高之一 |
| 11-10 | atk18-left6（目录已删） | selfplay | atk18-left5/model_128 | MIX atk3+v3 | 128 | — | 0.02197 | **7:8 输 v2 / 12:8 胜 v3** |
| 11-06 | atk18 | selfplay | atk13/model_73 | MIX v2+v3 | 128 | 0.03098 | 0.00977 | 加 stall + score_diff → 11:8 胜 v3、1:3 输 atk11 |
| 11-06 | atk20-explore | selfplay | atk13/model_73 | MIX v2+v3 | 128 | 0.02316 | 0.00146 | 噪声 0.45/熵 0.03 → **更差** |
| 11-06 | atk21-left300 | selfplay | atk13/model_73 | MIX v2+v3 | 128 | 0.02845 | 0.00415 | 噪声 0.3/熵 0.02 → 更差 |
| 11-06 | atk24-base | selfplay | atk13/model_73 | MIX v2+v3 | 64 | 0.02951 | 0.01025 | 基线（HAND_PENALTY=0） |
| 11-06 | atk24-penalty | selfplay | 同上 | 同上 | 64 | 0.02866 | 0.01147 | hand_penalty=1.0，**无差别** |
| 11-06 | atk24-paired | **paired** | 同上 | — | 64 | 0.00311 | 0.00220 | **双方都训直接崩**（指标腰斩） |
| 11-10 | atk20-stand | standing | atk18-left5/model_128 | 木桩 | 64 | 0.01460 | 0.01465 | 木桩上命中继续涨 |
| 11-10 | atk21-eng085 | selfplay | atk18-left5/model_128 | MIX atk3+v3 | 128 | 0.02935 | 0.02246 | engagement 1.05→0.85（实测命中间距 P95≈0.85） |
| 11-10 | atk23-pool | selfplay | atk14/model_64 | **6 对手大池** | 256 | 0.02774 | 0.02124 | 池 6 × 每 32 轮换，防单一对手过拟合 |
| 11-11 | atk24-eng082 | selfplay | atk14/model_64 | MIX v3+v2 | 128 | 0.01126 | 0.00879 | 姿态/engagement 调整 → 后续 v2 27:8 / v3 15:3 |

**这一代学到的**

1. **左手：能碰到、打不重**。三次给钱（1 N·s 门槛 → 5 N·s 硬门 → 160 权重）都没换来有效命中；线上回放里左手能打到头（5 秒 54 次接触），但冲量全 <2.4 N·s。
2. **`paired` 模式不可用**：双方都训 → 指标腰斩（0.0031 vs 0.029），因为双方在互相"喂"。
3. **噪声/熵不是杠杆**（atk7、atk20-explore、atk21-left300 三次验证）。
4. **池化/engagement 是有效的小杠杆**（atk23-pool、atk24-eng082）。

---

## 4. 第三代（11-11 ~ 11-16）：连击 / 摔倒 / 钩拳 / 骨盆防守

| 日期 | 版本 | 起点 | 轮数 | imp 峰 | 命中峰 | 结论 |
|---|---|---|---|---|---|---|
| 11-11 | atk27-freq | atk24-eng082/model_128 | 128 | 0.00986 | 0.00757 | **作废**：JSON 路径写错 → 静默用默认值（`deepseek.md` §10.1） |
| 11-11 | **atk28-combo-b** | atk24-eng082/model_128 | 128 | 0.03225 | 0.02783 | 首版连击 150：命中 **+13.6%**、imp **+15.9%**、摔倒 −17.5% |
| 11-11 | atk28-control | atk24-eng082/model_128 | 128 | 0.02870 | 0.02368 | 连击的对照组 |
| 11-11 | **atk30-term6k** | atk28-combo-b/model_128 | 128 | 0.03436 | 0.03027 | terminate 3000→6000 + 对手自倒打折 → **修掉 KO**，v3 29:10 |
| 11-12 | atk31-hook-warm | atk30-term6k/model_128 | 32 | 0.01563 | 0.01685 | 钩拳课程热身 |
| 11-12 | atk31-hook-rl | atk31-hook-warm/model_32 | 128 | 0.02880 | 0.02905 | 接 RL |
| 11-12 | **atk32-hook-close** | atk30-term6k/model_128 | 128 | 0.03356 | 0.03247 | 左钩拳 reach 0.8 → **左手首次出现接触 3.3%**，v2 29:10 |
| 11-12 | atk33-left-pay | atk32-hook-close/model_128 | 128 | 0.03254 | 0.03101 | 左手再给钱 → **仍 0 有效命中** |
| 11-16 | **atk34-defpelvis** | atk30-term6k/model_128 | 128 | **0.03637** | 0.03198 | 骨盆防守 −150 + 左手进攻清零 → **v2 34:9 / v3 20:5 & 26:5、0 摔** |
| 11-16 | **ice1-2hand-stand** | ice-1 SL epoch_000008 | 512 | 0.01170 | 0.01172 | 打靶双手成功（左右均衡），导出 `ice1-2hand.onnx`，起点 model_463 |
| 11-16 | ice1-2hand-play | ice1-2hand/model_463 | 256 | — | — | 自博弈 vs atk3，**进行中** |

**这一代学到的**

1. **连击奖励小幅有效**（+14% 命中），但它是"补拳速度"，不是"出拳频率"。
2. **自摔 = 致命**：比赛一次摔 −1000 直接判负，训练只罚 −120；atk28c 曾 6:1002 被 KO，terminate 加倍后修掉。
3. **左手只能当防守手**（atk34：接触 5.2%、有效命中 0）。要左手进攻得走 ice1 的 SL 双手起点，不是加钱。
4. **骨盆命中在训练里原本不可见**（官方判分算骨盆）；补通道后用于**防守侧**，atk34 被打次数从 10/场降到 5/场。

---

## 5. 当前基准与战绩

基准固定 4 场：**v2 红/蓝 + v3 红/蓝**（`atk4-c96.onnx` / `atk6-v3.onnx`）。
晋升门槛：v2 合计 ≥55、v3 合计 ≥22、摔倒 0。

| 模型 | v2 | v3 | 摔倒 | 备注 |
|---|---|---|---|---|
| atk14-stable/model_64 | 69:12 | 28:3 | 0 | 老基准，长期最稳 |
| atk24-eng082/model_128 | 27:8 | 15:3 | 0 | atk28~30 起点 |
| atk28-combo-b | 80:16 | 18:7 / 6:1002 KO | 1 | 进攻最强但有 KO 前科 |
| atk30-term6k | — | 29:10 | 0 | 修掉 KO |
| atk32-hook-close | 29:10 | — | 0 | 左手首次有接触 |
| **atk34-defpelvis** | **34:9** | **20:5 / 26:5** | 0 | **当前最强候选** |

线上：`atk13/model_73` 提交过，**9 胜 1 负，第 3**；atk14 之后未再提交。

---

## 6. 已被证伪（别重走）

| # | 试过什么 | 结论 |
|---|---|---|
| 1 | 只调噪声/熵（atk7、atk20-explore、atk21-left300） | 行为不变，指标更差 |
| 2 | 清理塑形奖励（atk7 砍到 3 命中） | 直接废 |
| 3 | 训练对手太强（atk8 打 atk3） | 训练指标高，实战 5:13 |
| 4 | impulse 用 5 ms 单步力 × dt | 高估 4 倍；必须 20 ms 积分 |
| 5 | 木桩模式留 `strike_reward` | 推木桩白拿钱 |
| 6 | 头部奖励 | 头接触 11 次 vs 躯干 1291 次，一次都没过 5 N·s |
| 7 | 网络升到 `[512,256]`（ice 线） | 更差，且与 atk 系列无法互练 |
| 8 | `stall_penalty` interval 写 5 s | 超出 gamma≈2 s 视野，等于没写 |
| 9 | 官方奖励 + AMP style + SL 起点（v0/ice 全系） | 学不出拳，多次自摔 KO |
| 10 | `MODE=paired`（atk24-paired） | 指标腰斩，双方互相喂 |
| 11 | 左手加钱（atk17/atk18/atk33 三次） | 能碰到但打不重，有效命中恒 0 |
| 12 | JSON 覆盖静默失效（atk27-freq） | 文件路径错 → 跑的是默认权重，整炉白跑 |

---

## 7. 证据索引

| 想查 | 去哪 |
|---|---|
| 每轮的指标曲线 | `HoloMotion/results/<run>/metrics.jsonl` |
| 那炉的奖励代码快照 | `results/<run>/reward-config/`（含 `rewards.json`，若用了 JSON 覆盖） |
| 起点/对手/超参 | `results/<run>/inputs.json`、`config.json` |
| 对局回放与比分 | `results/match-*/`（`match.json` + `replay.hdf5`） |
| 自动汇总表 | `版本总表.md`（`boxing versions` 生成） |
| 当前结论/计划 | `deepseek.md` §3 / §6 / §11 |
| 奖励口径审计 | `analysis/reward-*.md`、`analysis/referee-alignment-implementation.md` |
| 对战行为分析 | `analysis/<match 名>/`（`analyze_replay.py` / `replay_fk.py` 产出） |

---

## 8. 现在在哪

- **最强候选**：`results/atk34-defpelvis/model_128.pt`（v2 34:9、v3 20:5/26:5、0 摔）。
- **正在跑**：`results/ice1-2hand-play`（冰1 双手 stage2，对手 atk3，256 轮）。
- **已实现待验证**：裁判口径对齐三项（`referee_hit_reward` / `referee_impulse_shaping` / `referee_defense_penalty`），配方 `rewards-referee-v1.json`，等 GPU A/B。
- **优先级**：见 `deepseek.md` §11（P0 连续失衡惩罚 / P0′ 裁判口径 A/B / P1 左手重击…）。