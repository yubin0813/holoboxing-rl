<div align="center">

# HoloBoxing RL

**人形机器人拳击强化学习：以高频出拳与有效命中为主线**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo Warp](https://img.shields.io/badge/MuJoCo%20Warp-900%20envs-1a7f37)](https://github.com/google-deepmind/mujoco_warp)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Built on HoloMotion](https://img.shields.io/badge/Built%20on-HoloMotion-0969da)](https://github.com/HorizonRobotics/HoloMotion)

</div>

> 从拿到这个比赛项目开始，主线就是**拳击**：让他敢出拳、出拳密、打得中、打得重。
> 后来发现只靠站立拳击未必能赢下所有对局，才把“倒地起身”作为后期补充能力加入；它是支线，不是项目的起点。

<p align="center">
  <img src="docs/assets/match-exchange.gif" alt="1181 与 1969 的真实对战片段：双方在近距离连续出拳，比分从 0:0 上升到 9:5" width="640">
</p>

<p align="center"><sub>真实对战片段：1181（红）vs 1969（蓝），60 秒完整比分 61:35，双方 0 摔倒 / 0 KO；这里截取第 2–8 秒的连续出拳</sub></p>

## 一眼看懂

| 项目 | 内容 |
|---|---|
| 任务 | G1 人形机器人拳击：60 秒一局，有效命中看 20 ms 内 ≥ 5 N·s 冲量，连续倒地 3 秒判 KO |
| 上层策略 | spherical PPO，32 维 latent；观测 1097 维，输出 225 维参考目标 |
| 动作表示 | 骨盆 + 双腕 yaw + 双脚踝 roll，共 5 个关键点 × 5 个未来帧 × 9 维 |
| 下层控制 | 冻结 HoloMotion V2 运动跟踪 ONNX，50 Hz 控制 / 200 Hz 物理 |
| 训练规模 | 单卡 512–900 并行环境，128 轮约 13–18 分钟 |
| 主要实验 | 打桩、selfplay、多对手池、连击/冲量/骨盆奖励、倒地起身、热启动续训 |
| 项目特色 | 固定基准 + 单变量实验 + 回放行为分析；成功和失败的训练曲线都保留 |

## 真实对战：有效命中与左右手分布

<p align="center">
  <img src="docs/assets/match-stats.png" alt="1181 对 1969 的累计有效命中、每 10 秒命中数和左右手部位分布" width="980">
</p>

这场 60 秒对局最终有效命中 **61:35**：1181 左手 30 次、右手 31 次，其中躯干 55 次、头部 6 次；命中冲量中位数约 **6.02 N·s**。这也是项目早期“先提高出拳频率与命中”的直接结果——不是单纯挥拳次数多，而是能持续把拳头送到有效区域并达到裁判冲量门槛。

## 策略链路

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="策略链路：观测经过双分支编码为 32 维 latent，再由冻结 decoder 和 HoloMotion V2 跟踪器执行，PPO 根据奖励更新" width="980">
</p>

上层策略只学习 32 维 latent。5 点 decoder 和 HoloMotion V2 下层控制器都是冻结的，因此主要的实验空间是**奖励函数、对手课程、起点 checkpoint 和训练口径**。

## 思路演变

完整记录见 **[设计思路：拳击主线与后期起身支线](docs/设计思路-从出拳到起身.md)**。

1. **起点是拳击**：先让他敢出拳、能命中，再逐步提高频率、冲量和连击。随机策略噪声 0.1 时几乎不动，0.25 时第 182 轮才首次命中；打桩能中，不代表打真人能赢。
2. **奖励定价是第一次转折**：提高冲量与终止惩罚、加入 engagement 后，同一套网络开始赢；盲目加噪声、加网络宽度并没有用。
3. **训练指标 ≠ 比赛结果**：曾有训练命中很高的版本在实战中自己摔倒被 KO；paired 双方同时训练也会互相“喂招”。之后改为固定 v2/v3 基准、红蓝互换，并只信 `match.json` 与回放。
4. **继续完善拳击**：连击提高了命中和补拳速度；左手能碰到头却打不出有效冲量；骨盆通道补齐后先用于防守；同时研究距离、节奏和压制。
5. **后期才补倒地起身**：发现单纯站立拳击可能被倒地 KO 拖垮，才加入自起训练。冷启动 256 轮陷入“贴地参考 + 锁膝不动”，热启动 128 轮学会站起，但拳法被覆盖。
6. **回到拳击难题**：冲量探针测得纯手臂约需 3.3 m/s 才能过 5 N·s；身体前冲 1.5 m/s 可把 4 m/s 拳的冲量从 6.58 提高到 8.42 N·s。v21 据此接入连续冲量奖励，但 192 轮内仍未让有效命中破冰。

## 实验记录：成功与失败都保留

### 拳法：从“挥拳”到有效命中

<p align="center">
  <img src="docs/assets/match-exchange-keyframes.png" alt="1181 对 1969 第 2 到 8 秒的六个出拳关键帧" width="980">
</p>

早期 atk 系列的主要教训是：打桩命中、训练命中和比赛有效命中是三件事。噪声 0.1 时策略几乎不动，加大到 0.25 后才出现首次命中；提高冲量奖励并加入 engagement 后，对局开始转正；而连击奖励带来的是命中后的补拳速度，不是绝对出拳频率。之后才逐步补上左右手、部位、防守和裁判口径分析。

### 拳法：起身保住了，但冲量奖励尚未破冰

<p align="center">
  <img src="docs/assets/punch-curves.png" alt="v21 续训 192 轮的出拳曲线：交替出拳缓慢上升，冲量命中始终接近零" width="760">
</p>

后期用能起身的 checkpoint 续训拳法时，`fallen_fraction ≈ 0.023`、`rise_reward ≈ 0.81`，说明起身没有退化；但 `impulse_hit_reward` 与有效命中仍接近 0。这条曲线保留在 README 中，因为它暴露了一个尚未解决的问题：**知道高效的力传导方式，不等于 PPO 能在稀疏奖励下重新探索出这个动作。**

### 后期支线：倒地起身（为弥补站立拳击的短板而加入）

发现“只靠站立拳击可能赢不下来”之后，才把倒地自起作为补充能力训练。v18 冷启动的 `fallen_fraction` 长期接近 1，探针显示它输出贴地参考并锁住膝盖；v35 热启动 128 轮后，倒地比例降到约 0.02，骨盆高度可从 0.05 m 抬到约 0.75 m。

<p align="center">
  <img src="docs/assets/getup-compare.png" alt="相同时间点的起身对比：v18 冷启动一直倒地，v35 热启动在 3 秒内站起" width="900">
</p>

<details>
<summary>展开起身回放与训练曲线</summary>

<p align="center">
  <img src="docs/assets/getup.gif" alt="v35 热启动模型倒地后自主翻身、收腿、跪起并站直" width="640">
</p>

<p align="center"><sub>v35 热启动后的完整起身回放：倒地 → 翻身收腿 → 跪起 → 站直</sub></p>

<p align="center">
  <img src="docs/assets/training-curves.png" alt="v18 与 v35 的起身奖励、倒地比例、任务奖励曲线对比" width="900">
</p>

</details>

## 仓库内容

```text
.
├── docs/
│   ├── 设计思路-从出拳到起身.md   # 拳击主线 + 后期起身支线的时间线
│   ├── 交接文档.md               # 从零搭建环境与获取官方资源
│   ├── 命令速查.md               # 训练 / 对战 / 分析命令速查
│   ├── atk训练史.md              # atk1 → atk34 的单变量实验谱系
│   ├── 交接-训练失败原因总表.md
│   ├── 版本总表.md
│   └── assets/                   # GIF、关键帧、训练曲线、架构图
├── train/                        # 训练、导出、汇总入口脚本
├── tools/                        # 回放分析、对战统计、版本汇总、端侧检查
├── overlay/                      # 相对上游 HoloMotion 的完整改动快照
│   └── holoboxing/training/      # 奖励、环境、spherical RL、配置等
├── patches/                      # 相对上游的 git diff 补丁
├── boxing                        # validate / match / summary / train 入口
└── setup-docker.sh               # Ubuntu + Docker + NVIDIA Toolkit 安装脚本
```

不入库的内容：Python 虚拟环境、HoloMotion 上游代码/模型/数据、训练 checkpoint、ONNX 权重、HDF5 回放、日志与离线镜像包。详见 [.gitignore](.gitignore) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 快速开始

### 1. 获取上游与资源

- Linux + NVIDIA GPU（训练需要 MuJoCo Warp / PyTorch GPU；评估与对战可用官方 Docker 镜像）
- Python 3.11 环境（本工作区使用 `.venv-holoboxing`，安装方式见官方 HoloMotion 文档）
- 官方资源包与冻结下层模型；完整下载步骤见 [docs/交接文档.md](docs/交接文档.md)

```bash
git clone https://github.com/HorizonRobotics/HoloMotion.git
git -C HoloMotion checkout f52dd81

# HoloMotion_assets/holoboxing 与 models/holomotion-v2 按交接文档下载
# 下层模型也可按上游文档获取：
#   python -m holoboxing download --directory models/holomotion-v2
ln -sfn ../../HoloMotion_assets HoloMotion/thirdparties/HoloMotion_assets
```

### 2. 应用本仓库改动

`overlay/` 按上游 `f52dd81` 生成，包含修改文件、新增奖励配置和说明文档：

```bash
cp -r overlay/holoboxing/. HoloMotion/holoboxing/
```

也可以只应用已跟踪文件的 diff（新增配置仍需从 `overlay/` 复制）：

```bash
git -C HoloMotion apply ../patches/holoboxing-training.patch
```

### 3. 训练

```bash
source train/env.sh

# 示例：从能起身的 checkpoint 热启动，在 0.8 m 木桩上续训拳法
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ko916-getup-v21-impulse-1226.json \
CONFIG=holoboxing/training/configs/explore2-lr1e-3-ent3e-3-n008.json \
MODE=standing STANDING_GAP=0.8 NUM_ENVS=900 UPDATES=64 SEED=43 \
INIT=policy CKPT=results/<checkpoint>/model_128.pt \
OUT=results/my-run \
bash train/03_rl.sh
```

更多模式（`MODE=selfplay`、`OPPONENT_MIX`、`HOLOBOXING_KNOCKDOWN_FRACTION` 等）见 [docs/命令速查.md](docs/命令速查.md) 与 [train/训练手册.md](train/训练手册.md)。

### 4. 导出、对战与分析

```bash
bash train/04_export.sh results/my-run/model_64.pt results/my-run.onnx --no-bpu
./boxing summary results/my-run          # 训练指标汇总
./boxing validate results/my-run.onnx    # 官方接口检查（需要 Docker 镜像）
./boxing match results/my-run.onnx results/opponent.onnx
```

常用分析工具：

```bash
python tools/behavior_report.py <match目录> --mine auto --onnx results/my-run.onnx
python tools/analyze_replay.py <replay.hdf5> --side both --outdir analysis/replay
python tools/pick_checkpoint.py results/my-run --top 5
```

`boxing` 默认目录约定：

```text
<ROOT>/HoloMotion                      # 上游代码（已应用 overlay）
<ROOT>/HoloMotion_assets/holoboxing    # 官方资源
<ROOT>/models/holomotion-v2            # 冻结下层 ONNX
<ROOT>/HoloMotion/results              # 训练输出与对战结果
```

## 文档索引

- **[设计思路：从“高频出拳”到“倒地起身”](docs/设计思路-从出拳到起身.md)**
- [交接文档：从零到能训练](docs/交接文档.md)
- [命令速查](docs/命令速查.md)
- [训练手册](train/训练手册.md)
- [atk 训练史与失败教训](docs/atk训练史.md)
- [训练失败原因总表](docs/交接-训练失败原因总表.md)
- [版本总表](docs/版本总表.md)
- [奖励项说明](overlay/holoboxing/training/tasks/combat/mdp/REWARDS.zh.md)

## 致谢与许可

本项目基于 Horizon Robotics 开源项目 [HoloMotion](https://github.com/HorizonRobotics/HoloMotion)（Apache License 2.0）及其 HoloMotion 资源/模型；本仓库不包含官方底模、资源包、训练数据或任何 checkpoint。底模 `HoloMotion_motion_tracking_model_v2.0.0` 采用 CC-BY-NC-SA-4.0 许可，请遵循上游许可与非商用限制。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

本仓库自研代码采用 [Apache License 2.0](LICENSE) 许可。`overlay/` 与 `patches/` 中基于 HoloMotion 修改的部分同样遵循 Apache-2.0，原始版权与 NOTICE 一并保留在 [NOTICE](NOTICE) 中。
