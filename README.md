# HoloBoxing：人形机器人拳击强化学习工作区

基于 [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) 的人形机器人（G1）拳击策略训练、导出、对战与回放分析代码。

上层策略采用 spherical PPO 学习 32 维 latent，经冻结的 5 点参考 decoder 输出 225 维目标（骨盆、左右手腕 yaw、左右脚踝 roll × 5 个未来帧），再由冻结的 HoloMotion V2 运动跟踪 ONNX 下层控制器跟踪为关节目标。本仓库在官方 HoloMotion 基础上补充了拳击训练奖励、课程/自博弈/倒地起身训练、ONNX 导出与对局分析工具。

## 仓库内容

```text
.
├── docs/                    # 项目文档、训练记录与示意图
│   ├── 交接文档.md          # 从零搭建环境与获取官方资源
│   ├── 命令速查.md          # 训练 / 对战 / 分析命令速查
│   ├── 训练手册.md          # 自己动手版训练说明
│   ├── atk训练史.md         # 训练实验谱系与踩坑记录
│   ├── 交接-训练失败原因总表.md
│   ├── 版本总表.md
│   └── assets/              # 示例 GIF / 关键帧
├── train/                   # 训练、导出、汇总入口脚本
├── tools/                   # 回放分析、对战统计、版本汇总与端侧检查工具
├── overlay/                 # 相对上游 HoloMotion 的改动快照
│   └── holoboxing/
│       └── training/        # 奖励、环境、spherical RL、训练配置等
├── patches/                 # 相对上游的 git diff 补丁
├── boxing                   # 一站式命令入口（validate/match/summary/train...）
└── setup-docker.sh          # Ubuntu 上安装 Docker + NVIDIA Container Toolkit 的脚本
```

不入库的内容：Python 虚拟环境、HoloMotion 上游代码/模型/数据、训练 checkpoint、ONNX 权重、HDF5 回放、日志与离线镜像包。详见 [.gitignore](.gitignore) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 主要功能

- **拳击奖励系统**：`overlay/holoboxing/training/tasks/combat/mdp/rewards.py` 在官方奖励基础上新增了大量拳击相关项，包括起身（`rise_reward`/`getup_reward`）、出拳形态与完整出收拳（`complete_punch_reward`、`hand_balance_reward`）、左右交替与连击（`alternating_punch_reward`、`combo_reward`）、有效命中冲量与裁判口径（`impulse_hit_reward`、`referee_impulse_shaping`、`referee_score_reward`）等；各项说明见 [REWARDS.zh.md](overlay/holoboxing/training/tasks/combat/mdp/REWARDS.zh.md)。
- **训练流程**：`train/03_rl.sh` 支持站桩、自博弈、多对手混合、`INIT=prior/sl/policy/resume` 热启动/续训、木桩距离与倒地注入比例等环境变量。
- **导出与端侧检查**：`train/04_export.sh` 导出 ONNX；`tools/check_bpu_ops.py`、`tools/preflight.sh` 做接口与端侧算子检查。
- **对战与回放分析**：`tools/analyze_replay.py`、`tools/behavior_report.py`、`tools/versions.py` 等用于统计命中频率、冲量、部位分布与版本对比。
- **奖励配置存档**：`overlay/holoboxing/training/configs/` 保留了历史奖励/PPO 配置（`rewards-*`、`explore*`、`sample-*` 等）。

> 示例：`docs/assets/getup.gif` 为模型倒地后自主翻身、收腿、跪起并站立的动作回放（关键帧见 `docs/assets/keyframes.png`）。

## 快速开始

### 1. 前置依赖

- Linux + NVIDIA GPU（训练需要 MuJoCo Warp / PyTorch GPU；评估与对战可用官方 Docker 镜像）
- Python 3.11 环境（本工作区命名为 `.venv-holoboxing`，见官方 HoloMotion 安装说明）
- 上游 HoloMotion 代码、官方资源包与冻结下层模型；获取方式见 [docs/交接文档.md](docs/交接文档.md)

```bash
# 在上游仓库固定 commit 附近复现
git clone https://github.com/HorizonRobotics/HoloMotion.git
git -C HoloMotion checkout f52dd81

# 资源（HoloMotion_assets/holoboxing）与下层模型（models/holomotion-v2）
# 参考 docs/交接文档.md；下层模型也可按上游文档：
#   python -m holoboxing download --directory models/holomotion-v2
ln -sfn ../../HoloMotion_assets HoloMotion/thirdparties/HoloMotion_assets
```

### 2. 应用本仓库改动

`overlay/` 是按上游 `f52dd81` 生成的完整覆盖快照，包含所有修改文件和新增配置：

```bash
cp -r overlay/holoboxing/. HoloMotion/holoboxing/
```

也可以只用补丁应用已跟踪文件的修改（新增配置与 `REWARDS.zh.md` 等仍需从 `overlay/` 复制）：

```bash
git -C HoloMotion apply ../patches/holoboxing-training.patch
```

### 3. 配置环境并训练

```bash
# 从仓库根目录加载环境变量（ROOT 默认取脚本上级目录，布局不同可自行覆盖）
source train/env.sh

# 示例：以某个能起身的 checkpoint 为起点，在 0.8 m 木桩上继续训练拳法
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-ko916-getup-v21-impulse-1226.json \
CONFIG=holoboxing/training/configs/explore2-lr1e-3-ent3e-3-n008.json \
MODE=standing STANDING_GAP=0.8 NUM_ENVS=900 UPDATES=64 SEED=43 \
INIT=policy CKPT=results/<checkpoint>/model_128.pt \
OUT=results/my-run \
bash train/03_rl.sh
```

更多模式（`MODE=selfplay`、多对手 `OPPONENT_MIX`、倒地注入 `HOLOBOXING_KNOCKDOWN_FRACTION` 等）见 [docs/命令速查.md](docs/命令速查.md) 与 [train/训练手册.md](train/训练手册.md)。

### 4. 导出与对战

```bash
bash train/04_export.sh results/my-run/model_64.pt results/my-run.onnx --no-bpu
./boxing summary results/my-run          # 训练指标汇总
./boxing validate results/my-run.onnx    # 官方接口检查（需要 Docker 镜像）
./boxing match results/my-run.onnx results/opponent.onnx
```

`boxing` 默认目录约定为：

```text
<ROOT>/HoloMotion                      # 上游代码（已应用 overlay）
<ROOT>/HoloMotion_assets/holoboxing    # 官方资源
<ROOT>/models/holomotion-v2            # 冻结下层 ONNX
<ROOT>/HoloMotion/results              # 训练输出与对战结果
```

## 文档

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
