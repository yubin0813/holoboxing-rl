# 补丁说明

`holoboxing-training.patch` 由上游 HoloMotion 仓库（commit `f52dd81`）的 `git diff -- holoboxing` 生成，仅包含已跟踪文件的修改。

新增文件（奖励/PPO 配置、`REWARDS.zh.md`、`mindemon.py` 等）不在 patch 里，它们已完整放在 `../overlay/` 中。推荐直接使用 `overlay/` 覆盖：

```bash
cp -r overlay/holoboxing/. HoloMotion/holoboxing/
```

或者：

```bash
git -C HoloMotion apply ../patches/holoboxing-training.patch
cp -r overlay/holoboxing/training/configs/. HoloMotion/holoboxing/training/configs/
```

如果上游代码已更新，使用前请先核对 `git diff` 与上游版本是否兼容。
