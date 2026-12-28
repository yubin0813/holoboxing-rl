# 两条血统

| 血统 | 名字 | 起点 | 特点 |
|---|---|---|---|
| 打野拳 | `atk*` | prior（随机策略）+ 纯 RL 试错 | 战术强、动作粗糙 |
| 正规班 | **`ice*`** | 人类示范 → 监督学习 → RL | 动作标准、双手，需要学战术 |

## ice 血统的三步

```bash
# ① 监督学习（51 秒）：学人类动作
EPOCHS=8 OUT=results/ice-1 bash train/02_sl.sh

# ② 打木桩热身（32 轮）：学会"敢出拳"
INIT=sl CKPT=results/ice-1/epoch_000008.pt \
NUM_ENVS=512 UPDATES=32 MODE=standing OUT=results/ice-1-hu \
boxing train rl

# ③ 正规军（64 轮）：陪练用野拳最强 + v2，学战术
INIT=policy CKPT=results/ice-1-hu/model_32.pt \
NUM_ENVS=512 UPDATES=64 MODE=selfplay OUT=results/ice-1-rl \
OPPONENT_MIX=results/atk13/model_73.pt,results/atk4/model_96.pt \
boxing train rl

# ④ 验收：盲测，打赢 atk13 才算成功
.venv-holoboxing/bin/python tools/blind_test.py results/ice-1-rl --top 2
```
