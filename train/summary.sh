#!/usr/bin/env bash
# 汇总任意一次训练的关键指标：bash train/summary.sh results/boxing-warmup2
set -euo pipefail
D=${1:?用法: bash train/summary.sh <训练输出目录>}
[ -f "$D/metrics.jsonl" ] || { echo "找不到 $D/metrics.jsonl" >&2; exit 1; }
python3 - "$D/metrics.jsonl" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
import os, re

# --- 奖励权重：优先读训练时的快照，否则用历史记录兜底 ---
RUN_DIR=os.path.dirname(sys.argv[1])
KNOWN={
 "atk4":{"offensive_hit_reward_punch":80.0,"complete_punch_reward":0.8},
 "atk6":{"offensive_hit_reward_punch":80.0,"complete_punch_reward":0.8},
 "atk7":{"offensive_hit_reward_punch":80.0,"complete_punch_reward":0.8},
 "atk11":{"offensive_hit_reward_punch":80.0,"complete_punch_reward":0.8},
}
W={}
_snap=os.path.join(RUN_DIR,"reward-config","mujoco_rewards.py")
if os.path.isfile(_snap):
    _lines=open(_snap).read().split("\n")
    for _i,_l in enumerate(_lines):
        _m=re.match(r'\s*"([a-z_]+)",\s*$', _l)
        if _m:
            _v=re.match(r'\s*(-?[\d.e+-]+),\s*$', _lines[_i+1])
            if _v: W[_m.group(1)]=float(_v.group(1))
for _k,_v in KNOWN.get(os.path.basename(RUN_DIR.rstrip("/")),{}).items():
    W.setdefault(_k,_v)

def hit_rate(r):
    """命中数 / 挥拳数（权重不同的两项先各自归一，再相除）"""
    wh=W.get("offensive_hit_reward_punch"); wp=W.get("complete_punch_reward")
    if not wh or not wp: return None
    h=r.get("ego/reward/offensive_hit_reward_punch",0.0)/wh
    p=r.get("ego/reward/complete_punch_reward",0.0)/wp
    return (h/p) if p>1e-9 else None

if os.environ.get("ALL") == "1":
    n=min(30,len(rows))
    keys=[k for k in sorted(rows[-1]) if not k.startswith('ego/reward/')]
    rew=[k for k in sorted(rows[-1]) if k.startswith('ego/reward/')]
    def avg(k):
        v=[r.get(k) for r in rows[-n:]]
        if all(isinstance(x,(int,float)) for x in v): return sum(v)/n
        return None
    print(f"== 训练进程 ==")
    for k in ('iteration','elapsed_seconds','total_role_transitions'):
        print(f"  {k:26s} {rows[-1].get(k)}")
    print(f"\n== 算法诊断（末 {n} 轮均值）==")
    for k in ('ego/kl','ego/max_minibatch_kl','ego/clip_fraction','ego/entropy','ego/value',
              'ego/surrogate','ego/max_abs_log_ratio','ego/zero_ratio_count',
              'amp/loss','amp/gradient_penalty','local_recovery_count'):
        a=avg(k)
        print(f"  {k:26s} {a:.5f}" if a is not None else f"  {k:26s} {rows[-1].get(k)}")
    print(f"\n== 结局指标（末 {n} 轮均值）==")
    for k in ('ego/task_reward','ego/style_reward','ego/done_fraction','ego/fallen_fraction'):
        a=avg(k); print(f"  {k:26s} {a:.5f}")
    _hrs=[hit_rate(r) for r in rows[-n:] if hit_rate(r) is not None]
    _hr=(sum(_hrs)/len(_hrs)) if _hrs else None
    print(f"  {'命中数/挥拳数':26s} {(f'{_hr:.1%}' if _hr is not None else '—')}")
    print(f"\n== 奖励分项（末 {n} 轮均值，已含权重）==")
    tot=0.0
    for k in rew:
        a=avg(k) or 0.0; tot+=a
        print(f"  {k.replace('ego/reward/',''):30s} {a:+.5f}")
    print(f"  {'合计(=task_reward)':30s} {tot:+.5f}")
    sys.exit(0)
print(f"{'it':>4} {'task':>8} {'style':>7} {'fall%':>6} {'facing':>7} {'vel':>7} "
      f"{'strike':>7} {'shape':>7} {'hit':>6} {'punch':>6} {'alt':>6} {'bal':>6} {'命中率':>7} {'kl':>7}")
step=max(1,len(rows)//10)
for r in rows:
    if r['iteration']%step==0 or r['iteration']==len(rows):
        g=lambda k: r.get(k,0.0)
        print(f"{r['iteration']:>4} {g('ego/task_reward'):>8.3f} {g('ego/style_reward'):>7.3f} "
              f"{g('ego/fallen_fraction')*100:>6.1f} {g('ego/reward/facing_reward'):>7.3f} "
              f"{g('ego/reward/vel_reward'):>7.3f} {g('ego/reward/strike_reward'):>7.3f} "
              f"{g('ego/reward/active_hit_shaping_reward'):>7.3f} "
              f"{g('ego/reward/offensive_hit_reward_punch'):>6.4f} {g('ego/reward/complete_punch_reward'):>6.4f} "
              f"{g('ego/reward/alternating_punch_reward'):>6.4f} "
              f"{g('ego/reward/hand_balance_reward'):>6.4f} "
              f"{(f'{hit_rate(r):.1%}' if hit_rate(r) is not None else '—'):>7} {g('ego/kl'):>7.4f}")
print(f"\n共 {len(rows)} 轮, {rows[-1]['elapsed_seconds']:.0f} 秒, 每轮 {rows[-1]['elapsed_seconds']/len(rows):.1f} 秒")
print("列说明: shape=贴身shaping hit=命中 punch=完整出拳 alt=左右交替 bal=落后手出拳 命中率=命中/挥拳")
PY
