#!/usr/bin/env python3
"""从 match.json 提取对战统计。

冲量一律用官方字段 normal_impulse_ns（20ms 窗口内的法向冲量累积），
不要用 peak_force × 20ms 估算——那会高估。

用法: python3 tools/match_stats.py <match.json>
"""
import collections
import json
import math
import sys

path = sys.argv[1] if len(sys.argv) > 1 else None
if not path:
    sys.exit("用法: python3 tools/match_stats.py <match.json>")

d = json.load(open(path))
F = d["frames"]
S = d["summary"]

print("=" * 58)
print(f"比分 {S['final_score']}  结束 {S['end_reason']}  "
      f"命中 {S['hit_count']}  摔倒 {S['fall_count']}")
print("=" * 58)

# ---------- 接触质量（官方冲量）----------
imps, valid, reasons = [], 0, collections.Counter()
thr, win = 5.0, 20
by_hand = collections.Counter()
by_actor = collections.Counter()
for f in F:
    for e in (f.get("contacts") or []):
        v = e.get("normal_impulse_ns")
        if v is not None:
            imps.append(float(v))
        if e.get("valid"):
            valid += 1
            by_hand[e.get("hand")] += 1
            by_actor[e.get("actor")] += 1
        reasons[e.get("reason")] += 1
        if e.get("impulse_threshold_ns"):
            thr = float(e["impulse_threshold_ns"])
        if e.get("impulse_window_ms"):
            win = int(e["impulse_window_ms"])

if imps:
    imps.sort()

    def pct(q):
        i = min(len(imps) - 1, max(0, int(round(q * (len(imps) - 1)))))
        return imps[i]

    print(f"\n【接触质量】官方 normal_impulse_ns（{win}ms 窗口，门槛 {thr:.1f} N·s）")
    print(f"  接触事件 {len(imps)} 次，判分有效 {valid} 次（{100*valid/len(imps):.1f}%）")
    print(f"  P50 {pct(.5):.2f}   P90 {pct(.9):.2f}   P99 {pct(.99):.2f}   最大 {imps[-1]:.2f}")
    print(f"  中位数距门槛还差 {thr - pct(.5):.2f} N·s")
    print(f"  原因分布: {dict(reasons.most_common(4))}")

# ---------- 左右手 ----------
print("\n【左右手】（只统计判分有效的命中）")
if valid:
    for h in ("left", "right"):
        print(f"  {h:5s}: {by_hand.get(h, 0):4d} 次")
    r, l = by_hand.get("right", 0), by_hand.get("left", 0)
    print(f"  右/左 = {r/max(l,1):.1f} 倍" + ("   ← 明显偏手" if r / max(l, 1) > 3 else ""))
else:
    print("  没有任何有效命中")

# ---------- 分角色 ----------
print("\n【分角色】")
for a, label in ((0, "红方(先手)"), (1, "蓝方(后手)")):
    print(f"  {label}: 有效命中 {by_actor.get(a, 0)} 次")
if by_actor:
    print(f"  红/蓝 = {by_actor.get(0,0)} : {by_actor.get(1,0)}"
          + ("   ← 先手优势明显" if by_actor.get(0, 0) > 2.5 * max(by_actor.get(1, 0), 1) else ""))

# ---------- 距离 ----------
dist = [math.dist(f["root_pos"][0][:2], f["root_pos"][1][:2]) for f in F]
print("\n【距离分布】")
print(f"  平均 {sum(dist)/len(dist):.2f} m，最近 {min(dist):.2f} m，最远 {max(dist):.2f} m")
buckets = [("<0.6 贴身", 0, 0.6), ("0.6-0.9 打击范围", 0.6, 0.9),
           ("0.9-1.2 边缘", 0.9, 1.2), ("1.2-2.0 对峙", 1.2, 2.0),
           (">2.0 远离", 2.0, 99)]
for name, lo, hi in buckets:
    n = sum(1 for x in dist if lo <= x < hi)
    bar = "█" * int(30 * n / len(dist))
    print(f"  {name:16s} {100*n/len(dist):5.1f}% {bar}")
inrange = sum(1 for x in dist if 0.6 <= x <= 1.2) / len(dist) * 100
if inrange < 20:
    print(f"  ⚠️ 只有 {inrange:.0f}% 的时间在打击范围（0.6-1.2 m）——可能在避战")

# ---------- 移动 ----------
mv = [sum(math.dist(F[i]["root_pos"][j][:2], F[i - 1]["root_pos"][j][:2])
          for i in range(1, len(F))) for j in (0, 1)]
print(f"\n【移动】红 {mv[0]:.1f} m，蓝 {mv[1]:.1f} m")
print(f"\n【模型】model_id {S.get('model_id', ['?'])[0][:24]}…")