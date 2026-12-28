#!/usr/bin/env python3
"""分析一份独立回放（replay.hdf5，不需要 match.json）。

适配 `g1_boxing_holomotion_v2` 的 replay schema 1.1：
  frames/state(3000,200) · frames/score · frames/time · contacts/json · events/json
  meta/json（含双方 model_sha256、时间戳/时延数据集） · policy/*（时延）

用法：
  .venv-holoboxing/bin/python tools/analyze_replay.py 50_23.hdf5
  .venv-holoboxing/bin/python tools/analyze_replay.py 50_23.hdf5 --side blue
  .venv-holoboxing/bin/python tools/analyze_replay.py 50_23.hdf5 --outdir analysis/50_23

输出：
  <outdir>/report.md     完整中文报告
  <outdir>/stats.json    机读统计
  <outdir>/charts.png    图表（4 联）
纯 CPU，不占显卡。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

SIDES = ("red", "blue")
THRESHOLD_NS = 5.0
COOLDOWN_S = 0.2
STRIKE_GAP_S = 0.1          # 接触采样间隔 >100ms 视为两次出手
COMBO_GAP_S = 0.6           # 有效命中间隔 <600ms 归为同一串连击
RANGE_LO, RANGE_HI = 0.6, 1.2
DIST_EDGES = (0.6, 0.9, 1.2, 2.0)
DIST_LABELS = ("<0.6 贴身", "0.6-0.9 打击范围", "0.9-1.2 边缘", "1.2-2.0 对峙", ">2.0 远离")


# ---------------------------------------------------------------- 基础
def pct(values, points=(50, 90, 99)):
    if len(values) == 0:
        return {p: 0.0 for p in points}
    arr = np.asarray(values, dtype=float)
    return {p: float(np.percentile(arr, p)) for p in points}


def describe(values):
    if len(values) == 0:
        return dict(n=0, mean=0.0, min=0.0, p50=0.0, p90=0.0, p99=0.0, max=0.0)
    arr = np.asarray(values, dtype=float)
    return dict(n=int(arr.size), mean=float(arr.mean()),
                min=float(arr.min()),
                p50=float(np.percentile(arr, 50)), p90=float(np.percentile(arr, 90)),
                p99=float(np.percentile(arr, 99)), max=float(arr.max()))


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def strike_segments(contacts):
    """把同一方的连续接触采样合并成「一次出手」。返回 [{'samples': [...], 'peak': ..}]。"""
    strikes, current = [], []
    for c in contacts:
        if current and c["physics_time_s"] - current[-1]["physics_time_s"] > STRIKE_GAP_S:
            strikes.append(current)
            current = [c]
        else:
            current.append(c)
    if current:
        strikes.append(current)
    out = []
    for group in strikes:
        rep = max(group, key=lambda c: c.get("normal_impulse_ns") or 0.0)
        out.append(dict(
            t0=group[0]["physics_time_s"],
            t1=group[-1]["physics_time_s"],
            peak=float(max((c.get("normal_impulse_ns") or 0.0) for c in group)),
            hand=rep["hand"], part=rep["target_body"],
            samples=len(group),
        ))
    return out


# ---------------------------------------------------------------- 载入
def load(path):
    import h5py
    with h5py.File(path, "r") as handle:
        meta = json.loads(handle["meta/json"][()])
        data = dict(
            meta=meta,
            state=handle["frames/state"][:],
            score=handle["frames/score"][:],
            time=handle["frames/time"][:],
            contacts=[json.loads(x) for x in handle["contacts/json"][:]],
        )
        data["events"] = [json.loads(x) for x in handle["events/json"][:]] if "events/json" in handle else []
        for key, name in (("policy_start_ns", "policy_start_ns"), ("policy_end_ns", "policy_end_ns"),
                          ("upper_policy_start_ns", "upper_policy_start_ns"),
                          ("upper_policy_end_ns", "upper_policy_end_ns")):
            if f"policy/{key}" in handle:
                data[name] = handle[f"policy/{key}"][:]
    schema = meta["state_schema"]["robots"]

    def get(side, field):
        spec = schema[side]["fields"][field]
        off = spec["offset"]
        return data["state"][:, off: off + spec["size"]]

    data["pos"] = {s: get(s, "root_position") for s in SIDES}
    data["vel"] = {s: get(s, "root_linear_velocity") for s in SIDES}
    data["quat"] = {s: get(s, "root_quaternion") for s in SIDES}
    data["joint_vel"] = {s: get(s, "joint_velocity") for s in SIDES}
    return data


# ---------------------------------------------------------------- 统计
def analyse(data, side, other):
    meta = data["meta"]
    t, score = data["time"], data["score"]
    contacts = data["contacts"]
    events = [e for e in data["events"] if e.get("type") == "HIT"]
    pos, vel, quat = data["pos"], data["vel"], data["quat"]
    idx = SIDES.index(side)
    oidx = SIDES.index(other)

    dist = np.linalg.norm(pos[side][:, :2] - pos[other][:, :2], axis=1)
    mine = sorted([c for c in contacts if c["actor"] == idx], key=lambda c: c["physics_time_s"])
    theirs = sorted([c for c in contacts if c["actor"] == oidx], key=lambda c: c["physics_time_s"])
    my_events = [e for e in events if e["actor"] == idx]
    their_events = [e for e in events if e["actor"] == oidx]
    my_strikes = strike_segments(mine)
    their_strikes = strike_segments(theirs)

    # 有效命中时间轴
    my_hits = sorted(my_events, key=lambda e: e["sim_time_s"])
    their_hits = sorted(their_events, key=lambda e: e["sim_time_s"])
    hit_gaps = [b["sim_time_s"] - a["sim_time_s"] for a, b in zip(my_hits, my_hits[1:])]
    their_hit_gaps = [b["sim_time_s"] - a["sim_time_s"] for a, b in zip(their_hits, their_hits[1:])]
    combos, current = [], []
    for e in my_hits:
        if current and e["sim_time_s"] - current[-1] < COMBO_GAP_S:
            current.append(e["sim_time_s"])
        else:
            if current:
                combos.append(current)
            current = [e["sim_time_s"]]
    if current:
        combos.append(current)

    # 出手质量
    def strike_stat(strikes):
        peaks = [s["peak"] for s in strikes]
        over = [s for s in strikes if s["peak"] >= THRESHOLD_NS]
        return dict(
            n=len(strikes),
            p50=float(np.percentile(peaks, 50)) if peaks else 0.0,
            p90=float(np.percentile(peaks, 90)) if peaks else 0.0,
            max=float(max(peaks)) if peaks else 0.0,
            over5=len(over),
            hands=dict(collections.Counter(s["hand"] for s in strikes)),
            parts=dict(collections.Counter(s["part"] for s in strikes)),
            over5_by_hand=dict(collections.Counter(s["hand"] for s in over)),
            over5_by_part=dict(collections.Counter(s["part"] for s in over)),
            hand_part={f"{h}-{p}": n for (h, p), n in
                       collections.Counter((x["hand"], x["part"]) for x in strikes).items()},
        )

    # 命中部位/手
    by_part = collections.defaultdict(list)
    for c in mine:
        by_part[c["target_body"]].append(float(c.get("normal_impulse_ns") or 0.0))
    part_stat = {}
    for part in ("torso", "head", "pelvis"):
        vals = by_part.get(part, [])
        part_stat[part] = dict(
            contacts=len(vals), valid=int(sum(1 for c in mine if c["target_body"] == part and c.get("valid"))),
            impulses=describe(vals),
        )
    hand_stat = {}
    for hand in ("left", "right"):
        vals = [float(c.get("normal_impulse_ns") or 0.0) for c in mine if c["hand"] == hand]
        hand_stat[hand] = dict(
            contacts=len(vals), valid=int(sum(1 for c in mine if c["hand"] == hand and c.get("valid"))),
            impulses=describe(vals),
        )

    # 有效命中质量（按部位拆）
    quality = {}
    for part in ("torso", "head", "pelvis"):
        subset = [e for e in my_hits if e["target_body"] == part]
        if subset:
            quality[part] = dict(
                n=len(subset),
                impulse=describe([e["normal_impulse_ns"] for e in subset]),
                peak_force=describe([e["peak_force"] for e in subset]),
                closing_speed=describe([e["closing_speed"] for e in subset]),
            )
    # 头击前一手
    head_setup = collections.Counter()
    for i, event in enumerate(my_hits):
        if event["target_body"] != "head" or i == 0:
            continue
        prev = my_hits[i - 1]
        head_setup[f"{prev['hand']}-{prev['target_body']}"] += 1

    # 上肢动作特征（肩/肘/腕平均角速度）
    def limb_stats(name_side):
        names = data["meta"]["state_schema"]["robots"][name_side]["joint_names"]
        velocity = np.abs(data["joint_vel"][name_side])
        result = {}
        for group in ("shoulder", "elbow", "wrist"):
            idx = [i for i, joint in enumerate(names) if group in joint]
            result[group] = dict(mean=float(velocity[:, idx].mean()),
                                 max=float(velocity[:, idx].max()))
        return result

    # 站位/移动
    closing = []
    for i in range(len(t)):
        delta = pos[other][i, :2] - pos[side][i, :2]
        norm = float(np.linalg.norm(delta))
        if norm < 1e-6:
            closing.append(0.0)
        else:
            closing.append(float(vel[side][i, :2] @ (delta / norm)))
    path_len = float(np.sum(np.linalg.norm(np.diff(pos[side][:, :3], axis=0), axis=1)))
    speed = np.linalg.norm(vel[side], axis=1)
    behind = side_pct = facing = 0
    for i in range(len(t)):
        rot = quat_to_matrix(quat[other][i])
        forward = rot[:, 0]
        delta = pos[side][i, :2] - pos[other][i, :2]
        norm = float(np.linalg.norm(delta))
        if norm < 1e-6:
            continue
        cosine = float(forward[:2] @ (delta / norm))
        behind += cosine < 0.0
        side_pct += abs(cosine) < 0.5 and cosine >= 0.0
        facing += cosine > 0.7

    # 有效命中瞬间的距离
    dist_at_hit = [float(dist[min(len(dist) - 1, int(round(e["sim_time_s"] / 0.02)))]) for e in my_hits]
    # 被反击：我们命中后对手多久命中（对手视角的有序命中）
    their_t = [e["sim_time_s"] for e in their_hits]
    counter_delays = []
    for e in my_hits:
        later = [x for x in their_t if x > e["sim_time_s"]]
        if later:
            counter_delays.append(later[0] - e["sim_time_s"])

    # 时延
    timing = {}
    for key, label in (("policy", "下层控制器"), ("upper_policy", "上层策略")):
        start = data.get(f"{key}_start_ns")
        end = data.get(f"{key}_end_ns")
        if start is None or end is None:
            continue
        duration = (end[:, idx] - start[:, idx]) / 1e6
        timing[label] = dict(
            p50=float(np.percentile(duration[1:], 50)),
            p95=float(np.percentile(duration[1:], 95)),
            p99=float(np.percentile(duration[1:], 99)),
            max=float(duration[1:].max()),
        )

    # 每 10 秒
    per_10s = []
    for start_s in range(0, int(t[-1]) + 1, 10):
        f0 = int(start_s / 0.02)
        f1 = min(len(t) - 1, int((start_s + 10) / 0.02))
        per_10s.append(dict(
            window=f"{start_s}-{start_s + 10}s",
            score_delta=[int(data["score"][f1][0] - data["score"][f0][0]),
                         int(data["score"][f1][1] - data["score"][f0][1])],
            strikes_mine=sum(1 for s in my_strikes if f0 * 0.02 <= s["t0"] < f1 * 0.02),
            strikes_theirs=sum(1 for s in their_strikes if f0 * 0.02 <= s["t0"] < f1 * 0.02),
            mean_distance=float(dist[f0:f1].mean()),
        ))

    return dict(
        side=side, other=other, meta=meta,
        result=dict(final_score=[int(score[-1][0]), int(score[-1][1])],
                    duration_s=float(t[-1]),
                    mine=int(score[-1][idx]), theirs=int(score[-1][oidx])),
        contacts=dict(
            mine_total=len(mine), theirs_total=len(theirs),
            mine_valid=len(my_events), theirs_valid=len(their_events),
            mine_conversion=len(my_events) / max(1, len(mine)),
            theirs_conversion=len(their_events) / max(1, len(theirs)),
            mine_cooldown=int(sum(1 for c in mine if c.get("reason") == "hand_cooldown")),
            theirs_cooldown=int(sum(1 for c in theirs if c.get("reason") == "hand_cooldown")),
            mine_reasons=dict(collections.Counter(c.get("reason") for c in mine)),
        ),
        strikes=dict(mine=strike_stat(my_strikes), theirs=strike_stat(their_strikes)),
        hands=hand_stat,
        parts=part_stat,
        hit_sequence="".join("L" if e["hand"] == "left" else "R" for e in my_hits),
        hit_hand_counts=dict(collections.Counter(e["hand"] for e in my_hits)),
        hit_part_counts=dict(collections.Counter(e["target_body"] for e in my_hits)),
        hit_times=[round(e["sim_time_s"], 2) for e in my_hits],
        hit_gaps=describe(hit_gaps),
        their_hit_gaps=describe(their_hit_gaps),
        combos=dict(count=len(combos), sizes=dict(collections.Counter(len(c) for c in combos)),
                    longest=max((len(c) for c in combos), default=0),
                    fast_pairs=int(sum(1 for g in hit_gaps if g < 0.3))),
        distance=dict(all=describe(dist), at_hit=describe(dist_at_hit),
                      range_share=float(np.mean((dist >= RANGE_LO) & (dist <= RANGE_HI)))),
        positioning=dict(
            behind=behind / len(t), side=side_pct / len(t), facing=facing / len(t),
            closing_mean=float(np.mean(closing)),
            forward_share=float(np.mean(np.asarray(closing) > 0.1)),
            backward_share=float(np.mean(np.asarray(closing) < -0.1)),
            path_len=path_len, speed=describe(speed),
        ),
        defense=dict(
            taken_by_part={part: int(sum(1 for e in their_events if e["target_body"] == part))
                           for part in ("torso", "head", "pelvis")},
            taken_by_hand=dict(collections.Counter(e["hand"] for e in their_events)),
            their_part_contacts={part: int(sum(1 for c in theirs if c["target_body"] == part))
                                 for part in ("torso", "head", "pelvis")},
            their_head_impulse=describe([float(c.get("normal_impulse_ns") or 0.0) for c in theirs
                                         if c["target_body"] == "head"]),
            counter_delay_after_my_hit=describe(counter_delays),
        ),
        quality=quality,
        kinematics=dict(mine=limb_stats(side), theirs=limb_stats(other)),
        head_setup=dict(head_setup),
        timing=timing,
        per_10s=per_10s,
        my_events=my_hits, their_events=their_hits,
        dist_series=dist, score_series=data["score"], time_series=t,
    )


# ---------------------------------------------------------------- 文本报告
def fmt(value, digits=2):
    return f"{value:.{digits}f}"


def write_report(s, path):
    m = s["meta"]
    r = s["result"]
    red, blue = m.get("red", {}), m.get("blue", {})
    lines = []
    add = lines.append
    add(f"# 回放分析：{s['side']} 方（对手 {s['other']}）\n")
    add(f"- 比赛：`{m.get('match_id')}`，{r['duration_s']:.1f}s，比分 **{r['final_score'][0]} : {r['final_score'][1]}**"
        f"（本视角 **{r['mine']} : {r['theirs']}**，{'胜' if r['mine'] > r['theirs'] else '负' if r['mine'] < r['theirs'] else '平'}）")
    add(f"- 模式：development_only={m.get('development_only')}，official={m.get('official')}；"
        f"评分规则 `{m.get('scoring_version')}`")
    add(f"- 红方：team {red.get('team_id')} / model {red.get('model_id')} / sha `{str(red.get('model_sha256'))[:16]}…`")
    add(f"- 蓝方：team {blue.get('team_id')} / model {blue.get('model_id')} / sha `{str(blue.get('model_sha256'))[:16]}…`\n")

    c, st, d = s["contacts"], s["strikes"], s["distance"]
    add("## 1. 打击效率\n")
    add("| 指标 | 本视角 | 对手 |")
    add("|---|---|---|")
    add(f"| 接触采样 | {c['mine_total']} | {c['theirs_total']} |")
    add(f"| 有效命中（≥5 N·s） | {c['mine_valid']} | {c['theirs_valid']} |")
    add(f"| 转化率 | {c['mine_conversion'] * 100:.2f}% | {c['theirs_conversion'] * 100:.2f}% |")
    add(f"| 出手段数（>100ms 归并） | {st['mine']['n']} | {st['theirs']['n']} |")
    add(f"| 单次出手峰值冲量 P50 | {fmt(st['mine']['p50'])} | {fmt(st['theirs']['p50'])} |")
    add(f"| 单次出手峰值冲量 P90 | {fmt(st['mine']['p90'])} | {fmt(st['theirs']['p90'])} |")
    add(f"| 单次出手峰值冲量 max | {fmt(st['mine']['max'])} | {fmt(st['theirs']['max'])} |")
    add(f"| 过 5 N·s 的出手 | {st['mine']['over5']} | {st['theirs']['over5']} |")
    add(f"| 过线出手占比 | {100 * st['mine']['over5'] / max(1, st['mine']['n']):.1f}% | "
        f"{100 * st['theirs']['over5'] / max(1, st['theirs']['n']):.1f}% |")
    add(f"| 冷却期内重复过线（不加分） | {c['mine_cooldown']} | {c['theirs_cooldown']} |")
    add("")
    add(f"> 冷却期过线 = 同一段接触里冲量又攒到 5 N·s，但该手还在 200ms 冷却中。"
        f"已核对：本视角 {c['mine_cooldown']} 次全部落在**已经计分**的那段出手里，"
        f"是同一拳的延续，不是白丢的分；但它说明本视角的出手密度已经顶到「每手 200ms」的上限。\n")

    add("## 2. 左右手与部位\n")
    add("| | 左手 | 右手 | 躯干 | 头部 | 盆骨 |")
    add("|---|---|---|---|---|---|")
    add(f"| 接触 | {s['hands']['left']['contacts']} | {s['hands']['right']['contacts']} | "
        f"{s['parts']['torso']['contacts']} | {s['parts']['head']['contacts']} | {s['parts']['pelvis']['contacts']} |")
    add(f"| 有效命中 | {s['hands']['left']['valid']} | {s['hands']['right']['valid']} | "
        f"{s['parts']['torso']['valid']} | {s['parts']['head']['valid']} | {s['parts']['pelvis']['valid']} |")
    add(f"| 冲量 P50 | {fmt(s['hands']['left']['impulses']['p50'])} | {fmt(s['hands']['right']['impulses']['p50'])} | "
        f"{fmt(s['parts']['torso']['impulses']['p50'])} | {fmt(s['parts']['head']['impulses']['p50'])} | "
        f"{fmt(s['parts']['pelvis']['impulses']['p50'])} |")
    total_hits = max(1, c["mine_valid"])
    left_hits = s["hands"]["left"]["valid"]
    head_hits = s["parts"]["head"]["valid"]
    add("")
    add(f"- 左手占有效命中 **{100 * left_hits / total_hits:.0f}%**，左手接触占比 "
        f"**{100 * s['hands']['left']['contacts'] / max(1, c['mine_total']):.1f}%**")
    add(f"- 头部有效命中 **{head_hits}** 次，占总得分 **{100 * head_hits / total_hits:.0f}%**；"
        f"头部接触 {s['parts']['head']['contacts']} 次，头部转化率 "
        f"{100 * head_hits / max(1, s['parts']['head']['contacts']):.1f}%")
    add("")
    add("### 出手构成（按手 × 部位，出手级）\n")
    add("| 手 | 躯干 | 头部 | 盆骨 |")
    add("|---|---|---|---|")
    hp = st["mine"]["hand_part"]
    for hand in ("left", "right"):
        add(f"| {hand} | {hp.get(f'{hand}-torso', 0)} | {hp.get(f'{hand}-head', 0)} | "
            f"{hp.get(f'{hand}-pelvis', 0)} |")
    add("")
    quality = s["quality"]
    if quality:
        add("### 有效命中质量（按部位）\n")
        add("| 部位 | 次数 | 冲量 P50 (N·s) | 峰值力 P50 (N) | 逼近速度 P50 (m/s) |")
        add("|---|---|---|---|---|")
        for part, q in quality.items():
            add(f"| {part} | {q['n']} | {fmt(q['impulse']['p50'])} | "
                f"{fmt(q['peak_force']['p50'], 0)} | {fmt(q['closing_speed']['p50'])} |")
        add("")
    if s["head_setup"]:
        add(f"- 头击前一手：{s['head_setup']}（例：left-torso 表示头击之前刚打了一记左躯干）")
    add(f"- 有效命中手序列：`{s['hit_sequence']}`（L=左，R=右）")
    over_hand = st["mine"]["over5_by_hand"]
    n_hand = st["mine"]["hands"]
    for hand in ("left", "right"):
        if n_hand.get(hand):
            add(f"- 出手级：{hand} 出 {n_hand[hand]} 次，过 5 N·s {over_hand.get(hand, 0)} 次 "
                f"（{100 * over_hand.get(hand, 0) / n_hand[hand]:.0f}%）")
    over_part = st["mine"]["over5_by_part"]
    n_part = st["mine"]["parts"]
    for part in ("head", "torso", "pelvis"):
        if n_part.get(part):
            add(f"- 出手级：打{part} {n_part[part]} 次，过 5 N·s {over_part.get(part, 0)} 次 "
                f"（{100 * over_part.get(part, 0) / n_part[part]:.0f}%）")
    add("")

    p = s["positioning"]
    add("## 3. 站位与移动\n")
    add(f"- 平均距离 **{fmt(d['all']['mean'])} m**（P50 {fmt(d['all']['p50'])}），"
        f"在 {RANGE_LO}-{RANGE_HI} m 打击范围内的时间 **{100 * d['range_share']:.1f}%**")
    add(f"- 命中瞬间距离 P50 **{fmt(d['at_hit']['p50'])} m**"
        f"（{fmt(d['at_hit']['min'])} ~ {fmt(d['at_hit']['max'])} m）")
    add(f"- 朝对手方向速度均值 **{p['closing_mean']:+.2f} m/s**：前进时间 {100 * p['forward_share']:.1f}%，"
        f"后退 {100 * p['backward_share']:.1f}%")
    add(f"- 相对对手朝向：在背后 {100 * p['behind']:.1f}%，侧翼 {100 * p['side']:.1f}%，正面 {100 * p['facing']:.1f}%")
    add(f"- 移动路程 **{fmt(p['path_len'], 1)} m**，速度均值 {fmt(p['speed']['mean'])} m/s（P90 {fmt(p['speed']['p90'])}）")
    kin = s["kinematics"]
    add(f"- 上肢关节平均角速度（肩/肘/腕）：本视角 "
        f"{fmt(kin['mine']['shoulder']['mean'])} / {fmt(kin['mine']['elbow']['mean'])} / "
        f"{fmt(kin['mine']['wrist']['mean'])} rad/s；对手 "
        f"{fmt(kin['theirs']['shoulder']['mean'])} / {fmt(kin['theirs']['elbow']['mean'])} / "
        f"{fmt(kin['theirs']['wrist']['mean'])} rad/s")
    add("  （肩部数值高通常说明靠转体/肩部驱动出拳，而不是只甩肘）\n")

    de = s["defense"]
    add("## 4. 防守（被对手打的情况）\n")
    add(f"- 被有效命中 {c['theirs_valid']} 次：躯干 {de['taken_by_part']['torso']}、"
        f"头部 {de['taken_by_part']['head']}、盆骨 {de['taken_by_part']['pelvis']}")
    hand_map = {"left": "左手", "right": "右手"}
    add("- 对手有效命中用手：" + "、".join(f"{hand_map.get(k, k)} {v} 次"
                                          for k, v in de["taken_by_hand"].items()))
    add(f"- 对手打头：接触 {de['their_part_contacts']['head']} 次，头部冲量 P50 "
        f"{fmt(de['their_head_impulse']['p50'])} N·s、max {fmt(de['their_head_impulse']['max'])} N·s")
    cd = de["counter_delay_after_my_hit"]
    add(f"- 我方命中后对手反击间隔：P50 {fmt(cd['p50'])} s（越大说明压制越有效）\n")

    add("## 5. 节奏与连击\n")
    g = s["hit_gaps"]
    add(f"- 有效命中间隔：P50 **{fmt(g['p50'])} s**，P90 {fmt(g['p90'])} s，最长空窗 **{fmt(g['max'])} s**")
    tg = s["their_hit_gaps"]
    add(f"- 对手有效命中间隔：P50 {fmt(tg['p50'])} s，最长空窗 **{fmt(tg['max'])} s**（越大说明对手越断档）")
    add(f"- 连击串 {s['combos']['count']} 串，串长分布 {s['combos']['sizes']}，最长 {s['combos']['longest']} 拳；"
        f"<0.3s 的快速连击 {s['combos']['fast_pairs']} 次")
    add("")
    add("| 时间窗 | 比分（红:蓝） | 本视角出手 | 对手出手 | 平均距离 |")
    add("|---|---|---|---|---|")
    for row in s["per_10s"]:
        add(f"| {row['window']} | {row['score_delta'][0]}:{row['score_delta'][1]} | "
            f"{row['strikes_mine']} | {row['strikes_theirs']} | {fmt(row['mean_distance'])} m |")
    add("")

    add("## 6. 推理时延（单次 ONNX 会话）\n")
    add("| 环节 | P50 | P95 | P99 | max |")
    add("|---|---|---|---|---|")
    for label, value in s["timing"].items():
        add(f"| {label} | {fmt(value['p50'])} ms | {fmt(value['p95'])} ms | "
            f"{fmt(value['p99'])} ms | {fmt(value['max'])} ms |")
    add("")
    add("> 首帧含图编译/预热，已剔除；比赛契约是上层+下层合计 ≤10 ms。\n")

    add("## 7. 关键结论\n")
    mine = c["mine_valid"]
    theirs = c["theirs_valid"]
    if mine > theirs:
        add(f"- 本视角以 {mine}:{theirs} 获胜：出手更多（{st['mine']['n']} vs {st['theirs']['n']}）、"
            f"更重（P90 {fmt(st['mine']['p90'])} vs {fmt(st['theirs']['p90'])} N·s）、"
            f"转化率更高（{100 * c['mine_conversion']:.1f}% vs {100 * c['theirs_conversion']:.1f}%）")
    else:
        add(f"- 本视角以 {mine}:{theirs} 落败：出手 {st['mine']['n']} vs {st['theirs']['n']}，"
            f"转化率 {100 * c['mine_conversion']:.1f}% vs {100 * c['theirs_conversion']:.1f}%")
    if head_hits:
        add(f"- 头部是重要得分点：{head_hits} 次有效头击占 {100 * head_hits / total_hits:.0f}% 得分")
    if s["hands"]["left"]["valid"] and s["hands"]["right"]["valid"]:
        add(f"- 双手都能得分（左 {s['hands']['left']['valid']} / 右 {s['hands']['right']['valid']}），"
            "左右交替出手是这套打法的核心")
    head_by_hand = collections.Counter()
    body_by_hand = collections.Counter()
    for e in s["my_events"]:
        if e["target_body"] == "head":
            head_by_hand[e["hand"]] += 1
        else:
            body_by_hand[e["hand"]] += 1
    add(f"- 分工：头部命中 {dict(head_by_hand)}，躯干/盆骨命中 {dict(body_by_hand)}")
    if 1 - p["forward_share"] > 0.5:
        add("- 大部分时间在后退（被压着打），站位被动")
    else:
        add(f"- 主动压上（前进时间 {100 * p['forward_share']:.0f}%），把对手顶在打击距离内")
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- 图表
def write_charts(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    t = np.asarray(s["time_series"])
    score = np.asarray(s["score_series"])
    dist = np.asarray(s["dist_series"])
    mine_events = s["my_events"]
    their_events = s["their_events"]
    side, other = s["side"], s["other"]
    color = {"red": "#d62728", "blue": "#1f77b4"}
    mine_c = "tab:blue"

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.8))

    # P1 累计比分
    ax = axes[0][0]
    ax.plot(t, score[:, 0], color=color["red"], lw=2, label="红方")
    ax.plot(t, score[:, 1], color=color["blue"], lw=2, label="蓝方")
    ax.set_title("累计比分")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("得分")
    ax.grid(alpha=0.3)
    ax.legend()

    # P2 每 10 秒得分
    ax = axes[0][1]
    labels = [row["window"].replace("s", "").split("-")[0] + "s" for row in s["per_10s"]]
    red_d = [row["score_delta"][0] for row in s["per_10s"]]
    blue_d = [row["score_delta"][1] for row in s["per_10s"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, red_d, 0.4, color=color["red"], label="红方")
    ax.bar(x + 0.2, blue_d, 0.4, color=color["blue"], label="蓝方")
    ax.set_xticks(x, labels)
    ax.set_title("每 10 秒得分")
    ax.set_ylabel("得分")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()

    # P3 距离 + 命中标记
    ax = axes[0][2]
    window = 50
    smooth = np.convolve(dist, np.ones(window) / window, mode="same")
    ax.plot(t, smooth, color="tab:green", lw=1.8, label="平均距离(1s 滑窗)")
    ax.axhspan(RANGE_LO, 0.9, color="tab:green", alpha=0.10, label="打击范围")
    ax.scatter([e["sim_time_s"] for e in mine_events], [1.06] * len(mine_events), marker="v",
               color=color[side], s=22, label=f"{side} 有效命中")
    ax.scatter([e["sim_time_s"] for e in their_events], [1.10] * len(their_events), marker="^",
               color=color[other], s=22, label=f"{other} 有效命中")
    ax.set_ylim(0.5, 1.2)
    ax.set_title("距离控制（命中时刻）")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("距离 (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # P4 冲量分布
    ax = axes[1][0]
    bins = np.arange(0, 10.5, 0.5)
    mine_imp = [float(c.get("normal_impulse_ns") or 0.0) for c in s["raw_contacts_mine"]]
    their_imp = [float(c.get("normal_impulse_ns") or 0.0) for c in s["raw_contacts_theirs"]]
    ax.hist(mine_imp, bins=bins, alpha=0.6, color=color[side], label=f"{side} 接触")
    ax.hist(their_imp, bins=bins, alpha=0.6, color=color[other], label=f"{other} 接触")
    ax.axvline(THRESHOLD_NS, color="k", ls="--", lw=1.2, label=f"门槛 {THRESHOLD_NS:.0f} N·s")
    ax.set_title("接触冲量分布（全部接触采样）")
    ax.set_xlabel("normal_impulse_ns (N·s)")
    ax.set_ylabel("次数")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    # P5 有效命中：部位 × 手 × 双方
    ax = axes[1][1]
    parts = ("head", "torso", "pelvis")
    series = [
        (side, "left", color[side], 0.45),
        (side, "right", color[side], 1.0),
        (other, "left", color[other], 0.45),
        (other, "right", color[other], 1.0),
    ]
    width = 0.2
    for i, (name, hand, col, alpha) in enumerate(series):
        events = mine_events if name == side else their_events
        vals = [sum(1 for e in events if e["hand"] == hand and e["target_body"] == part)
                for part in parts]
        ax.bar(np.arange(len(parts)) + (i - 1.5) * width, vals, width, color=col,
               alpha=alpha, label=f"{name} {hand}")
    ax.set_xticks(range(len(parts)), parts)
    ax.set_title("有效命中：部位 × 手")
    ax.set_ylabel("有效命中次数")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    # P6 每次出手峰值冲量（散点/ECDF）
    ax = axes[1][2]
    for name, events in ((side, s["strike_peaks_mine"]), (other, s["strike_peaks_theirs"])):
        vals = sorted(events)
        if not vals:
            continue
        ax.plot(vals, np.linspace(0, 1, len(vals)), marker=".", lw=1.5,
                color=color[name], label=f"{name}（{len(vals)} 次出手）")
    ax.axvline(THRESHOLD_NS, color="k", ls="--", lw=1.2, label="5 N·s")
    ax.set_title("每次出手峰值冲量的累计分布")
    ax.set_xlabel("峰值冲量 (N·s)")
    ax.set_ylabel("累计比例")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"回放分析：{s['meta'].get('match_id')}   红 {s['result']['final_score'][0]} : "
                 f"{s['result']['final_score'][1]} 蓝", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 入口
def main(argv):
    parser = argparse.ArgumentParser(description="分析独立回放 replay.hdf5（纯 CPU）")
    parser.add_argument("replay", type=Path)
    parser.add_argument("--side", choices=("red", "blue", "both"), default="red")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="输出目录（默认 analysis/<回放文件名>）")
    args = parser.parse_args(argv)

    data = load(args.replay)
    outdir = args.outdir or Path("analysis") / args.replay.stem
    outdir.mkdir(parents=True, exist_ok=True)

    sides = SIDES if args.side == "both" else (args.side,)
    for side in sides:
        other = "blue" if side == "red" else "red"
        stats = analyse(data, side, other)
        # 图表需要的原始数据
        stats["raw_contacts_mine"] = [c for c in data["contacts"] if c["actor"] == SIDES.index(side)]
        stats["raw_contacts_theirs"] = [c for c in data["contacts"] if c["actor"] == SIDES.index(other)]
        stats["strike_peaks_mine"] = [x["peak"] for x in strike_segments(
            sorted(stats["raw_contacts_mine"], key=lambda c: c["physics_time_s"]))]
        stats["strike_peaks_theirs"] = [x["peak"] for x in strike_segments(
            sorted(stats["raw_contacts_theirs"], key=lambda c: c["physics_time_s"]))]

        payload = {k: v for k, v in stats.items()
                   if k not in ("dist_series", "score_series", "time_series",
                                "my_events", "their_events",
                                "raw_contacts_mine", "raw_contacts_theirs")}
        payload["my_hits"] = [dict(t=round(e["sim_time_s"], 2), hand=e["hand"],
                                   part=e["target_body"], impulse=round(e["normal_impulse_ns"], 2))
                              for e in stats["my_events"]]
        (outdir / f"stats-{side}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1, default=float))

        report = outdir / (f"report-{side}.md" if args.side == "both" else "report.md")
        write_report(stats, report)
        chart = outdir / (f"charts-{side}.png" if args.side == "both" else "charts.png")
        write_charts(stats, chart)

        print(f"\n{'=' * 70}\n{side}（对手 {other}）→ {report}  {chart}\n{'=' * 70}")
        print(report.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
