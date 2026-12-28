#!/usr/bin/env python3
"""一场对局的行为体检（只读 match.json + replay.hdf5，纯 CPU，不占显卡）。

一次输出六件事：
  1. 左右手占比（接触 / 有效命中）
  2. 废拳率（接触里有多少真正过线）
  3. 背后 / 侧翼 / 正面 的时间占比（相对对手朝向）
  4. 打头占比与头部冲量（头是否"打得动"）
  5. 冲量分布（P50/P90/P99，分左右手、分部位）
  6. 距离分布 + 摔倒/KO

用法:
  python3 tools/behavior_report.py HoloMotion/results/match-XXXX
  python3 tools/behavior_report.py HoloMotion/results/match-XXXX --mine blue
  python3 tools/behavior_report.py HoloMotion/results/match-XXXX --onnx HoloMotion/results/ice.onnx
  python3 tools/behavior_report.py HoloMotion/results/match-XXXX --json

--mine auto 时必须给 --onnx，按 sha256 和 match.json 的 model_id 对上是哪一方。
"""
import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def resolve_paths(target: Path):
    if target.is_file():
        if target.name == "match.json":
            directory = target.parent
        elif target.name.endswith(".hdf5"):
            directory = target.parent
        else:
            sys.exit(f"看不懂的文件: {target}")
    else:
        directory = target
    match_json = directory / "match.json"
    replay = directory / "replay.hdf5"
    return directory, match_json, replay


def read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_side(summary, onnx):
    if onnx is None:
        return None
    digest = sha256_file(Path(onnx))
    ids = summary["model_id"]
    if digest not in ids:
        sys.exit(
            f"这个 onnx 不在本局里: {Path(onnx).name}\n"
            f"  它的 sha256: {digest[:16]}…\n"
            f"  本局两方: {ids[0][:16]}… / {ids[1][:16]}…"
        )
    return ids.index(digest)


def quat_to_matrix(q):
    """wxyz -> 3x3 rotation (body -> world)."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def field_offsets(meta, side):
    robot = meta["state_schema"]["robots"][side]
    fields = robot["fields"]
    return {
        name: (fields[name]["offset"], fields[name]["size"])
        for name in ("root_position", "root_quaternion")
    }


def buckets(distances, edges=(0.6, 0.9, 1.2, 2.0)):
    labels = ["<0.6 贴身", "0.6-0.9 打击范围", "0.9-1.2 边缘", "1.2-2.0 对峙", ">2.0 远离"]
    counts = np.zeros(len(labels), dtype=int)
    for d in distances:
        if d < edges[0]:
            counts[0] += 1
        elif d < edges[1]:
            counts[1] += 1
        elif d < edges[2]:
            counts[2] += 1
        elif d < edges[3]:
            counts[3] += 1
        else:
            counts[4] += 1
    return labels, counts


def percentiles(values):
    if not values:
        return (0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=float)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 90)),
        float(np.percentile(arr, 99)),
        float(arr.max()),
    )


def verdict(stats, threshold):
    notes = []
    left_share = stats["left_contacts"] / max(1, stats["contacts"])
    if left_share < 0.15:
        notes.append(f"偏右手（左手只占接触 {left_share * 100:.0f}%，目标 ≥30%）")
    if stats["conversion"] < 0.02:
        notes.append(
            f"废拳多（{(1 - stats['conversion']) * 100:.2f}% 的接触没过 {threshold:.1f} N·s 门槛）"
        )
    if stats["behind"] < 0.05:
        notes.append(f"不绕后（站在对手背后只有 {stats['behind'] * 100:.0f}% 的时间）")
    if stats["mean_distance"] < 0.7:
        notes.append(f"贴太近（平均 {stats['mean_distance']:.2f} m，打击范围是 0.6-0.9）")
    if stats["falls"]:
        notes.append(f"摔倒 {stats['falls']} 次")
    if stats["head_impulse_p50"] and stats["head_impulse_p50"] < threshold * 0.4:
        notes.append(
            f"打头打不动（头部 P50 {stats['head_impulse_p50']:.2f}，门槛 {threshold:.1f}）"
        )
    return notes or ["各项都还行"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path, help="match 目录 / match.json / replay.hdf5")
    parser.add_argument(
        "--mine", choices=("red", "blue", "auto"), default="red",
        help="哪一方是我们（默认 red；auto 需要 --onnx）",
    )
    parser.add_argument("--onnx", type=Path, help="我们的 onnx，用于 --mine auto 对哈希")
    parser.add_argument("--json", action="store_true", help="额外输出机读 JSON")
    args = parser.parse_args()

    directory, match_json, replay = resolve_paths(args.match)
    doc = read_json(match_json)
    if doc is None or not replay.is_file():
        sys.exit(f"{directory} 里缺 match.json 或 replay.hdf5")

    summary = doc["summary"]
    scoring = doc.get("metadata", {}).get("scoring_config", {})
    threshold = float(scoring.get("normal_impulse_threshold_ns", 5.0))

    side_index = 2 if args.mine == "auto" else (0 if args.mine == "red" else 1)
    if args.mine == "auto":
        detected = pick_side(summary, args.onnx)
        side_index = detected
        args.mine = ("red", "blue")[detected]

    try:
        import h5py
    except ModuleNotFoundError:
        sys.exit(
            "缺 h5py。用项目环境跑：\n"
            "  .venv-holoboxing/bin/python tools/behavior_report.py "
            f"{args.match}"
        )

    with h5py.File(replay, "r") as handle:
        meta = json.loads(handle["meta/json"][()])
        contacts = [json.loads(raw) for raw in handle["contacts/json"][:]]
        state = handle["frames/state"][:]
        frame_count = int(handle["frames/score"].shape[0])

    mine_side = ("red", "blue")[side_index]
    other_side = ("red", "blue")[1 - side_index]
    mine_offset = field_offsets(meta, mine_side)
    other_offset = field_offsets(meta, other_side)

    pos = mine_offset["root_position"][0]
    quat = mine_offset["root_quaternion"][0]
    other_pos = other_offset["root_position"][0]
    other_quat = other_offset["root_quaternion"][0]

    my_xy = state[:, pos : pos + 2]
    their_xy = state[:, other_pos : other_pos + 2]
    distances = np.linalg.norm(my_xy - their_xy, axis=1)

    behind = side = facing = 0
    for frame in range(frame_count):
        rotation = quat_to_matrix(state[frame, other_quat : other_quat + 4])
        forward = rotation[:, 0]
        delta = my_xy[frame] - their_xy[frame]
        norm = float(np.linalg.norm(delta))
        if norm < 1e-6:
            continue
        cosine = float(forward[:2] @ (delta / norm))
        behind += cosine < 0.0
        side += abs(cosine) < 0.5 and cosine >= 0.0
        facing += cosine > 0.7

    mine = [c for c in contacts if c.get("actor") == side_index]
    by_hand = collections.defaultdict(list)
    by_part = collections.defaultdict(list)
    valid_by_hand = collections.Counter()
    valid_by_part = collections.Counter()
    for contact in mine:
        hand = contact.get("hand", "?")
        part = contact.get("target_body", "?")
        impulse = float(contact.get("normal_impulse_ns") or 0.0)
        by_hand[hand].append(impulse)
        by_part[part].append(impulse)
        if contact.get("valid"):
            valid_by_hand[hand] += 1
            valid_by_part[part] += 1

    valid_total = sum(valid_by_hand.values())
    stats = {
        "side": mine_side,
        "score": summary["final_score"],
        "score_mine": summary["final_score"][side_index],
        "score_theirs": summary["final_score"][1 - side_index],
        "end_reason": summary["end_reason"],
        "frames": frame_count,
        "seconds": frame_count / 50.0,
        "hits": summary["hit_count"][side_index],
        "falls": summary["fall_count"][side_index],
        "contacts": len(mine),
        "valid": valid_total,
        "conversion": valid_total / max(1, len(mine)),
        "left_contacts": len(by_hand.get("left", [])),
        "right_contacts": len(by_hand.get("right", [])),
        "left_valid": valid_by_hand.get("left", 0),
        "right_valid": valid_by_hand.get("right", 0),
        "head_contacts": len(by_part.get("head", [])),
        "torso_contacts": len(by_part.get("torso", [])),
        "head_valid": valid_by_part.get("head", 0),
        "torso_valid": valid_by_part.get("torso", 0),
        "head_impulse_p50": percentiles(by_part.get("head", []))[0],
        "torso_impulse_p50": percentiles(by_part.get("torso", []))[0],
        "left_impulse": percentiles(by_hand.get("left", [])),
        "right_impulse": percentiles(by_hand.get("right", [])),
        "behind": behind / max(1, frame_count),
        "side": side / max(1, frame_count),
        "facing": facing / max(1, frame_count),
        "mean_distance": float(distances.mean()),
        "min_distance": float(distances.min()),
        "max_distance": float(distances.max()),
    }

    labels, counts = buckets(distances)
    total = max(1, frame_count)

    print("=" * 62)
    print(
        f"{directory.name}  我方={mine_side}  "
        f"比分 {stats['score_mine']}:{stats['score_theirs']}  "
        f"结束 {stats['end_reason']}  时长 {stats['seconds']:.1f}s"
    )
    print("=" * 62)
    print(
        f"命中 {stats['hits']}  摔倒 {stats['falls']}  "
        f"接触 {stats['contacts']}  过线 {stats['valid']} "
        f"({stats['conversion'] * 100:.2f}%)"
    )

    print("\n【左右手】")
    for hand in ("left", "right"):
        values = by_hand.get(hand, [])
        p50, p90, _, pmax = percentiles(values)
        share = len(values) / max(1, stats["contacts"]) * 100
        print(
            f"  {hand:5s} 接触 {len(values):5d} ({share:4.1f}%)  "
            f"有效 {valid_by_hand.get(hand, 0):3d}  "
            f"P50 {p50:4.2f}  P90 {p90:4.2f}  最大 {pmax:4.2f}"
        )
    left_share = stats["left_contacts"] / max(1, stats["contacts"])
    print(f"  左手接触占比 {left_share * 100:.1f}%  （目标 ≥30%）")

    print("\n【部位】")
    for part in ("head", "torso", "pelvis"):
        values = by_part.get(part, [])
        if not values:
            continue
        p50, _, _, pmax = percentiles(values)
        share = len(values) / max(1, stats["contacts"]) * 100
        print(
            f"  {part:6s} 接触 {len(values):5d} ({share:4.1f}%)  "
            f"有效 {valid_by_part.get(part, 0):3d}  P50 {p50:4.2f}  最大 {pmax:4.2f}"
        )
    print(f"  门槛 {threshold:.1f} N·s（20ms 窗口）")

    print("\n【站位】（相对对手朝向）")
    print(
        f"  在对手背后 {stats['behind'] * 100:4.1f}%   "
        f"侧翼 {stats['side'] * 100:4.1f}%   "
        f"对手正面朝我 {stats['facing'] * 100:4.1f}%"
    )

    print("\n【距离】")
    print(
        f"  平均 {stats['mean_distance']:.2f} m  "
        f"最近 {stats['min_distance']:.2f}  最远 {stats['max_distance']:.2f}"
    )
    for label, count in zip(labels, counts):
        share = count / total * 100
        bar = "█" * int(share / 3)
        print(f"  {label:16s} {share:5.1f}% {bar}")

    print("\n【判定】")
    for note in verdict(stats, threshold):
        print(f"  - {note}")

    if args.json:
        print("\n" + json.dumps(stats, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()