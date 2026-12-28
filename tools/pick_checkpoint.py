#!/usr/bin/env python3
"""从一炉训练里挑检查点（纯 CPU，不占显卡）。

把 results/<run>/model_*.pt 和 metrics.jsonl 按轮次对齐，打印每个存档的
关键指标，并给出建议起点。用法：

  python3 tools/pick_checkpoint.py HoloMotion/results/ice1-play
  python3 tools/pick_checkpoint.py HoloMotion/results/ice1-play --top 5
  python3 tools/pick_checkpoint.py HoloMotion/results/ice1-stand --no-head

判据（与 命令速查 §一 7 一致）：
  ref    = ego/reward/referee_score_reward     官方口径得分事件（有则优先；1 分 = 6 reward）
  imp    = ego/reward/impulse_hit_reward       旧主指标（含摩擦+速度门控，**有偏差**）
  hit    = ego/reward/offensive_hit_reward_punch  旧指标（速度门控+每步重复计数，**有偏差**）
  head   = ego/reward/head_hit                 打头（权重 400 时非零 = 打到过头）
  fallen = ego/fallen_fraction                 必须 ≈0

换算（可和比赛数字对照）：
  referee_score_reward × 500 = 官方口径的“每分钟得分事件数”
  hit × 1000                = 旧口径的“每分钟命中事件数”（会偏高、慢压偏低，仅同配置内可比）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FIELDS = {
    "ref": "ego/reward/referee_score_reward",
    "hit": "ego/reward/offensive_hit_reward_punch",
    "head": "ego/reward/head_hit",
    "imp": "ego/reward/impulse_hit_reward",
    "stall": "ego/reward/stall_penalty",
    "task": "ego/task_reward",
}


def load_rows(metrics: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with metrics.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[int(row["iteration"])] = row
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="按训练指标挑检查点")
    parser.add_argument("run", help="训练输出目录，例如 HoloMotion/results/ice1-play")
    parser.add_argument("--top", type=int, default=0, help="按 imp 只显示前 N 个")
    parser.add_argument(
        "--max-fall",
        type=float,
        default=0.005,
        help="建议起点允许的最大摔倒率（默认 0.5%%）",
    )
    parser.add_argument("--no-head", action="store_true", help="不显示 head 列")
    args = parser.parse_args(argv)

    run = Path(args.run)
    metrics = run / "metrics.jsonl"
    if not metrics.is_file():
        print(f"找不到 {metrics}", file=sys.stderr)
        return 1
    rows = load_rows(metrics)

    checkpoints: list[tuple[int, Path]] = []
    for path in run.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        print(f"{run} 里没有 model_*.pt", file=sys.stderr)
        return 1
    checkpoints.sort()

    show_head = not args.no_head and any(
        r.get(FIELDS["head"], 0.0) not in (None, 0.0) for r in rows.values()
    )
    show_ref = any(
        abs(float(r.get(FIELDS["ref"], 0.0) or 0.0)) > 1e-12 for r in rows.values()
    )
    header = f"{'检查点':>16} {'轮次':>6} {'hit':>8} {'imp':>8} {'stall':>8} {'摔倒%':>7} {'task':>8}"
    if show_ref:
        header += f" {'得分/分':>8}"
    if show_head:
        header += f" {'head':>8}"
    print(header)
    print("-" * len(header))

    entries = []
    for iteration, path in checkpoints:
        row = rows.get(iteration)
        if row is None:
            print(f"{path.name:>16} {iteration:>6}  （metrics 里没有这一轮）")
            continue
        values = {k: float(row.get(key, 0.0) or 0.0) for k, key in FIELDS.items()}
        fallen = float(row.get("ego/fallen_fraction", 0.0) or 0.0)
        line = (
            f"{path.name:>16} {iteration:>6} {values['hit']:>8.5f} {values['imp']:>8.5f} "
            f"{values['stall']:>+8.4f} {fallen * 100:>7.2f} {values['task']:>+8.4f}"
        )
        if show_head:
            line += f" {values['head']:>8.5f}"
        if show_ref:
            line += f" {values['ref'] * 500.0:>8.2f}"
        print(line)
        entries.append((iteration, path, values, fallen))

    if not entries:
        return 1

    # 建议：有官方口径指标时优先 referee_score，否则退回 imp；摔倒率必须达标
    primary = "ref" if show_ref else "imp"
    healthy = [e for e in entries if e[3] <= args.max_fall]
    pool = healthy or entries
    if show_head:
        with_head = [e for e in pool if e[2]["head"] > 0.0]
        pool = with_head or pool
    best = max(pool, key=lambda e: e[2][primary])
    print()
    if show_ref:
        print(
            f"建议起点: {best[1]}  "
            f"(官方口径得分/分 {best[2]['ref'] * 500.0:.2f}, imp {best[2]['imp']:.5f}, "
            f"hit {best[2]['hit']:.5f}, 摔倒 {best[3] * 100:.2f}%)"
        )
        print("  注：'得分/分' 已按裁判口径（法向冲量+200ms 冷却）换算，可与比赛 hit/min 对照。")
    else:
        print(
            f"建议起点: {best[1]}  "
            f"(imp {best[2]['imp']:.5f}, hit {best[2]['hit']:.5f}, 摔倒 {best[3] * 100:.2f}%)"
        )
        print("  注：本炉没有 referee_score_reward（旧配方），imp/hit 含速度门控与摩擦偏差，只适合同配置内比趋势。")
    peak = max(entries, key=lambda e: e[2][primary])
    if peak[0] != best[0]:
        print(
            f"{primary} 峰值其实是 {peak[1].name}（{peak[2][primary]:.5f}），"
            f"但摔倒率 {peak[3] * 100:.2f}% 超过阈值 {args.max_fall * 100:.2f}%"
        )
    if args.top:
        ranked = sorted(entries, key=lambda e: e[2]["imp"], reverse=True)[: args.top]
        print("\n按 imp 排名前 %d:" % args.top)
        for iteration, path, values, fallen in ranked:
            print(
                f"  {path.name:>16} imp {values['imp']:.5f} "
                f"hit {values['hit']:.5f} head {values['head']:.5f} 摔倒 {fallen * 100:.2f}%"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
