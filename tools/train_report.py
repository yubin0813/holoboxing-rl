#!/usr/bin/env python3
"""训练指标查看器（只读 metrics.jsonl，纯 CPU，无第三方依赖）。

回答三个问题：
  1. 这一版训到第几轮了、最后什么水平
  2. 某个奖励项（比如左手接触）从第几轮开始有数、峰值多少
  3. 几个版本之间逐项对比，谁在哪一项上更强

用法:
  # 看最近 3 个训练目录
  python3 tools/train_report.py

  # 指定目录（可以多个，自动横向对比）
  python3 tools/train_report.py HoloMotion/results/atk17-left-stand HoloMotion/results/atk17-left-sp2

  # 只盯某几项，每 8 轮采样
  python3 tools/train_report.py <run> --terms left_hand_shaping,head_hit --every 8

  # 训练进行中实时刷新
  python3 tools/train_report.py <run> --watch

  # 导出 CSV
  python3 tools/train_report.py <run> --csv out.csv
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

BLOCKS = "▁▂▃▄▅▆▇█"

DEFAULT_TERMS = [
    "left_hand_shaping",
    "head_hit",
    "offensive_hit_reward_punch",
    "impulse_hit_reward",
    "complete_punch_reward",
    "alternating_punch_reward",
    "hand_balance_reward",
    "stall_penalty",
    "engagement_reward",
    "facing_reward",
    "strike_reward",
    "terminate_reward",
    "defensive_hit_penalty_punch",
]

TOP_LEVEL = [
    ("ego/task_reward", "task_reward"),
    ("ego/style_reward", "style_reward"),
    ("ego/fallen_fraction", "摔倒率"),
]

TERM_NOTES = {
    "left_hand_shaping": "左手接触（门槛 1 N·s，只认左手，空挥拿不到）",
    "head_hit": "头部命中（连续冲量；权重 400 时曾压倒一切）",
    "offensive_hit_reward_punch": "躯干有效命中（5 N·s 过线）",
    "impulse_hit_reward": "打重（20ms 冲量，连续值）",
    "complete_punch_reward": "出拳动作完成（不管中没中，可被空挥刷）",
    "alternating_punch_reward": "左右交替出拳（会奖励空挥，谨慎）",
    "hand_balance_reward": "落后那只手开始出拳就给分",
    "stall_penalty": "超过 2 秒没命中就罚（逼进攻，也会逼乱挥）",
    "engagement_reward": "站进打击距离就给分",
    "facing_reward": "正面朝向对手就给分",
    "strike_reward": "(我打在对手身上的力 − 他打在我身上的力)，负 = 挨打更多",
    "terminate_reward": "(对手摔倒 − 我摔倒)，正 = 我把对方弄倒、负 = 我被弄倒",
    "defensive_hit_penalty_punch": "挨打扣分",
    "score_diff": "每秒比分差",
    "diag_head": "头部过 5 N·s 的诊断计数",
    "diag_left": "左手有效命中诊断",
    "diag_right": "右手有效命中诊断",
    "diag_l_start": "左手起拳诊断",
    "diag_r_start": "右手起拳诊断",
}


def find_runs(paths):
    if not paths:
        root = Path("HoloMotion/results")
        if not root.is_dir():
            root = Path("results")
        candidates = [
            p for p in root.iterdir() if (p / "metrics.jsonl").is_file()
        ]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[:3]
    runs = []
    for raw in paths:
        path = Path(raw)
        if path.is_file() and path.name == "metrics.jsonl":
            runs.append(path.parent)
        elif (path / "metrics.jsonl").is_file():
            runs.append(path)
        else:
            sys.exit(f"{raw} 里没有 metrics.jsonl")
    return runs


def load(run):
    rows = []
    with (run / "metrics.jsonl").open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def term_names(rows):
    names = set()
    for row in rows:
        for key in row:
            if key.startswith("ego/reward/"):
                names.add(key.split("/", 2)[-1])
    return names


def series(rows, name):
    return [float(row.get(f"ego/reward/{name}", 0.0)) for row in rows]


def sparkline(values, width=40):
    if not values:
        return ""
    step = max(1, len(values) // width)
    sampled = values[::step][-width:]
    peak = max(sampled) if sampled else 0.0
    if peak <= 0:
        return BLOCKS[0] * len(sampled)
    out = []
    for value in sampled:
        index = int(round(value / peak * (len(BLOCKS) - 1)))
        out.append(BLOCKS[max(0, min(index, len(BLOCKS) - 1))])
    return "".join(out)


def first_nonzero(values, iterations):
    for value, iteration in zip(values, iterations):
        if value > 0:
            return iteration
    return None


def format_duration(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    return f"{seconds // 60}分{seconds % 60:02d}秒"


def summarize(run, rows):
    iterations = [int(row.get("iteration", i)) for i, row in enumerate(rows)]
    elapsed = rows[-1].get("elapsed_seconds")
    mtime = datetime.fromtimestamp((run / "metrics.jsonl").stat().st_mtime)
    done = (run / "complete.json").is_file()
    return {
        "name": run.name,
        "path": run,
        "rows": rows,
        "iterations": iterations,
        "elapsed": elapsed,
        "mtime": mtime,
        "done": done,
        "terms": term_names(rows),
    }


def print_overview(runs, terms):
    print("=" * 78)
    for info in runs:
        rows = info["rows"]
        last = rows[-1]
        status = "已完成" if info["done"] else "进行中/中断"
        print(
            f"{info['name']:28s} {status:8s} "
            f"{info['iterations'][-1]:4d} 轮  "
            f"耗时 {format_duration(info['elapsed'])}  "
            f"最后更新 {info['mtime']:%m-%d %H:%M}"
        )
    print("=" * 78)


CHECKPOINT_COLUMNS = [
    ("hit", "ego/reward/offensive_hit_reward_punch", True),
    ("imp", "ego/reward/impulse_hit_reward", True),
    ("left", "ego/reward/left_hand_shaping", True),
    ("head", "ego/reward/head_hit", True),
    ("strike", "ego/reward/strike_reward", True),
    ("task", "ego/task_reward", True),
    ("摔倒", "ego/fallen_fraction", False),
]


def checkpoint_iterations(run):
    found = []
    for path in run.glob("model_*.pt"):
        stem = path.stem.split("_")[-1]
        if stem.isdigit():
            found.append((int(stem), path.name))
    return sorted(found)


def window_mean(rows, iterations, iteration, key, window):
    """取该轮之前 window 轮的均值，压掉单轮噪声（换对手那轮常是 0）。"""
    picked = [
        float(row.get(key, 0.0))
        for row, it in zip(rows, iterations)
        if iteration - window < it <= iteration
    ]
    if not picked:
        return None
    return sum(picked) / len(picked)


def print_checkpoints(runs, window):
    print(f"\n【保存的模型】指标 = 该轮之前 {window} 轮的均值（压掉换对手那轮的噪声）")
    for info in runs:
        saved = checkpoint_iterations(info["path"])
        if not saved:
            print(f"\n  {info['name']}: 没有 model_*.pt")
            continue
        print(f"\n  --- {info['name']} ---")
        header = f"  {'文件':<16s}{'轮':>5s}"
        for label, _, _ in CHECKPOINT_COLUMNS:
            header += f"{label:>10s}"
        print(header)
        table = []
        for iteration, filename in saved:
            row = [filename, iteration]
            for _, key, _ in CHECKPOINT_COLUMNS:
                row.append(
                    window_mean(
                        info["rows"], info["iterations"], iteration, key, window
                    )
                )
            table.append(row)
        best = {}
        for index, (_, _, higher_better) in enumerate(CHECKPOINT_COLUMNS, start=2):
            values = [r[index] for r in table if r[index] is not None]
            if values and max(values) > min(values):
                best[index] = max(values) if higher_better else min(values)
        for row in table:
            line = f"  {row[0]:<16s}{row[1]:>5d}"
            for index, value in enumerate(row[2:], start=2):
                if value is None:
                    line += f"{'—':>10s}"
                    continue
                mark = "*" if abs(value - best.get(index, 1e9)) < 1e-12 else " "
                line += f"{value:>9.5f}{mark}"
            print(line)
        wins = {}
        for row in table:
            count = 0
            for index, value in enumerate(row[2:], start=2):
                if value is not None and index in best and abs(value - best[index]) < 1e-12:
                    count += 1
            wins[row[0]] = count
        podium = sorted(wins.items(), key=lambda kv: (-kv[1], kv[0]))
        top = podium[0][0] if podium else "—"
        print(f"  → 推荐导出: {top}（{wins.get(top, 0)} 项最好）")
        print("  （* = 该列最好；hit/imp/left/head/strike/task 越大越好，摔倒越小越好）")


def print_comparison(runs, terms):
    common = [t for t in terms if any(t in info["terms"] for info in runs)]
    if not common:
        print("没有可显示的奖励项")
        return
    width = max(len(t) for t in common) + 2
    header = f"{'奖励项':{width}s}" + "".join(f"{r['name'][:18]:>20s}" for r in runs)
    print("\n【横向对比】均值 / 峰值 / 首次非零轮")
    print(header)
    for term in common:
        line = f"{term:{width}s}"
        for info in runs:
            if term not in info["terms"]:
                line += f"{'—':>20s}"
                continue
            values = series(info["rows"], term)
            mean = sum(values) / len(values)
            first = first_nonzero(values, info["iterations"])
            cell = f"{mean:.5f}/{max(values):.4f}/{first if first is not None else '-'}"
            line += f"{cell:>20s}"
        print(line)

    print("\n【趋势】每个版本按时间采样（▁ 静默 → █ 峰值）")
    for term in common:
        print(f"\n  {term}")
        for info in runs:
            if term not in info["terms"]:
                continue
            values = series(info["rows"], term)
            peak = max(values)
            print(
                f"    {info['name'][:22]:22s} {sparkline(values)}  "
                f"峰值 {peak:.5f}"
            )


def print_timeline(runs, terms, every):
    print(f"\n【时间序列】每 {every} 轮采样")
    for info in runs:
        rows = info["rows"]
        available = [t for t in terms if t in info["terms"]]
        if not available:
            continue
        print(f"\n  --- {info['name']} ---")
        head = f"  {'轮':>5s}" + "".join(f"{t[:14]:>16s}" for t in available)
        print(head)
        picks = list(range(0, len(rows), max(1, every)))
        if picks[-1] != len(rows) - 1:
            picks.append(len(rows) - 1)
        for index in picks:
            row = rows[index]
            line = f"  {info['iterations'][index]:5d}"
            for term in available:
                line += f"{float(row.get('ego/reward/' + term, 0.0)):+16.6f}"
            print(line)


def print_top_level(runs):
    print("\n【总体】")
    for info in runs:
        last = info["rows"][-1]
        parts = [info["name"][:22]]
        for key, label in TOP_LEVEL:
            value = last.get(key)
            if value is not None:
                parts.append(f"{label} {value:+.5f}")
        print("  " + "  ".join(parts))


def print_checkpoint_summary(runs):
    if len(runs) < 2:
        return
    print("\n【跨版本汇总】每个版本推荐导出的那个")
    for info in runs:
        saved = checkpoint_iterations(info["path"])
        if not saved:
            continue
        last_iter, last_name = saved[-1]
        values = []
        for _, key, _ in CHECKPOINT_COLUMNS:
            value = window_mean(info["rows"], info["iterations"], last_iter, key, 8)
            values.append("—" if value is None else f"{value:.5f}")
        print(f"  {info['name'][:24]:24s} 最后一个 {last_name:14s} " + " ".join(values))


def print_legend(terms):
    lines = [(t, TERM_NOTES[t]) for t in terms if t in TERM_NOTES]
    if not lines:
        return
    print("\n【说明】")
    width = max(len(t) for t, _ in lines) + 2
    for term, note in lines:
        print(f"  {term:{width}s}{note}")


def write_csv(runs, path, terms):
    with Path(path).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "iteration", *terms, "task_reward", "fallen_fraction"])
        for info in runs:
            for index, row in enumerate(info["rows"]):
                writer.writerow(
                    [
                        info["name"],
                        info["iterations"][index],
                        *[row.get(f"ego/reward/{t}", "") for t in terms],
                        row.get("ego/task_reward", ""),
                        row.get("ego/fallen_fraction", ""),
                    ]
                )
    print(f"\nCSV 已写到 {path}")


def render(args):
    runs = [summarize(run, load(run)) for run in find_runs(args.runs)]
    if not runs:
        sys.exit("没找到任何 metrics.jsonl")
    terms = DEFAULT_TERMS if not args.terms else args.terms.split(",")
    terms = [t.strip().replace("ego/reward/", "") for t in terms if t.strip()]
    print_overview(runs, terms)
    print_comparison(runs, terms)
    print_top_level(runs)
    if args.checkpoints:
        print_checkpoints(runs, args.window)
        print_checkpoint_summary(runs)
    print_legend(terms)
    if args.every:
        print_timeline(runs, terms, args.every)
    if args.csv:
        write_csv(runs, args.csv, terms)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="训练目录（省略则取最近 3 个）")
    parser.add_argument("--terms", help="逗号分隔的奖励项，默认常用项")
    parser.add_argument("--every", type=int, default=0, help="额外打印时间序列，每 N 轮采样")
    parser.add_argument("--watch", type=float, default=0, help="每 N 秒刷新一次（Ctrl-C 退出）")
    parser.add_argument("--csv", help="导出 CSV 路径")
    parser.add_argument(
        "--checkpoints", action="store_true",
        help="列出该版本保存的每个 model_*.pt 及其指标（选 checkpoint 用）",
    )
    parser.add_argument(
        "--window", type=int, default=8,
        help="--checkpoints 时的滑动平均窗口，默认 8 轮",
    )
    args = parser.parse_args()

    if not args.watch:
        render(args)
        return
    try:
        while True:
            print("\033[2J\033[H", end="")
            print(datetime.now().strftime("%H:%M:%S"), f"（每 {args.watch:g} 秒刷新，Ctrl-C 退出）")
            render(args)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\n停止刷新")


if __name__ == "__main__":
    main()