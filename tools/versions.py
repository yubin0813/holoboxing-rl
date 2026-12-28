#!/usr/bin/env python3
"""汇总所有训练版本与对战记录。

用法:
  python tools/versions.py              # 打印两张表
  python tools/versions.py --md out.md  # 同时写出 markdown
"""
import argparse
import glob
import hashlib
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "HoloMotion", "results")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def runs_table():
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, "*"))):
        mp = os.path.join(d, "metrics.jsonl")
        if not os.path.isfile(mp):
            continue
        rows_ = load_jsonl(mp)
        if not rows_:
            continue
        name = os.path.basename(d)
        n = len(rows_)
        last30 = rows_[-30:]
        avg = lambda k: sum(r.get(k, 0.0) for r in last30) / len(last30)
        hit = [r.get("ego/reward/offensive_hit_reward_punch", 0.0) for r in rows_]
        imps = [r.get("ego/reward/impulse_hit_reward", 0.0) for r in rows_]
        mtimes = os.path.getmtime(mp)
        rows.append({
            "name": name,
            "rounds": n,
            "hit": avg("ego/reward/offensive_hit_reward_punch"),
            "hit_peak": max(hit),
            "strike": avg("ego/reward/strike_reward"),
            "impulse": avg("ego/reward/impulse_hit_reward"),
            "impulse_peak": max(imps) if imps else 0.0,
            "engagement": avg("ego/reward/engagement_reward"),
            "fall": avg("ego/fallen_fraction") * 100,
            "task": avg("ego/task_reward"),
            "secs": rows_[-1].get("elapsed_seconds", 0),
            "mtime": mtimes,
        })
    return sorted(rows, key=lambda r: r["mtime"])


def onnx_names():
    names = {}
    for p in glob.glob(os.path.join(RES, "*.onnx")) + glob.glob(os.path.join(ROOT, "models", "**", "*.onnx"), recursive=True):
        try:
            names[sha(p)] = os.path.basename(p)
        except OSError:
            pass
    return names


def matches_table():
    names = onnx_names()
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, "match-*"))):
        mj = os.path.join(d, "match.json")
        if not os.path.isfile(mj):
            continue
        try:
            D = json.load(open(mj))
            s, F = D["summary"], D["frames"]
        except (json.JSONDecodeError, KeyError):
            continue
        ids = s.get("model_id", ["?", "?"])
        imps = sorted(float(e["normal_impulse_ns"])
                      for f in F for e in (f.get("contacts") or [])
                      if e.get("normal_impulse_ns") is not None)
        p90 = imps[int(round(0.9 * (len(imps) - 1)))] if imps else 0.0
        dist = [math.dist(f["root_pos"][0][:2], f["root_pos"][1][:2]) for f in F]
        inr = 100 * sum(1 for x in dist if 0.6 <= x <= 1.2) / len(dist) if dist else 0
        rows.append({
            "dir": os.path.basename(d),
            "red": names.get(ids[0], ids[0][:8]),
            "blue": names.get(ids[1], ids[1][:8]),
            "score": s.get("final_score"),
            "hits": s.get("hit_count"),
            "falls": s.get("fall_count"),
            "end": s.get("end_reason"),
            "p90": p90,
            "inrange": inr,
            "mtime": os.path.getmtime(mj),
        })
    return sorted(rows, key=lambda r: r["mtime"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None)
    ap.add_argument("--csv", default=None, help="把对战记录导出成 CSV")
    args = ap.parse_args()

    runs = runs_table()
    matches = matches_table()
    out = []

    out.append("# 版本总表\n")
    out.append("## 训练版本\n")
    out.append("| 版本 | 轮数 | 耗时 | 命中 | 命中峰值 | strike | impulse | impulse峰值 | engagement | 摔倒% | task |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        out.append(f"| {r['name']} | {r['rounds']} | {r['secs']/60:.0f}min | {r['hit']:.5f} | "
                   f"{r['hit_peak']:.5f} | {r['strike']:+.4f} | {r['impulse']:.5f} | "
                   f"{r['impulse_peak']:.4f} | {r['engagement']:.3f} | {r['fall']:.2f} | {r['task']:.4f} |")

    out.append("\n## 对战记录\n")
    out.append("| 对局 | 红方 | 蓝方 | 比分 | 命中 | 摔倒 | 冲量P90 | 打击范围% |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in matches:
        out.append(f"| {m['dir']} | {m['red']} | {m['blue']} | {m['score']} | {m['hits']} | "
                   f"{m['falls']} | {m['p90']:.2f} | {m['inrange']:.0f} |")

    text = "\n".join(out)
    print(text)
    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["match", "red", "blue", "score_red", "score_blue",
                        "hits_red", "hits_blue", "falls_red", "falls_blue",
                        "end", "impulse_p90_ns", "in_range_pct", "time"])
            for m in matches:
                import datetime as _dt
                w.writerow([m["dir"], m["red"], m["blue"],
                            m["score"][0], m["score"][1],
                            m["hits"][0], m["hits"][1],
                            m["falls"][0], m["falls"][1],
                            m["end"], round(m["p90"], 3), round(m["inrange"], 1),
                            _dt.datetime.fromtimestamp(m["mtime"]).strftime("%m-%d %H:%M")])
        print(f"\nCSV 已写入: {args.csv}")

    if args.md:
        open(args.md, "w").write(text + "\n")
        print(f"\n已写入: {args.md}")


if __name__ == "__main__":
    main()