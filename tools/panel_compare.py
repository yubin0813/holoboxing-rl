#!/usr/bin/env python3
"""把 batch_eval 的 summary.csv 按"池内/池外"分组对比（评估协议用）。

用法：
  python tools/panel_compare.py results/eval-xxx/summary.csv \
    --in-pool atk4-c96 atk6-v3 \
    --out-of-pool atk6-model384 atk3 atk13-73 atk14 atk32 atk30 ice1-2hand-stand-v3 ice1-2hand-paired-v7
"""
import argparse, csv, statistics as st

def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def summarize(rows):
    if not rows:
        return dict(n=0)
    n = len(rows)
    wins = sum(1 for r in rows if r["result"] == "胜")
    return dict(
        n=n,
        win=100.0 * wins / n,
        hits=st.mean(int(r["our_hits"]) for r in rows),
        p90=st.mean(float(r["impulse_p90"]) for r in rows),
        over5=st.mean(float(r["over5_pct"]) for r in rows),
        dist=st.mean(float(r["dist_mean"]) for r in rows),
        falls=st.mean(int(r["falls_us"]) for r in rows),
        hand=st.mean(float(r["hand_ratio"]) for r in rows),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--in-pool", nargs="*", default=[])
    ap.add_argument("--out-of-pool", nargs="*", default=[])
    a = ap.parse_args()
    rows = load(a.summary)
    in_set = set(a.in_pool)
    out_set = set(a.out_of_pool)
    groups = {
        "池内（训练对手）": [r for r in rows if r["opponent"] in in_set],
        "池外（晋升面板）": [r for r in rows if r["opponent"] in out_set],
    }
    if not in_set and not out_set:
        groups = {"全部": rows}
    for name, rs in groups.items():
        s = summarize(rs)
        if not s["n"]:
            print(f"{name}: 无对局")
            continue
        print(f"{name}: {s['n']} 局 | 胜率 {s['win']:.0f}% | 平均命中 {s['hits']:.1f} | "
              f"冲量P90 {s['p90']:.2f} | >5N·s {s['over5']:.0f}% | 距离 {s['dist']:.2f}m | "
              f"自倒 {s['falls']:.2f} | 右/左 {s['hand']:.1f}x")
    print("\n逐对手：")
    for r in rows:
        print(f"  {r['opponent']:26s} {r['role']:6s} {r['result']} {r['score_us']}:{r['score_them']} "
              f"hits={r['our_hits']:>3s} P90={float(r['impulse_p90']):.2f} dist={float(r['dist_mean']):.2f}")

if __name__ == "__main__":
    main()
