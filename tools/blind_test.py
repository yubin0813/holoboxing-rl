#!/usr/bin/env python3
"""盲测：自动导出候选 checkpoint，各打若干对手（可红蓝互换），出对比表。

用法:
  python tools/blind_test.py results/atk13
  python tools/blind_test.py results/atk13 --top 3 --metric impulse
  python tools/blind_test.py results/atk13 --ckpt model_73 --ckpt model_125
  python tools/blind_test.py results/atk13 --dry-run          # 只看计划

默认对手：v2 (atk4-c96) 和 v3 (atk6-v3)，红蓝互换 = 4 场/候选。
训练指标只用来挑候选，最终判断看这里的比分和命中。
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "HoloMotion")
RES = os.path.join(REPO, "results")
DEFAULT_OPPS = [
    os.path.join(RES, "atk4-c96.onnx"),   # v2
    os.path.join(RES, "atk6-v3-bpu.onnx"),  # v3
]
METRICS = {
    "impulse": "ego/reward/impulse_hit_reward",
    "hit": "ego/reward/offensive_hit_reward_punch",
    "strike": "ego/reward/strike_reward",
}


def resolve(p):
    if os.path.isabs(p) and os.path.exists(p):
        return p
    for base in (os.getcwd(), ROOT, REPO, RES):
        q = os.path.join(base, p)
        if os.path.exists(q):
            return os.path.abspath(q)
    return None


def load_metrics(run_dir):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "metrics.jsonl"))]
    return {r["iteration"]: r for r in rows}


def rank_checkpoints(run_dir, metric_key):
    rows = load_metrics(run_dir)
    cands = []
    for p in glob.glob(os.path.join(run_dir, "model_*.pt")):
        it = int(re.search(r"model_(\d+)", p).group(1))
        r = rows.get(it) or rows.get(it - 1)
        if r is None:
            continue
        # 用该 checkpoint 之后 10 轮的平均，避免单点噪声
        its = [i for i in rows if it <= i < it + 10]
        val = sum(rows[i].get(metric_key, 0.0) for i in its) / len(its) if its else r.get(metric_key, 0.0)
        cands.append((it, val, p))
    return sorted(cands, key=lambda x: -x[1])


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def do_export(ckpt, out):
    r = run(["bash", os.path.join(ROOT, "train", "04_export.sh"), ckpt, out, "--no-bpu"])
    return r.returncode == 0, (r.stderr or r.stdout or "").strip().splitlines()[-1:]


def do_match(red, blue):
    before = set(glob.glob(os.path.join(RES, "match-*")))
    r = run([os.path.join(ROOT, "boxing"), "match", red, blue])
    if r.returncode != 0:
        return None, "对局失败"
    after = set(glob.glob(os.path.join(RES, "match-*"))) - before
    if not after:
        return None, "没找到输出"
    return max(after, key=os.path.getmtime), None


def summarize(match_dir, ours_actor):
    s = json.load(open(os.path.join(match_dir, "match.json")))["summary"]
    return {
        "score_us": s["final_score"][ours_actor],
        "score_them": s["final_score"][1 - ours_actor],
        "hits_us": s["hit_count"][ours_actor],
        "falls_us": s["fall_count"][ours_actor],
        "end": s["end_reason"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--metric", default="impulse", choices=list(METRICS))
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--opponents", nargs="*", default=DEFAULT_OPPS)
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_dir = resolve(args.run)
    if not run_dir or not os.path.isfile(os.path.join(run_dir, "metrics.jsonl")):
        sys.exit(f"找不到训练目录: {args.run}")
    name = os.path.basename(run_dir.rstrip("/"))
    opps = [resolve(o) for o in args.opponents]
    if any(o is None for o in opps):
        sys.exit("有对手模型找不到")

    if args.ckpt:
        picks = []
        rows = load_metrics(run_dir)
        for c in args.ckpt:
            p = os.path.join(run_dir, c if c.endswith(".pt") else f"{c}.pt")
            if not os.path.isfile(p):
                sys.exit(f"找不到 checkpoint: {p}")
            it = int(re.search(r"model_(\d+)", p).group(1))
            picks.append((it, 0.0, p))
    else:
        picks = rank_checkpoints(run_dir, METRICS[args.metric])[: args.top]

    if not picks:
        sys.exit("没有可用 checkpoint")

    jobs = []
    for it, val, p in picks:
        for opp in opps:
            opp_name = os.path.splitext(os.path.basename(opp))[0]
            jobs.append((it, p, opp, opp_name, 0, "红(先手)"))
            if not args.no_swap:
                jobs.append((it, p, opp, opp_name, 1, "蓝(后手)"))

    print(f"训练目录 : {name}")
    print(f"排序指标 : {args.metric}")
    print("候选     :")
    for it, val, p in picks:
        print(f"  model_{it:<4} {args.metric}={val:.5f}")
    print(f"对手     : {', '.join(os.path.basename(o) for o in opps)}")
    print(f"对局总数 : {len(jobs)} 场（约 {len(jobs)*4} 分钟）")
    if args.dry_run:
        print("\n(dry-run，不实际跑)")
        return

    out_dir = args.out or os.path.join(RES, f"blindtest-{name}")
    os.makedirs(out_dir, exist_ok=True)

    exported = {}
    results = []
    for n, (it, ckpt, opp, opp_name, actor, role) in enumerate(jobs, 1):
        tag = f"model_{it}"
        onnx = exported.get(it)
        if onnx is None:
            onnx = os.path.join(RES, f"{name}-{tag}.onnx")
            print(f"\n[{n}/{len(jobs)}] 导出 {tag} ...", flush=True)
            ok, err = do_export(ckpt, onnx)
            if not ok:
                print(f"  ❌ 导出失败: {err}")
                continue
            exported[it] = onnx
        print(f"[{n}/{len(jobs)}] {tag} vs {opp_name}（我们={role}）...", flush=True)
        md, err = (do_match(onnx, opp) if actor == 0 else do_match(opp, onnx))
        if err:
            print(f"  ❌ {err}")
            continue
        row = summarize(md, actor)
        row.update(ckpt=tag, opponent=opp_name, role=role)
        results.append(row)
        print(f"  比分 {row['score_us']}:{row['score_them']} 命中 {row['hits_us']} 摔倒 {row['falls_us']}")

    if not results:
        sys.exit("没有一场成功")

    hdr = ["ckpt", "opponent", "role", "score_us", "score_them", "hits_us", "falls_us", "end"]
    csv_path = os.path.join(out_dir, "blindtest.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in results:
            f.write(",".join(str(r[k]) for k in hdr) + "\n")

    md = [f"# 盲测结果：{name}\n", "| checkpoint | 对手 | 角色 | 比分 | 命中 | 摔倒 | 结果 |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        win = "胜" if r["score_us"] > r["score_them"] else ("负" if r["score_us"] < r["score_them"] else "平")
        md.append(f"| {r['ckpt']} | {r['opponent']} | {r['role']} | "
                  f"{r['score_us']}:{r['score_them']} | {r['hits_us']} | {r['falls_us']} | {win} |")
    md.append("\n## 汇总\n")
    md.append("| checkpoint | 总命中 | 总胜场 | 总摔倒 | 平均分差 |")
    md.append("|---|---|---|---|---|")
    for it, val, p in picks:
        sub = [r for r in results if r["ckpt"] == f"model_{it}"]
        if not sub:
            continue
        md.append(f"| model_{it} | {sum(r['hits_us'] for r in sub)} | "
                  f"{sum(1 for r in sub if r['score_us'] > r['score_them'])}/{len(sub)} | "
                  f"{sum(r['falls_us'] for r in sub)} | "
                  f"{(sum(r['score_us']-r['score_them'] for r in sub)/len(sub)):+.1f} |")
    open(os.path.join(out_dir, "blindtest.md"), "w").write("\n".join(md))
    print("\n" + "\n".join(md[-8:]))
    print(f"\n结果: {os.path.relpath(out_dir, ROOT)}/blindtest.{{csv,md}}")


if __name__ == "__main__":
    main()