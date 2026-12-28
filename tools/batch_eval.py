#!/usr/bin/env python3
"""批量对战：我们的模型 vs 多个对手，输出汇总表。

用法:
  python tools/batch_eval.py --model 我们的.onnx --opponents a.onnx b.onnx ... --out results/batch1
  python tools/batch_eval.py --model 我们的.onnx --opponents-dir results/onnx/ --out results/batch1
  python tools/batch_eval.py --model 我们的.onnx --opponents a.onnx --dry-run   # 只列计划

对局是确定性的（固定初始姿态），所以"多局"靠换对手实现，比换 seed 更贴近真实比赛。
"""
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def analyze(match_json, ours_actor):
    d = json.load(open(match_json))
    S = d["summary"]
    F = d["frames"]
    imps, hand = [], {"left": 0, "right": 0}
    our_valid = their_valid = 0
    for f in F:
        for e in (f.get("contacts") or []):
            v = e.get("normal_impulse_ns")
            mine = (e.get("actor") == ours_actor)
            if mine and v is not None:
                imps.append(float(v))
            if e.get("valid"):
                if mine:
                    our_valid += 1
                    hand[e.get("hand")] += 1
                else:
                    their_valid += 1
    dist = [math.dist(f["root_pos"][0][:2], f["root_pos"][1][:2]) for f in F]
    us, them = S["final_score"][ours_actor], S["final_score"][1 - ours_actor]
    return {
        "score_us": us,
        "score_them": them,
        "result": "胜" if us > them else ("负" if us < them else "平"),
        "our_hits": our_valid,
        "their_hits": their_valid,
        "falls_us": S["fall_count"][ours_actor],
        "impulse_p50": round(pct(imps, .50), 2),
        "impulse_p90": round(pct(imps, .90), 2),
        "impulse_max": round(max(imps) if imps else 0.0, 2),
        "over5_pct": round(100 * our_valid / len(imps), 1) if imps else 0.0,
        "hand_ratio": round(hand["right"] / max(hand["left"], 1), 1),
        "dist_mean": round(sum(dist) / len(dist), 2),
        "model_id": S["model_id"][ours_actor],
    }


def run_match(red, blue):
    before = set(glob.glob(os.path.join(ROOT, "HoloMotion", "results", "match-*")))
    r = subprocess.run([os.path.join(ROOT, "boxing"), "match", red, blue],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines() or ["未知错误"])[-1]
    after = set(glob.glob(os.path.join(ROOT, "HoloMotion", "results", "match-*"))) - before
    if not after:
        return None, "没找到输出目录"
    return max(after, key=os.path.getmtime), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--opponents", nargs="*", default=[])
    ap.add_argument("--opponents-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--swap", action="store_true", help="每个对手跑两次：我们先手 + 我们后手")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model = args.model if os.path.isabs(args.model) else os.path.join(ROOT, args.model)
    if not os.path.isfile(model):
        sys.exit(f"找不到模型: {args.model}")
    opps = list(args.opponents)
    if args.opponents_dir:
        opps += sorted(glob.glob(os.path.join(args.opponents_dir, "*.onnx")))
    opps = [o if os.path.isabs(o) else os.path.join(ROOT, o) for o in opps]
    opps = [o for o in opps if os.path.realpath(o) != os.path.realpath(model)]
    if not opps:
        sys.exit("没有对手模型（用 --opponents 或 --opponents-dir 指定）")

    os.makedirs(args.out, exist_ok=True)
    my_sha = sha256(model)
    order = [(o, 0) for o in opps]
    if args.swap:
        order += [(o, 1) for o in opps]
    plan = [(o, "红(先手)" if a == 0 else "蓝(后手)", a) for o, a in order]

    print(f"我们的模型 : {args.model}")
    print(f"  sha256   : {my_sha}")
    print(f"对局计划   : {len(plan)} 局（{len(opps)} 个对手"
          + ("，红蓝互换" if args.swap else "") + "）")
    for o, role, _ in plan:
        print(f"  - {os.path.relpath(o, ROOT)}  [{role}]")
    print(f"输出目录   : {args.out}")
    if args.dry_run:
        print("\n(dry-run，不实际跑)")
        return

    rows = []
    for i, (opp, role, actor) in enumerate(plan, 1):
        name = os.path.splitext(os.path.basename(opp))[0]
        tag = f"{name}-{'red' if actor == 0 else 'blue'}"
        print(f"\n[{i}/{len(plan)}] vs {name}（我们 = {role}）...", flush=True)
        mdir, err = (run_match(model, opp) if actor == 0 else run_match(opp, model))
        if err:
            print(f"  ❌ {err}")
            continue
        a = analyze(os.path.join(mdir, "match.json"), actor)
        a.update(opponent=name, role=role, id_match=(a["model_id"] == my_sha))
        rows.append(a)
        sub = os.path.join(args.out, tag)
        os.makedirs(sub, exist_ok=True)
        for f in ("match.json", "replay.hdf5"):
            src = os.path.join(mdir, f)
            if os.path.exists(src):
                subprocess.run(["cp", src, os.path.join(sub, f)])
        print(f"  比分 {a['score_us']}:{a['score_them']} ({a['result']}) | 命中 {a['our_hits']} | "
              f"P90 {a['impulse_p90']} | 右手/左手 {a['hand_ratio']}x | 距离 {a['dist_mean']}m")

    if not rows:
        sys.exit("一局都没跑成功")

    hdr = ["opponent", "role", "result", "score_us", "score_them", "our_hits",
           "impulse_p50", "impulse_p90", "impulse_max", "over5_pct",
           "hand_ratio", "dist_mean", "falls_us", "id_match"]
    csv_path = os.path.join(args.out, "summary.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in hdr) + "\n")

    wins = sum(1 for r in rows if r["result"] == "胜")
    md = [f"# 批量对战汇总（{len(rows)} 局）\n",
          f"- 我们的模型 sha256: `{my_sha}`",
          f"- 全部对局 model_id 一致: {'是' if all(r['id_match'] for r in rows) else '否 ⚠️'}",
          f"- 战绩: {wins} 胜 / {sum(1 for r in rows if r['result']=='负')} 负 / "
          f"{sum(1 for r in rows if r['result']=='平')} 平\n",
          "| 对手 | 角色 | 结果 | 比分 | 命中 | 冲量P90 | 右/左 | 平均距离 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['opponent']} | {r['role']} | {r['result']} | {r['score_us']}:{r['score_them']} | "
                  f"{r['our_hits']} | {r['impulse_p90']} | {r['hand_ratio']}x | {r['dist_mean']} m |")
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n
    md += ["", f"- 平均命中 {mean('our_hits'):.1f}｜平均冲量P90 {mean('impulse_p90'):.2f} N·s"
              f"｜平均距离 {mean('dist_mean'):.2f} m｜右手/左手 {mean('hand_ratio'):.1f}x"]
    for role in ("红(先手)", "蓝(后手)"):
        sub = [r for r in rows if r["role"] == role]
        if sub:
            md.append(f"- **{role}** {len(sub)} 局：平均命中 "
                      f"{sum(r['our_hits'] for r in sub)/len(sub):.1f}，"
                      f"胜率 {100*sum(1 for r in sub if r['result']=='胜')/len(sub):.0f}%")
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(md))

    print("\n" + "\n".join(md[-8:]))
    print(f"\n汇总: {os.path.relpath(csv_path, ROOT)} / summary.md")


if __name__ == "__main__":
    main()