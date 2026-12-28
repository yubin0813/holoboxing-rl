#!/usr/bin/env python3
"""把各版本训练曲线和实战成绩画成图。

用法:
  python tools/plot_versions.py                 # 全部版本
  python tools/plot_versions.py atk4 atk11 atk13
输出:
  版本曲线.png    训练指标（按权重归一化，可跨版本比较）
  实战对比.png    每场对局的命中和比分
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 中文字体（系统里的 Noto Sans CJK）
for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"):
    if os.path.exists(_f):
        fm.fontManager.addfont(_f)
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "HoloMotion", "results")

RUNS = ["atk4", "atk6", "atk7", "atk8", "atk10", "atk11", "atk13"]

# 没有奖励快照的版本，用历史记录里的权重（近似）
KNOWN_WEIGHTS = {
    "atk4": {"facing_reward": 1.2, "vel_reward": 0.5, "strike_reward": 0.15,
             "offensive_hit_reward_punch": 80.0, "engagement_reward": 0.0,
             "impulse_hit_reward": 0.0, "active_hit_shaping_reward": 1.5},
    "atk6": {"facing_reward": 1.2, "vel_reward": 0.5, "strike_reward": 0.15,
             "offensive_hit_reward_punch": 80.0, "engagement_reward": 0.0,
             "impulse_hit_reward": 0.0, "active_hit_shaping_reward": 1.5},
    "atk7": {"facing_reward": 1.2, "vel_reward": 0.5, "strike_reward": 0.15,
             "offensive_hit_reward_punch": 80.0, "engagement_reward": 0.0,
             "impulse_hit_reward": 40.0, "active_hit_shaping_reward": 0.5},
    "atk11": {"facing_reward": 0.8, "vel_reward": 1.5, "strike_reward": 0.15,
              "offensive_hit_reward_punch": 80.0, "engagement_reward": 1.2,
              "impulse_hit_reward": 40.0, "active_hit_shaping_reward": 1.5},
}

PANELS = [
    ("offensive_hit_reward_punch", "每局命中次数", "#e6194b"),
    ("impulse_hit_reward", "每局冲量得分", "#f58231"),
    ("strike_reward", "每局对抗分 strike", "#3cb44b"),
    ("facing_reward", "每局朝向分", "#4363d8"),
    ("engagement_reward", "每局贴近分", "#911eb4"),
]
FALL_KEY = "ego/fallen_fraction"


def weights_of(run):
    snap = os.path.join(RES, run, "reward-config", "mujoco_rewards.py")
    w = {}
    if os.path.isfile(snap):
        lines = open(snap).read().split("\n")
        for i, l in enumerate(lines):
            m = re.match(r'\s*"([a-z_]+)",\s*$', l)
            if not m:
                continue
            v = re.match(r'\s*(-?[\d.e+-]+),\s*$', lines[i + 1])
            if v:
                w[m.group(1)] = float(v.group(1))
    for k, v in KNOWN_WEIGHTS.get(run, {}).items():
        w.setdefault(k, v)
    return w


def load(run):
    p = os.path.join(RES, run, "metrics.jsonl")
    if not os.path.isfile(p):
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return rows


def smooth(y, k=15):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def plot_training(runs):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.ravel()
    colors = plt.cm.tab10(np.linspace(0, 1, len(runs)))

    for ax, (key, title, _) in zip(axes[:5], PANELS):
        pass
    for idx, (key, title, color) in enumerate(PANELS):
        ax = axes[idx]
        for c, run in zip(colors, runs):
            rows = data.get(run)
            if not rows:
                continue
            w = weights.get(run, {}).get(key, 0.0)
            if not w:
                continue
            # 一局 3000 步；除权重还原成"原始量"，再乘回步数 → 每局贡献
            ys = np.array([r.get(f"ego/reward/{key}", 0.0) for r in rows]) / abs(w) * 3000
            xs = np.array([r["iteration"] for r in rows])
            s = smooth(ys)
            ax.plot(xs[len(xs) - len(s):], s, label=run, color=c, lw=1.6)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("训练轮数")
        ax.grid(alpha=0.3)

    ax = axes[5]
    for c, run in zip(colors, runs):
        rows = data.get(run)
        if not rows:
            continue
        ys = np.array([r.get(FALL_KEY, 0.0) for r in rows]) * 100
        xs = np.array([r["iteration"] for r in rows])
        s = smooth(ys)
        ax.plot(xs[len(xs) - len(s):], s, label=run, color=c, lw=1.6)
    ax.set_title("摔倒率（%）", fontsize=11)
    ax.set_xlabel("训练轮数")
    ax.grid(alpha=0.3)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(runs), frameon=False, fontsize=10)
    fig.suptitle("各版本训练曲线（已按各自奖励权重归一，可跨版本比较）", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = os.path.join(ROOT, "版本曲线.png")
    fig.savefig(out, dpi=130)
    print("已保存", out)


# 用通用名导出、无法从文件名判断的，按权重比对结果手工登记
ALIAS = {
    "boxing-1105-1702-bpu.onnx": "atk13",   # 权重余弦=1.0 对应 atk13/model_256
}


def onnx_to_version():
    """onnx 文件名 → 版本标签"""
    m = {}
    for p in glob.glob(os.path.join(RES, "*.onnx")):
        n = os.path.basename(p)
        if n.startswith(("atk4-c96", "atk4")):
            m[p] = "atk4(v2)"
        elif n.startswith("atk6-v3"):
            m[p] = "atk6(v3)"
        elif n.startswith("atk8"):
            m[p] = "atk8"
        elif n.startswith("atk10"):
            m[p] = "atk10"
        elif n.startswith("atk11"):
            m[p] = "atk11"
        elif n.startswith("atk13"):
            m[p] = "atk13"
        elif n in ALIAS:
            m[p] = ALIAS[n]
    return m


def plot_matches():
    import hashlib

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        return h.hexdigest()

    byhash = {sha(p): v for p, v in onnx_to_version().items()}
    rows = []
    for d in glob.glob(os.path.join(RES, "match-*")):
        mj = os.path.join(d, "match.json")
        if not os.path.isfile(mj):
            continue
        try:
            s = json.load(open(mj))["summary"]
        except Exception:
            continue
        ids = s["model_id"]
        for me, them in ((0, 1), (1, 0)):     # 两边都算，各从自己视角
            if ids[me] in byhash:
                rows.append((byhash[ids[me]], s["hit_count"][me], s["hit_count"][them],
                             s["final_score"][me], s["final_score"][them], s["fall_count"][me]))
    if not rows:
        print("没有可用的对局记录")
        return

    order = ["atk4(v2)", "atk6(v3)", "atk8", "atk10", "atk11", "atk13"]
    labels, ours, theirs, wins, falls = [], [], [], [], []
    for v in order:
        sub = [r for r in rows if r[0] == v]
        if not sub:
            continue
        labels.append(f"{v}\n({len(sub)}场)")
        ours.append(np.mean([r[1] for r in sub]))
        theirs.append(np.mean([r[2] for r in sub]))
        wins.append(sum(1 for r in sub if r[3] > r[4]) / len(sub) * 100)
        falls.append(sum(r[5] for r in sub))

    x = np.arange(len(labels))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
    a1.bar(x - 0.2, ours, 0.4, label="我方命中", color="#e6194b")
    a1.bar(x + 0.2, theirs, 0.4, label="对方命中", color="#4363d8")
    a1.set_xticks(x, labels)
    a1.set_ylabel("每场平均命中")
    a1.set_title("实战命中对比（越大越好）")
    a1.legend()
    a1.grid(axis="y", alpha=0.3)
    for i, (o, t) in enumerate(zip(ours, theirs)):
        a1.text(i - 0.2, o + 0.3, f"{o:.1f}", ha="center", fontsize=9)
        a1.text(i + 0.2, t + 0.3, f"{t:.1f}", ha="center", fontsize=9)

    a2.bar(x, wins, color="#3cb44b", alpha=0.8)
    a2.set_xticks(x, labels)
    a2.set_ylabel("胜率（%）")
    a2.set_ylim(0, 105)
    a2.set_title("实战胜率（含红蓝双向）")
    a2.grid(axis="y", alpha=0.3)
    for i, (w, f) in enumerate(zip(wins, falls)):
        a2.text(i, w + 2, f"{w:.0f}%", ha="center", fontsize=9)
        if f:
            a2.text(i, 5, f"摔{f}", ha="center", fontsize=9, color="red")

    fig.tight_layout()
    out = os.path.join(ROOT, "实战对比.png")
    fig.savefig(out, dpi=130)
    print("已保存", out)


if __name__ == "__main__":
    runs = sys.argv[1:] or RUNS
    data = {r: load(r) for r in runs}
    weights = {r: weights_of(r) for r in runs}
    have = [r for r in runs if data.get(r)]
    if not have:
        sys.exit("没有找到任何 metrics.jsonl")
    plot_training(have)
    plot_matches()