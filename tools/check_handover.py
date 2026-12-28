#!/usr/bin/env python3
"""交接包/检查点兼容性检查：把 .pt 里记录的代码与资源指纹和本机现状逐项对比。

用法:
  .venv-holoboxing/bin/python tools/check_handover.py <checkpoint.pt>
  .venv-holoboxing/bin/python tools/check_handover.py results/ice9-v3          # 取末存档
  .venv-holoboxing/bin/python tools/check_handover.py <ckpt> --json out.json

为什么需要它：
  训练用的 .pt 里带 `identity`（63 个训练代码文件的 sha256 + 5 个资源 sha256）。
  对方拿到 .pt 后，`INIT=resume` 会因为代码指纹不一致直接拒绝（除非显式放行），
  `INIT=policy` 则只加载权重、不会提醒你奖励代码已经不同了 —— 两种都要先看清楚差在哪。

退出码：
  0 完全一致（resume 可用）
  1 代码不同（policy 可用；resume 需 ALLOW_RESUME_CODE_CHANGE=1 且确认无害）
  2 资源不同（assets/下位控制器/初始状态不一致 → 观测分布都不同，必须先对齐）
  3 代码与资源都不同
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_ROOT = os.path.join(REPO, "HoloMotion", "holoboxing", "training")

DEFAULT_RESOURCES = {
    "lower_config": "models/holomotion-v2/config.yaml",
    "lower_onnx": "models/holomotion-v2/exported/model_10500.onnx",
    "assets": "HoloMotion_assets/holoboxing/resources.json",
    "arena_scene": "HoloMotion_assets/holoboxing/arena/boxing.xml",
    "initial_state": "HoloMotion_assets/holoboxing/initial-state.json",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_ckpt(arg: str) -> str:
    cands = [arg, os.path.join(REPO, arg), os.path.join(REPO, "HoloMotion", arg)]
    for cand in cands:
        if os.path.isdir(cand):
            cks = sorted(
                glob.glob(os.path.join(cand, "model_*.pt")),
                key=lambda p: int(
                    "".join(c for c in os.path.basename(p) if c.isdigit()) or 0
                ),
            )
            if cks:
                return cks[-1]
            sys.exit(f"{cand} 里没有 model_*.pt")
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    sys.exit(f"找不到检查点: {arg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--json", help="把结果写到 JSON")
    args = ap.parse_args()

    ckpt = resolve_ckpt(args.checkpoint)
    try:
        import torch
    except ImportError:
        sys.exit("需要 torch：用 .venv-holoboxing/bin/python 运行")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "identity" not in state:
        sys.exit("这个 .pt 不是训练 checkpoint（没有 identity 字段）")

    ident = state["identity"]
    code = ident.get("code") or {}
    shared = ident.get("shared_code") or {}
    res = ident.get("resources") or {}

    print(f"检查点: {os.path.relpath(ckpt, REPO)}")
    print(f"  迭代  : {state.get('iteration')}")
    print(f"  模式  : {(state.get('training_protocol') or {}).get('mode')}")
    cfg = state.get("config") or {}
    print(f"  维度  : actor={cfg.get('actor_dim')} action={cfg.get('action_dim')} envs={cfg.get('num_envs')}")
    if state.get("resume_source"):
        print(f"  来源  : {state['resume_source'].get('checkpoint')} @ {state['resume_source'].get('iteration')}")

    code_diff, code_missing, code_ok = [], [], 0
    for rel, want in code.items():
        path = os.path.join(CODE_ROOT, rel)
        if not os.path.isfile(path):
            code_missing.append(rel)
            continue
        got = sha256(path)
        if got == want:
            code_ok += 1
        else:
            code_diff.append((rel, want, got))

    res_diff, res_missing, res_ok = [], [], 0
    for key, want in res.items():
        path = DEFAULT_RESOURCES.get(key)
        if not path or not os.path.isfile(os.path.join(REPO, path)):
            res_missing.append(key)
            continue
        got = sha256(os.path.join(REPO, path))
        if got == want:
            res_ok += 1
        else:
            res_diff.append((key, path, want, got))

    print(f"\n代码指纹: {code_ok}/{len(code)} 一致")
    for rel, want, got in code_diff:
        print(f"  ✗ {rel}\n      包内 {want[:12]}  本机 {got[:12]}")
    for rel in code_missing:
        print(f"  ? 缺失 {rel}")

    print(f"资源指纹: {res_ok}/{len(res)} 一致")
    for key, path, want, got in res_diff:
        print(f"  ✗ {key} ({path})\n      包内 {want[:12]}  本机 {got[:12]}")
    for key in res_missing:
        print(f"  ? 缺失 {key} → {DEFAULT_RESOURCES.get(key)}")

    run_dir = os.path.dirname(ckpt)
    reward_json = os.path.join(run_dir, "reward-config", "rewards.json")
    if os.path.isfile(reward_json):
        print(f"\n这轮实际生效的奖励权重快照:\n  {os.path.relpath(reward_json, REPO)}")
        print(f"  复现时用: HOLOBOXING_REWARD_SET={os.path.abspath(reward_json)}")
    else:
        print("\n⚠️ 同目录没有 reward-config/rewards.json（老 run 或已裁剪）——奖励权重只能从 train.log 反推")

    code_bad, res_bad = bool(code_diff or code_missing), bool(res_diff or res_missing)
    print("\n结论:")
    if not code_bad and not res_bad:
        print("  ✅ 与本机完全一致：INIT=resume 可以直接接续")
    else:
        if res_bad:
            print("  ❌ 资源不一致：assets / 下位控制器 / 初始状态必须先对齐，否则观测分布不同")
        if code_bad:
            print("  ⚠️ 代码不一致：INIT=policy 可以接着练（只加载权重）；")
            print("     INIT=resume 必须加 ALLOW_RESUME_CODE_CHANGE=1，且先确认改动只是奖励/注释")

    if args.json:
        json.dump(
            {
                "checkpoint": ckpt,
                "iteration": state.get("iteration"),
                "code_ok": code_ok,
                "code_total": len(code),
                "code_diff": [r[0] for r in code_diff],
                "code_missing": code_missing,
                "resources_ok": res_ok,
                "resources_total": len(res),
                "resources_diff": [r[0] for r in res_diff],
                "resources_missing": res_missing,
                "reward_config": reward_json if os.path.isfile(reward_json) else None,
            },
            open(args.json, "w"),
            ensure_ascii=False,
            indent=2,
        )
        print(f"\nJSON: {args.json}")

    return 0 if not code_bad and not res_bad else (3 if code_bad and res_bad else (1 if code_bad else 2))


if __name__ == "__main__":
    raise SystemExit(main())