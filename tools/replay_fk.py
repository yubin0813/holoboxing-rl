#!/usr/bin/env python3
"""对回放做 MuJoCo 正运动学分析（纯 CPU）：位置/姿态/质心/支撑多边形/拳速。

replay 的 frames/state 里有 root 位姿 + 29 个关节角，本工具把它还原成 MuJoCo qpos，
用比赛用的同一个 MJCF 做 FK，得到官方判据用的刚体高度、质心、支撑多边形与平衡余量。

用法:
  .venv-holoboxing/bin/python tools/replay_fk.py <replay.hdf5> --outdir analysis/xxx
输出:
  <outdir>/fk-<side>.npz  逐帧数组（pelvis_z, torso_z, com, margin, tilt, ...）
  stdout 摘要：高度/前倾/单脚支撑/平衡余量/拳头速度
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ASSETS = Path("HoloMotion_assets/holoboxing/29dof")
XML = {
    "red": ASSETS / "g1_29dof_mode_15_boxing_gloves_red.xml",
    "blue": ASSETS / "g1_29dof_mode_15_boxing_gloves_blue.xml",
}
SIDES = ("red", "blue")


def load_replay(path):
    import h5py

    with h5py.File(path, "r") as handle:
        meta = json.loads(handle["meta/json"][()])
        data = dict(
            meta=meta,
            state=handle["frames/state"][:],
            time=handle["frames/time"][:],
            score=handle["frames/score"][:],
            contacts=[json.loads(x) for x in handle["contacts/json"][:]],
        )
    schema = meta["state_schema"]["robots"]
    out = {}
    for side in SIDES:
        fields = schema[side]["fields"]
        out[side] = {
            name: data["state"][:, spec["offset"]: spec["offset"] + spec["size"]]
            for name, spec in fields.items()
        }
        out[side]["joint_names"] = schema[side]["joint_names"]
    data["fields"] = out
    return data


class Kinematics:
    def __init__(self, side):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(XML[side]))
        self.data = mujoco.MjData(self.model)
        model = self.model
        self.bid = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in (
                "pelvis", "torso_link", "head_link",
                "left_wrist_yaw_link", "right_wrist_yaw_link",
                "left_ankle_roll_link", "right_ankle_roll_link",
                "left_shoulder_pitch_link", "right_shoulder_pitch_link",
                "left_elbow_link", "right_elbow_link",
            )
        }
        # 关键碰撞几何中心：head_link 的头部 geom、torso 的胸部 geom、pelvis、双手手套
        def geoms_of_body(name):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]

        self.key_geoms = {
            "head": geoms_of_body("head_link"),
            "chest": geoms_of_body("torso_link"),
            "pelvis": geoms_of_body("pelvis"),
            "left_glove": geoms_of_body("left_rubber_hand"),
            "right_glove": geoms_of_body("right_rubber_hand"),
        }
        # 脚底 7 个 box geom（body=ankle_roll_link, type=box）
        self.sole = {}
        for side_name in ("left", "right"):
            body = self.bid[f"{side_name}_ankle_roll_link"]
            self.sole[side_name] = [
                g for g in range(model.ngeom)
                if model.geom_bodyid[g] == body and model.geom_type[g] == 5
            ]
        self.corners = {}
        for side_name, geoms in self.sole.items():
            pts = []
            for g in geoms:
                sx, sy, sz = model.geom_size[g]
                for cx in (-sx, sx):
                    for cy in (-sy, sy):
                        for cz in (-sz, sz):
                            pts.append((cx, cy, cz))
            self.corners[side_name] = np.asarray(pts, dtype=float)

    def forward(self, root_pos, root_quat, joint_pos):
        data = self.data
        data.qpos[:] = np.concatenate([root_pos, root_quat, joint_pos])
        self.mujoco.mj_forward(self.model, data)
        bodies = {name: data.xpos[bid].copy() for name, bid in self.bid.items()}
        rot = {name: data.xmat[bid].reshape(3, 3).copy() for name, bid in self.bid.items()}
        com = data.subtree_com[self.bid["pelvis"]].copy()
        centers = {}
        for key, geoms in self.key_geoms.items():
            if geoms:
                centers[key] = np.mean([data.geom_xpos[g] for g in geoms], axis=0).copy()
            else:
                centers[key] = np.zeros(3)
        pts = {}
        for side_name, geoms in self.sole.items():
            world = []
            for g in geoms:
                xmat = data.geom_xmat[g].reshape(3, 3)
                world.append(data.geom_xpos[g] + self.corners[side_name] @ xmat.T)
            pts[side_name] = np.concatenate(world, axis=0)
        return bodies, rot, com, pts, centers


def hull_2d(points):
    """Andrew monotone chain，返回逆时针凸包。"""
    pts = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in points))
    if len(pts) <= 2:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def margin_to_hull(com_xy, hull):
    """点到凸包边界的带符号距离：正=在多边形内，负=出界。"""
    if len(hull) < 3:
        return -9.9
    inside = True
    best = 1e9
    n = len(hull)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        edge = b - a
        norm = np.linalg.norm(edge)
        if norm < 1e-12:
            continue
        # 凸包逆时针：内侧在边左侧
        cross = edge[0] * (com_xy[1] - a[1]) - edge[1] * (com_xy[0] - a[0])
        if cross < 0:
            inside = False
        best = min(best, abs(cross) / norm)
    return best if inside else -best


def analyse_side(replay, side, kin):
    fields = replay["fields"][side]
    root_pos = fields["root_position"]
    root_quat = fields["root_quaternion"]
    joint_pos = fields["joint_position"]
    time = replay["time"]
    n = len(time)
    out = {k: np.zeros(n) for k in (
        "pelvis_x", "pelvis_y", "pelvis_z", "torso_x", "torso_y", "torso_z",
        "head_z", "com_x", "com_y", "com_z", "head_tilt_deg", "torso_zx", "torso_zz", "head_zx", "head_zz",
        "tilt_torso_deg", "com_forward_m", "margin_m", "n_feet",
        "lfoot_minz", "rfoot_minz", "lwrist_speed", "rwrist_speed",
        "lwrist_x", "lwrist_y", "lwrist_z", "rwrist_x", "rwrist_y", "rwrist_z",
        "head_x", "head_y",
        "headc_x", "headc_y", "headc_z", "chestc_x", "chestc_y", "chestc_z",
        "pelvisc_x", "pelvisc_y", "pelvisc_z", "lglove_x", "lglove_y", "lglove_z",
        "rglove_x", "rglove_y", "rglove_z",
        "lshoulder_x", "lshoulder_y", "lshoulder_z",
        "rshoulder_x", "rshoulder_y", "rshoulder_z",
        "lelbow_x", "lelbow_y", "lelbow_z",
        "relbow_x", "relbow_y", "relbow_z",
    )}
    dt = np.diff(time, prepend=time[0] - 0.02)
    dt[dt <= 1e-6] = 0.02
    lwrist, rwrist = [], []
    for i in range(n):
        bodies, rot, com, pts, centers = kin.forward(root_pos[i], root_quat[i], joint_pos[i])
        out["headc_x"][i], out["headc_y"][i], out["headc_z"][i] = centers["head"]
        out["chestc_x"][i], out["chestc_y"][i], out["chestc_z"][i] = centers["chest"]
        out["pelvisc_x"][i], out["pelvisc_y"][i], out["pelvisc_z"][i] = centers["pelvis"]
        out["lglove_x"][i], out["lglove_y"][i], out["lglove_z"][i] = centers["left_glove"]
        out["rglove_x"][i], out["rglove_y"][i], out["rglove_z"][i] = centers["right_glove"]
        out["lshoulder_x"][i], out["lshoulder_y"][i], out["lshoulder_z"][i] = bodies["left_shoulder_pitch_link"]
        out["rshoulder_x"][i], out["rshoulder_y"][i], out["rshoulder_z"][i] = bodies["right_shoulder_pitch_link"]
        out["lelbow_x"][i], out["lelbow_y"][i], out["lelbow_z"][i] = bodies["left_elbow_link"]
        out["relbow_x"][i], out["relbow_y"][i], out["relbow_z"][i] = bodies["right_elbow_link"]
        out["pelvis_x"][i], out["pelvis_y"][i], out["pelvis_z"][i] = bodies["pelvis"]
        out["torso_x"][i], out["torso_y"][i], out["torso_z"][i] = bodies["torso_link"]
        out["head_z"][i] = bodies["head_link"][2]
        out["com_x"][i], out["com_y"][i], out["com_z"][i] = com
        zaxis = rot["torso_link"][:, 2]
        out["tilt_torso_deg"][i] = np.degrees(np.arccos(np.clip(zaxis[2], -1, 1)))
        out["torso_zx"][i], out["torso_zz"][i] = zaxis[0], zaxis[2]
        hz = rot["head_link"][:, 2]
        out["head_zx"][i], out["head_zz"][i] = hz[0], hz[2]
        out["head_tilt_deg"][i] = np.degrees(np.arccos(np.clip(hz[2], -1, 1)))
        out["head_x"][i], out["head_y"][i] = bodies["head_link"][:2]
        lw = bodies["left_wrist_yaw_link"]
        rw = bodies["right_wrist_yaw_link"]
        out["lwrist_x"][i], out["lwrist_y"][i], out["lwrist_z"][i] = lw
        out["rwrist_x"][i], out["rwrist_y"][i], out["rwrist_z"][i] = rw
        lwrist.append(lw)
        rwrist.append(rw)
    lwrist = np.asarray(lwrist)
    rwrist = np.asarray(rwrist)
    lv = (lwrist - np.roll(lwrist, 1, axis=0)) / dt[:, None]
    rv = (rwrist - np.roll(rwrist, 1, axis=0)) / dt[:, None]
    lv[0] = 0; rv[0] = 0
    out["lwrist_speed"] = np.linalg.norm(lv, axis=1)
    out["rwrist_speed"] = np.linalg.norm(rv, axis=1)
    out["lwrist_vx"], out["lwrist_vy"], out["lwrist_vz"] = lv[:, 0], lv[:, 1], lv[:, 2]
    out["rwrist_vx"], out["rwrist_vy"], out["rwrist_vz"] = rv[:, 0], rv[:, 1], rv[:, 2]

    # 支撑多边形 / 平衡余量 / 单脚支撑
    # 地面高度：用第 0 帧双脚最低点（初始站姿）估计
    _, _, _, pts0, _ = kin.forward(root_pos[0], root_quat[0], joint_pos[0])
    floor = min(pts0["left"][:, 2].min(), pts0["right"][:, 2].min())
    out["floor_z"] = floor
    for i in range(n):
        bodies, rot, com, pts, _ = kin.forward(root_pos[i], root_quat[i], joint_pos[i])
        feet = []
        for side_name in ("left", "right"):
            minz = pts[side_name][:, 2].min()
            out[f"{side_name[0]}foot_minz"][i] = minz
            if minz - floor < 0.01:
                feet.append(pts[side_name])
        out["n_feet"][i] = len(feet)
        if feet:
            hull = hull_2d(np.concatenate(feet)[:, :2])
            out["margin_m"][i] = margin_to_hull(com[:2], hull)
        else:
            out["margin_m"][i] = -9.9
    return out, floor


def main(argv):
    parser = argparse.ArgumentParser(description="回放 MuJoCo FK 分析")
    parser.add_argument("replay", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="抽帧步长，默认逐帧")
    args = parser.parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    replay = load_replay(args.replay)
    if args.stride > 1:
        for side in SIDES:
            f = replay["fields"][side]
            for k in ("root_position", "root_quaternion", "joint_position"):
                f[k] = f[k][:: args.stride]
        replay["time"] = replay["time"][:: args.stride]
    result = {}
    for side in SIDES:
        out, floor = analyse_side(replay, side, Kinematics(side))
        result[side] = out
        np.savez(args.outdir / f"fk-{side}.npz", **out)
        print(f"\n=== {side}  (floor_z={floor:.4f}) ===")
        print(f"  pelvis_z: mean {out['pelvis_z'].mean():.3f} min {out['pelvis_z'].min():.3f} "
              f"| torso_z: mean {out['torso_z'].mean():.3f} min {out['torso_z'].min():.3f}")
        print(f"  躯干前倾: mean {out['tilt_torso_deg'].mean():.1f}° p50 {np.percentile(out['tilt_torso_deg'],50):.1f}° "
              f"p90 {np.percentile(out['tilt_torso_deg'],90):.1f}° max {out['tilt_torso_deg'].max():.1f}°")
        print(f"  COM 高度 mean {out['com_z'].mean():.3f} | 支撑余量: mean {out['margin_m'].mean():.3f} "
              f"p10 {np.percentile(out['margin_m'],10):.3f} min {out['margin_m'].min():.3f} m")
        print(f"  单脚支撑时间 {100*np.mean(out['n_feet']==1):.1f}%  双脚 {100*np.mean(out['n_feet']==2):.1f}%  "
              f"腾空 {100*np.mean(out['n_feet']==0):.1f}%")
        print(f"  腕速: left mean {out['lwrist_speed'].mean():.2f} p90 {np.percentile(out['lwrist_speed'],90):.2f} "
              f"max {out['lwrist_speed'].max():.2f} | right mean {out['rwrist_speed'].mean():.2f} "
              f"p90 {np.percentile(out['rwrist_speed'],90):.2f} max {out['rwrist_speed'].max():.2f} m/s")
        print(f"  头部相对质心水平偏移: mean {np.mean(np.hypot(out['head_x']-out['com_x'], out['head_y']-out['com_y'])):.3f} m")
    # 附：联系人的击打者腕速
    print("\n=== 接触事件时的出拳腕速（按 actor/side）===")
    contacts = replay["contacts"]
    for side_id, side in ((0, "red"), (1, "blue")):
        speeds, parts = [], []
        for c in contacts:
            if c["actor"] != side_id:
                continue
            i = min(len(replay["time"]) - 1, int(round(c["physics_time_s"] / 0.02)))
            key = "lwrist_speed" if c["hand"] == "left" else "rwrist_speed"
            speeds.append(result[side][key][i])
            parts.append(c["target_body"])
        speeds = np.asarray(speeds)
        print(f"  {side}: n={len(speeds)} 腕速 P50 {np.percentile(speeds,50):.2f} "
              f"P90 {np.percentile(speeds,90):.2f} max {speeds.max():.2f} m/s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
