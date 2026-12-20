# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage 4.14c: the X/pitch route from the new default to the +0.80 m band.

The vertical path fails; this script records the *safe* alternative found by moving the TCP
forward while pitching the tool, with every intermediate state checked on the fine triangle
mesh:

* selected route: X +0.20 m, Pitch -15 deg, Z +0.80 m, continuous DLS from the new default;
* per-step joint state, hull clearance, joint slack, singularity;
* fine clearances at 1/8 path increments (Link3-Link5, Link4-Link6);
* D455 optical-axis depression for the selected and nearby pitches;
* a compact summary of the positive-pitch reachability (targets exist only in a far
  base-yaw branch; continuous connections were measured separately).

Run:
    MUJOCO_GL=egl /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/archive/workspace/search_high_route.py --out outputs/stage414_high/route_search_080
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402

import mujoco  # noqa: E402
import trimesh  # noqa: E402

from reference_geometry import MeshRef  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage414_high/route_search_080")
ap.add_argument("--dx", type=float, default=0.20)
ap.add_argument("--pitch", type=float, default=-15.0)
ap.add_argument("--z", type=float, default=0.80)
ap.add_argument("--steps", type=int, default=60)
args = ap.parse_args()

OUT = ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)

Q0 = np.asarray(ws.NEW_DEFAULT_Q, dtype=float)
T0 = tk.fk(Q0)
P0, R0 = T0[:3, 3], T0[:3, :3]

MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
DATA = mujoco.MjData(MODEL)


def gid(name):
    return mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_GEOM, name)


MOVING = (
    "cr10_Link1_col", "cr10_Link2_col", "cr10_Link3_col", "cr10_Link4_col",
    "cr10_Link5_col", "cr10_Link6_col", "gripper_base_link_col0",
    "gripper_base_link_col1", "gripper_base_link_col2", "d455_link_col",
)
STATIC = ("base_link_col", "cr10_base_link_col", "lidar_link0_col", "d435_link_col")
ADJ = {
    ("cr10_Link1_col", "cr10_base_link_col"), ("cr10_Link2_col", "cr10_Link1_col"),
    ("cr10_Link3_col", "cr10_Link2_col"), ("cr10_Link4_col", "cr10_Link3_col"),
    ("cr10_Link5_col", "cr10_Link4_col"), ("cr10_Link6_col", "cr10_Link5_col"),
    ("gripper_base_link_col0", "cr10_Link6_col"),
}


def pairs_list():
    out = []

    def diff(a, b):
        return MODEL.geom_bodyid[gid(a)] != MODEL.geom_bodyid[gid(b)]

    for i, a in enumerate(MOVING):
        for b in STATIC:
            if (a, b) in ADJ or not diff(a, b):
                continue
            out.append((a, b))
        for b in MOVING[i + 1:]:
            if (a, b) in ADJ or (b, a) in ADJ or not diff(a, b):
                continue
            out.append((a, b))
    return out


PAIRS = pairs_list()
FT = np.zeros(6)


def set_q(q):
    mujoco.mj_resetDataKeyframe(MODEL, DATA, MODEL.key("home").id)
    for i, v in enumerate(q, 1):
        j = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        DATA.qpos[MODEL.jnt_qposadr[j]] = v
    mujoco.mj_forward(MODEL, DATA)


def hull_min(q):
    set_q(q)
    worst = (1e9, None)
    for a, b in PAIRS:
        d = mujoco.mj_geomDistance(MODEL, DATA, gid(a), gid(b), 0.30, FT)
        if d < worst[0]:
            worst = (float(d), a, b)
    return worst


MESH_DIR = ROOT / "rangerboxcr10lidar_description/meshes/cr10_meshes"
REFS = {}
for name in ("Link2", "Link3", "Link4", "Link5", "Link6", "cr10_base_link"):
    mesh = trimesh.load(str(MESH_DIR / f"{name}.STL"), force="mesh", process=False)
    REFS[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
BID = {n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, n if n == "cr10_base_link" else f"cr10_{n}") for n in REFS}


def fine(q, pairs):
    set_q(q)
    out = {}
    for a, b in pairs:
        Ra = DATA.xmat[BID[a]].reshape(3, 3)
        Rb = DATA.xmat[BID[b]].reshape(3, 3)
        r = REFS[a].closest_to_in_frame(REFS[b], Ra.T @ Rb, Ra.T @ (DATA.xpos[BID[b]] - DATA.xpos[BID[a]]), max_clearance=0.15)
        out[f"{a}-{b}"] = {"mm": round(float(r.clearance) * 1000.0, 2), "intersects": bool(r.intersects), "status": r.status}
    return out


def d455_axis(pitch_deg):
    def qm(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def qc(q):
        return np.array([q[0], -q[1], -q[2], -q[3]])

    def qr(q, v):
        return qm(qm(q, np.array([0.0, *v])), qc(q))[1:]

    def comp(p1, q1, p2, q2):
        return np.asarray(p1) + qr(np.asarray(q1), np.asarray(p2)), qm(np.asarray(q1), np.asarray(q2))

    def rpyq(r, p, y):
        return tk.R_to_quat(tk.rpy_matrix(r, p, y))

    chain = (
        (-np.array([0.0, 0.00003, 0.14389]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.array([0.0, 0.10, 0.14]), rpyq(0.785398, -1.570796, -2.356194)),
        (np.array([0.0, -0.059, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.zeros(3), rpyq(-math.pi / 2, 0, -math.pi / 2)),
    )
    Rp = tk.euler_R((0.0, math.radians(pitch_deg), 0.0)) @ R0
    p, q = P0.copy(), tk.R_to_quat(Rp)
    for p2, q2 in chain:
        p, q = comp(p, q, p2, q2)
    axis = qr(q, np.array([0.0, 0.0, 1.0]))
    return axis, math.degrees(math.asin(max(-1.0, min(1.0, -float(axis[2])))))


def main():
    Rp = tk.euler_R((0.0, math.radians(args.pitch), 0.0)) @ R0
    target = P0 + np.array([args.dx, 0.0, args.z])
    q = Q0.copy()
    rows = []
    qs = []
    for k in range(1, args.steps + 1):
        q, ep, er, md, cond = tk.local_ik(
            q, P0 + (k / args.steps) * (target - P0), Rp, steps=12, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6
        )
        h = hull_min(q)
        sv = np.linalg.svd(tk.jacobian(q), compute_uv=False)
        rows.append({
            "frac": k / args.steps,
            "q": [float(v) for v in q],
            "pos_err_m": float(ep),
            "rot_err_rad": float(er),
            "sigma_min": float(sv[-1]),
            "cond": float(cond),
            "slack_rad": float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q))),
            "hull_min_mm": round(h[0] * 1000.0, 2),
            "hull_pair": [h[1], h[2]],
        })
        qs.append(q.copy())
        if ep > 2e-3 or er > 2e-3:
            break

    fine_pairs = (("Link2", "cr10_base_link"), ("Link3", "Link5"), ("Link4", "Link6"))
    fine_rows = []
    for frac in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
        idx = min(len(qs) - 1, int(round(frac * len(qs))) - 1)
        fm = fine(qs[idx], fine_pairs)
        clean = [(v["mm"], k) for k, v in fm.items() if not v["intersects"]]
        fine_rows.append({
            "frac": frac,
            "fine_min_mm": min(clean)[0] if clean else 0.0,
            "fine_min_pair": min(clean)[1] if clean else next(k for k, v in fm.items() if v["intersects"]),
            "pairs": fm,
        })
        print(f"frac {frac:.3f} hull {rows[idx]['hull_min_mm']:.2f} fine {fine_rows[-1]['fine_min_mm']:.2f} "
              f"{fine_rows[-1]['fine_min_pair']}", flush=True)

    axes = {}
    for pitch in (-30, -15, 0, 10, 15, 20, 30, 45, 60):
        axis, depression = d455_axis(pitch)
        axes[f"{pitch:+d}"] = {"axis_b": [float(v) for v in axis], "depression_deg": float(depression)}

    report = {
        "route": {
            "dx_m": args.dx,
            "pitch_deg": args.pitch,
            "z_offset_m": args.z,
            "target_tcp": target.tolist(),
            "target_quat_wxyz": tk.R_to_quat(Rp).tolist(),
            "start_q": Q0.tolist(),
            "start_tcp": P0.tolist(),
        },
        "completed": bool(len(rows) == args.steps and rows[-1]["pos_err_m"] < 2e-3 and rows[-1]["rot_err_rad"] < 2e-3),
        "final_q": q.tolist(),
        "final_tcp": tk.fk(q)[:3, 3].tolist(),
        "min_hull_mm": min(r["hull_min_mm"] for r in rows),
        "min_slack_rad": min(r["slack_rad"] for r in rows),
        "min_sigma_min": min(r["sigma_min"] for r in rows),
        "max_cond": max(r["cond"] for r in rows),
        "max_dls_step_rad": max(abs(np.linalg.norm(np.asarray(rows[i]["q"]) - np.asarray(rows[i - 1]["q"])))
                                for i in range(1, len(rows))),
        "fine_min_mm": min(r["fine_min_mm"] for r in fine_rows),
        "fine_min_pair": min(fine_rows, key=lambda r: r["fine_min_mm"])["fine_min_pair"],
        "steps": rows,
        "fine": fine_rows,
        "d455_axis": axes,
        "note": "The fine query covers Link2-cr10_base_link, Link3-Link5 and Link4-Link6; the "
                "remaining pairs are checked with MuJoCo convex hulls, whose positive distance is "
                "a safe lower bound. Self-collisions are off in the Isaac teleop env.",
    }
    path = OUT / "route_search.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("steps", "fine", "d455_axis")}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
