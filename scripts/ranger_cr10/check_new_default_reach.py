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

"""Stage 4.14b: can the selected new initial pose raise the TCP +0.80 m safely?

The new default is ``workspace_limits.NEW_DEFAULT_Q`` (TCP 0.6998, -0.0999, 0.4727 m).
This script holds X/Y and the tool attitude, walks continuously to ``+0.80 m``, and measures:

* per-step IK residual, Jacobian singularity, joint-limit slack, hull clearance and contacts;
* the fine triangle-mesh clearance at selected heights (the 15 mm margin decision);
* the safe-height boundary (last >= 15 mm, last collision-free, first intersection);
* the IK branches that reach +0.80 m and whether any of them is clear;
* the D455 optical-axis depression for positive pitch (diagnostic only; the workspace is
  not expanded when +0.80 m fails).

Run:
    MUJOCO_GL=egl /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_new_default_reach.py --out outputs/stage414_high/new_default_high_pitch
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402

import mujoco  # noqa: E402
import trimesh  # noqa: E402

from reference_geometry import MeshRef  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage414_high/new_default_high_pitch")
ap.add_argument("--max-z", type=float, default=0.80)
ap.add_argument("--path-step", type=float, default=0.01)
ap.add_argument("--fine-from", type=float, default=0.48)
ap.add_argument("--fine-to", type=float, default=0.72)
ap.add_argument("--fine-step", type=float, default=0.02)
ap.add_argument("--branches", type=int, default=300)
args = ap.parse_args()

OUT = ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)

Q0 = np.array(ws.NEW_DEFAULT_Q, dtype=float)
T0 = tk.fk(Q0)
P0, R0 = T0[:3, 3], T0[:3, :3]
MARGIN_MM = 15.0

# ---------------------------------------------------------------------------------------
# MuJoCo model and inter-body pair list
# ---------------------------------------------------------------------------------------
MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
DATA = mujoco.MjData(MODEL)


def geom_id(name):
    return mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_GEOM, name)


MOVING = (
    "cr10_Link1_col", "cr10_Link2_col", "cr10_Link3_col", "cr10_Link4_col",
    "cr10_Link5_col", "cr10_Link6_col", "gripper_base_link_col0",
    "gripper_base_link_col1", "gripper_base_link_col2", "d455_link_col",
)
STATIC = ("base_link_col", "cr10_base_link_col", "lidar_link0_col", "d435_link_col")
ADJACENT = {
    ("cr10_Link1_col", "cr10_base_link_col"), ("cr10_Link2_col", "cr10_Link1_col"),
    ("cr10_Link3_col", "cr10_Link2_col"), ("cr10_Link4_col", "cr10_Link3_col"),
    ("cr10_Link5_col", "cr10_Link4_col"), ("cr10_Link6_col", "cr10_Link5_col"),
    ("gripper_base_link_col0", "cr10_Link6_col"),
}


def _pairs():
    out = []

    def different(a, b):
        return MODEL.geom_bodyid[geom_id(a)] != MODEL.geom_bodyid[geom_id(b)]

    for i, a in enumerate(MOVING):
        for b in STATIC:
            if (a, b) in ADJACENT or not different(a, b):
                continue
            out.append((a, b))
        for b in MOVING[i + 1:]:
            if (a, b) in ADJACENT or (b, a) in ADJACENT or not different(a, b):
                continue
            out.append((a, b))
    return out


PAIRS = _pairs()
FROMTO = np.zeros(6)


def set_config(q):
    mujoco.mj_resetDataKeyframe(MODEL, DATA, MODEL.key("home").id)
    for i, value in enumerate(q, 1):
        joint = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        DATA.qpos[MODEL.jnt_qposadr[joint]] = value
    mujoco.mj_forward(MODEL, DATA)


def hull_scan(q):
    set_config(q)
    rows = []
    for a, b in PAIRS:
        distance = mujoco.mj_geomDistance(MODEL, DATA, geom_id(a), geom_id(b), 0.30, FROMTO)
        rows.append((float(distance), a, b))
    rows.sort()
    contacts = []
    for c in range(DATA.ncon):
        na = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, DATA.contact[c].geom1) or "?"
        nb = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, DATA.contact[c].geom2) or "?"
        if na in MOVING or nb in MOVING:
            contacts.append([na, nb, float(DATA.contact[c].dist)])
    return rows, contacts


# ---------------------------------------------------------------------------------------
# Fine triangle-mesh reference on the arm pairs
# ---------------------------------------------------------------------------------------
MESH_DIR = ROOT / "rangerboxcr10lidar_description/meshes/cr10_meshes"
FINE_NAMES = ("Link1", "Link2", "Link3", "Link4", "Link5", "Link6")
REFS = {}
for name in FINE_NAMES:
    mesh = trimesh.load(str(MESH_DIR / f"{name}.STL"), force="mesh", process=False)
    REFS[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
BID = {name: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, f"cr10_{name}") for name in FINE_NAMES}
FINE_PAIRS = (
    ("Link1", "Link5"), ("Link2", "Link4"), ("Link2", "Link5"),
    ("Link3", "Link5"), ("Link4", "Link6"), ("Link3", "Link6"),
)


def fine_reference(q, pairs=FINE_PAIRS):
    set_config(q)
    out = {}
    for a, b in pairs:
        Ra = DATA.xmat[BID[a]].reshape(3, 3)
        Rb = DATA.xmat[BID[b]].reshape(3, 3)
        rotation = Ra.T @ Rb
        translation = Ra.T @ (DATA.xpos[BID[b]] - DATA.xpos[BID[a]])
        result = REFS[a].closest_to_in_frame(REFS[b], rotation, translation, max_clearance=0.15)
        out[f"{a}-{b}"] = {
            "clearance_mm": round(float(result.clearance) * 1000.0, 2),
            "intersects": bool(result.intersects),
            "status": result.status,
        }
    return out


# ---------------------------------------------------------------------------------------
# Path and diagnostics
# ---------------------------------------------------------------------------------------
def walk_to_cartesian(z_offset, steps=80):
    """Continuous DLS path from the new default posture to P0 + (0, 0, z_offset)."""
    target = P0 + np.array([0.0, 0.0, z_offset])
    q = Q0.copy()
    rows = []
    for k in range(1, steps + 1):
        q, ep, er, max_dq, cond = tk.local_ik(
            q, P0 + (k / steps) * (target - P0), R0, steps=20, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-7
        )
        sv = np.linalg.svd(tk.jacobian(q), compute_uv=False)
        rows.append({
            "dz_m": z_offset * k / steps,
            "q": q.tolist(),
            "pos_err_m": float(ep),
            "rot_err_rad": float(er),
            "sigma_min": float(sv[-1]),
            "cond": float(cond),
            "max_dls_step_rad": float(max_dq),
            "slack_rad": float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q))),
        })
    return q, rows


def d455_axis(pitch_deg):
    """Actual D455 optical axis from the TCP pose and the URDF mount chain (ROS +Z optical)."""
    # TCP -> Link6 is the inverse of the constant tool offset.
    tcp_to_link6_p = -np.array([0.0, 0.00003, 0.14389])
    tcp_to_link6_q = np.array([1.0, 0.0, 0.0, 0.0])

    def qmul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    def qconj(q):
        return np.array([q[0], -q[1], -q[2], -q[3]])

    def qrot(q, v):
        return qmul(qmul(q, np.array([0.0, *v])), qconj(q))[1:]

    def compose(p1, q1, p2, q2):
        return np.asarray(p1) + qrot(np.asarray(q1), np.asarray(p2)), qmul(np.asarray(q1), np.asarray(q2))

    def rpy_q(r, p, y):
        return tk.R_to_quat(tk.rpy_matrix(r, p, y))

    chain = (
        (tcp_to_link6_p, tcp_to_link6_q),
        (np.array([0.0, 0.10, 0.14]), rpy_q(0.785398, -1.570796, -2.356194)),
        (np.array([0.0, -0.059, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
        (np.zeros(3), rpy_q(-math.pi / 2, 0, -math.pi / 2)),
    )
    Rp = tk.euler_R((0.0, math.radians(pitch_deg), 0.0)) @ R0
    p, q = P0.copy(), tk.R_to_quat(Rp)
    for p2, q2 in chain:
        p, q = compose(p, q, p2, q2)
    axis = qrot(q, np.array([0.0, 0.0, 1.0]))
    return axis, math.degrees(math.asin(max(-1.0, min(1.0, -float(axis[2])))))


def main():
    report = {
        "question": "With the new default pose, can the TCP be raised +0.80 m safely (15 mm fine margin)?",
        "new_default": {
            "q": Q0.tolist(),
            "tcp": P0.tolist(),
            "rpy_deg": [float(math.degrees(v)) for v in tk.R_to_rpy(R0)],
            "quat_wxyz": tk.R_to_quat(R0).tolist(),
            "orientation_vs_old_default_deg": float(
                math.degrees(math.acos(float(np.clip((np.trace(tk.R_NEUTRAL.T @ R0) - 1.0) / 2.0, -1.0, 1.0))))
            ),
            "joint_slack_rad": float(np.min(np.minimum(Q0 - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - Q0))),
        },
        "thresholds": {"fine_margin_mm": MARGIN_MM, "pos_err_m": 2e-3, "rot_err_rad": 2e-3},
    }
    print(f"new default TCP {P0} rpy {np.degrees(tk.R_to_rpy(R0))}")

    # -- 1. path to +0.80, hull every step -----------------------------------------
    q_end, rows = walk_to_cartesian(args.max_z)
    for row in rows:
        hull, contacts = hull_scan(np.asarray(row["q"]))
        row["hull_min_mm"] = round(hull[0][0] * 1000.0, 2)
        row["hull_pair"] = [hull[0][1], hull[0][2]]
        row["contacts"] = contacts
    worst_hull = min(rows, key=lambda r: r["hull_min_mm"])
    report["path_to_080"] = rows
    report["path_summary"] = {
        "steps": len(rows),
        "completed": bool(rows and rows[-1]["dz_m"] >= args.max_z - 1e-9 and rows[-1]["pos_err_m"] < 2e-3),
        "final_pos_err_m": rows[-1]["pos_err_m"],
        "final_rot_err_rad": rows[-1]["rot_err_rad"],
        "min_sigma_min": min(r["sigma_min"] for r in rows),
        "max_cond": max(r["cond"] for r in rows),
        "min_slack_rad": min(r["slack_rad"] for r in rows),
        "max_dls_step_rad": max(r["max_dls_step_rad"] for r in rows),
        "min_hull_mm": worst_hull["hull_min_mm"],
        "min_hull_pair": worst_hull["hull_pair"],
        "min_hull_dz": worst_hull["dz_m"],
        "contact_steps": sum(1 for r in rows if r["contacts"]),
        "final_tcp": tk.fk(np.asarray(rows[-1]["q"]))[:3, 3].tolist(),
    }
    print(
        f"path: completed={report['path_summary']['completed']} "
        f"hull min {worst_hull['hull_min_mm']:.1f} mm at {worst_hull['dz_m']:.2f} "
        f"sigma_min {report['path_summary']['min_sigma_min']:.3f} "
        f"cond<={report['path_summary']['max_cond']:.1f}"
    )

    # -- 2. fine sweep around the decision range -----------------------------------
    fine_rows = []
    dz = args.fine_from
    while dz <= args.fine_to + 1e-9:
        idx = int(round(dz / (args.max_z / len(rows)))) - 1
        if 0 <= idx < len(rows):
            fine = fine_reference(np.asarray(rows[idx]["q"]), pairs=(("Link3", "Link5"),))
            clean = [(v["clearance_mm"], k) for k, v in fine.items() if not v["intersects"]]
            fine_min = min(clean)[0] if clean else 0.0
            fine_pair = min(clean)[1] if clean else next(k for k, v in fine.items() if v["intersects"])
            fine_rows.append({"dz_m": round(dz, 3), "fine_min_mm": fine_min, "fine_min_pair": fine_pair,
                              "intersects": any(v["intersects"] for v in fine.values()), "pairs": fine})
            print(f"  fine dz={dz:.2f} min {fine_min:.2f} mm {fine_pair} "
                  f"intersects={fine_rows[-1]['intersects']}", flush=True)
        dz = round(dz + args.fine_step, 3)
    # Always include the requested +0.80 m, even if it is outside the sweep range.
    if not any(abs(r["dz_m"] - 0.80) < 1e-9 for r in fine_rows):
        idx = len(rows) - 1
        fine = fine_reference(np.asarray(rows[idx]["q"]), pairs=(("Link3", "Link5"),))
        item = next(iter(fine.values()))
        fine_rows.append({"dz_m": 0.80, "fine_min_mm": item["clearance_mm"], "fine_min_pair": "Link3-Link5",
                          "intersects": item["intersects"], "pairs": fine})
    clean = [r for r in fine_rows if not r["intersects"]]
    margin = [r for r in clean if r["fine_min_mm"] >= MARGIN_MM]
    report["fine_sweep"] = fine_rows
    report["safe_height"] = {
        "last_with_15mm_m": max((r["dz_m"] for r in margin), default=None),
        "last_collision_free_m": max((r["dz_m"] for r in clean), default=None),
        "first_collision_m": min((r["dz_m"] for r in fine_rows if r["intersects"]), default=None),
        "requested_0_80_m_safe": bool(any(abs(r["dz_m"] - 0.80) < 1e-9 and r["fine_min_mm"] >= MARGIN_MM for r in clean)),
    }

    # -- 3. IK branches at +0.80 --------------------------------------------------
    target = P0 + np.array([0.0, 0.0, 0.80])
    rng = np.random.default_rng(0)
    clusters = {}
    for _ in range(args.branches):
        seed = rng.uniform(tk.LIMITS[:, 0], tk.LIMITS[:, 1])
        ep, er, q = tk.ik(target, R0, seed, iters=300, lam=0.03, step_cap=0.2)
        if ep < 1e-4 and er < 1e-4:
            clusters.setdefault(tuple(np.round(q / 0.08).astype(int)), q)
    branch_rows = []
    for q in clusters.values():
        hull, _ = hull_scan(q)
        fine = fine_reference(q)
        clean_b = [(v["clearance_mm"], k) for k, v in fine.items() if not v["intersects"]]
        branch_rows.append({
            "q": q.tolist(),
            "slack_rad": float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q))),
            "hull_min_mm": round(hull[0][0] * 1000.0, 2),
            "hull_pair": [hull[0][1], hull[0][2]],
            "fine_min_mm": min(clean_b)[0] if clean_b else 0.0,
            "fine_min_pair": min(clean_b)[1] if clean_b else None,
            "fine_intersects": any(v["intersects"] for v in fine.values()),
        })
    report["branches_at_080"] = {"count": len(branch_rows), "rows": branch_rows}

    # -- 4. D455 optical axis vs pitch (diagnostic only) ---------------------------
    report["d455_axis"] = {}
    for pitch in (-30, 0, 10, 15, 20, 30, 45, 60):
        axis, depression = d455_axis(pitch)
        report["d455_axis"][f"{pitch:+d}"] = {
            "axis_b": [float(v) for v in axis],
            "depression_deg": float(depression),
        }

    (OUT / "new_default_reach.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["safe_height"], indent=1))
    print(f"branches at +0.80: {len(branch_rows)}")
    for row in branch_rows:
        print(f"  slack {row['slack_rad']:.3f} hull {row['hull_min_mm']:.1f} "
              f"fine {row['fine_min_mm']:.1f} intersects={row['fine_intersects']} q={np.round(row['q'], 2)}")
    print(f"wrote {OUT / 'new_default_reach.json'}")


if __name__ == "__main__":
    main()
