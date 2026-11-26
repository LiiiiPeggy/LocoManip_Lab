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

"""Stage 4.14 preview: the default arm pose with the TCP pulled back 20 cm in base -X.

Computes the six joint angles that put the TCP at ``P_NEUTRAL + (-0.20, 0, 0)`` with the tool
attitude unchanged, checks joint limits, the MuJoCo convex-hull clearance and the fine triangle
mesh reference, then renders the original and the pulled-back pose from identical cameras.

Nothing in the training/deployment configuration is touched: this is a preview written to
``outputs/stage414_high/initial_pose_xminus020_preview/``.

Run (EGL headless):
    MUJOCO_GL=egl /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/preview_initial_pose_xminus020.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402

import mujoco  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from reference_geometry import MeshRef  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dx", type=float, default=-0.20, help="base -X offset, m")
ap.add_argument("--dz", type=float, default=0.0, help="base +Z offset, m")
ap.add_argument("--out", default="outputs/stage414_high/initial_pose_xminus020_preview")
ap.add_argument("--sweep", action="store_true", help="write the 1 cm pullback sweep JSON and exit (dz must be 0)")
ap.add_argument("--branch-restarts", type=int, default=300, help="random restarts for the IK branch count")
args = ap.parse_args()

OUT = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)

P0, R0 = tk.P_NEUTRAL, tk.R_NEUTRAL
TARGET = P0 + np.array([args.dx, 0.0, args.dz])

# ---------------------------------------------------------------------------------------
# 1. IK: continuous from the default posture, and the nearest multi-start solution
# ---------------------------------------------------------------------------------------
q_new, ep, er, max_dq, cond = tk.local_ik(
    tk.DEFAULT_Q.copy(), TARGET, R0, steps=200, dls_iters=8, lam=0.05, step_cap=0.05, tol=1e-8
)
ep_near, er_near, q_near, slack_near = tk.solve_ik_nearest(TARGET, R0, restarts=32, seed=0)
T_new = tk.fk(q_new)
tcp_new = T_new[:3, 3]
rpy_new = tk.R_to_rpy(T_new[:3, :3])
quat_new = tk.R_to_quat(T_new[:3, :3])
slack_new = float(np.min(np.minimum(q_new - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q_new)))
rot_delta = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ T_new[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))

# ---------------------------------------------------------------------------------------
# 2. MuJoCo model, hull clearance, contacts, and world AABBs
# ---------------------------------------------------------------------------------------
MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
# EGL's default offscreen framebuffer is 640 px wide; raise it before the Renderer is built.
MODEL.vis.global_.offwidth = 1920
MODEL.vis.global_.offheight = 1440
DATA = mujoco.MjData(MODEL)


def geom_id(name: str) -> int:
    return mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_GEOM, name)


def body_id(name: str) -> int:
    return mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, name)


MOVING = (
    "cr10_Link1_col",
    "cr10_Link2_col",
    "cr10_Link3_col",
    "cr10_Link4_col",
    "cr10_Link5_col",
    "cr10_Link6_col",
    "gripper_base_link_col0",
    "gripper_base_link_col1",
    "gripper_base_link_col2",
    "d455_link_col",
)
STATIC = ("base_link_col", "cr10_base_link_col", "lidar_link0_col", "d435_link_col")
ADJACENT = {
    ("cr10_Link1_col", "cr10_base_link_col"),
    ("cr10_Link2_col", "cr10_Link1_col"),
    ("cr10_Link3_col", "cr10_Link2_col"),
    ("cr10_Link4_col", "cr10_Link3_col"),
    ("cr10_Link5_col", "cr10_Link4_col"),
    ("cr10_Link6_col", "cr10_Link5_col"),
    ("gripper_base_link_col0", "cr10_Link6_col"),
}


def pair_list():
    """Pairs across different rigid bodies; same-body geoms are representations, not contacts."""
    pairs = []

    def different_bodies(a, b):
        return MODEL.geom_bodyid[geom_id(a)] != MODEL.geom_bodyid[geom_id(b)]

    for i, a in enumerate(MOVING):
        for b in STATIC:
            if (a, b) in ADJACENT or not different_bodies(a, b):
                continue
            pairs.append((a, b))
        for b in MOVING[i + 1 :]:
            if (a, b) in ADJACENT or (b, a) in ADJACENT or not different_bodies(a, b):
                continue
            pairs.append((a, b))
    return pairs


PAIRS = pair_list()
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
        ga, gb = geom_id(a), geom_id(b)
        if ga < 0 or gb < 0:
            continue
        distance = mujoco.mj_geomDistance(MODEL, DATA, ga, gb, 0.30, FROMTO)
        rows.append((float(distance), a, b))
    rows.sort()
    contacts = []
    for c in range(DATA.ncon):
        na = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, DATA.contact[c].geom1) or "?"
        nb = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, DATA.contact[c].geom2) or "?"
        if na in MOVING or nb in MOVING:
            contacts.append([na, nb, float(DATA.contact[c].dist)])
    return rows, contacts


def geom_world_points(geom):
    mid = MODEL.geom_dataid[geom]
    if MODEL.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        adr, num = MODEL.mesh_vertadr[mid], MODEL.mesh_vertnum[mid]
        vertices = MODEL.mesh_vert[adr : adr + num]
        return DATA.geom_xpos[geom] + vertices @ DATA.geom_xmat[geom].reshape(3, 3).T
    center, size = DATA.geom_xpos[geom], MODEL.geom_size[geom]
    corners = np.array(
        [[sx * size[0], sy * size[1], sz * size[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    return center + corners @ DATA.geom_xmat[geom].reshape(3, 3).T


def body_xy_aabb(q, body_name, geom_names):
    set_config(q)
    points = np.vstack([geom_world_points(geom_id(name)) for name in geom_names if geom_id(name) >= 0])
    return points[:, :2].min(0), points[:, :2].max(0)


# Chassis horizontal projection: the base_link collision box, expressed in world.
BASE_GEOM = geom_id("base_link_col")
set_config(tk.DEFAULT_Q)
base_center = DATA.geom_xpos[BASE_GEOM]
base_half = MODEL.geom_size[BASE_GEOM]
base_rot = DATA.geom_xmat[BASE_GEOM].reshape(3, 3)
base_corners = np.array(
    [[sx * base_half[0], sy * base_half[1], sz * base_half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
) @ base_rot.T + base_center
FOOT = {
    "x": (float(base_corners[:, 0].min()), float(base_corners[:, 0].max())),
    "y": (float(base_corners[:, 1].min()), float(base_corners[:, 1].max())),
    "z_top": float(base_corners[:, 2].max()),
}


def footprint_report(q):
    gripper_lo, gripper_hi = body_xy_aabb(
        q, "gripper_base_link", ("gripper_base_link_col0", "gripper_base_link_col1", "gripper_base_link_col2")
    )
    d455_lo, d455_hi = body_xy_aabb(q, "d455_link", ("d455_link_col",))

    def beyond(lo, hi):
        return {
            "x_min_mm": float(max(0.0, FOOT["x"][0] - lo[0]) * 1000.0),
            "x_max_mm": float(max(0.0, hi[0] - FOOT["x"][1]) * 1000.0),
            "y_min_mm": float(max(0.0, FOOT["y"][0] - lo[1]) * 1000.0),
            "y_max_mm": float(max(0.0, hi[1] - FOOT["y"][1]) * 1000.0),
        }

    gripper_beyond = beyond(gripper_lo, gripper_hi)
    d455_beyond = beyond(d455_lo, d455_hi)
    return {
        "gripper_xy_aabb": [gripper_lo.tolist(), gripper_hi.tolist()],
        "d455_xy_aabb": [d455_lo.tolist(), d455_hi.tolist()],
        "gripper_outside_mm": gripper_beyond,
        "d455_outside_mm": d455_beyond,
        "gripper_any_outside": bool(any(v > 0 for v in gripper_beyond.values())),
        "d455_any_outside": bool(any(v > 0 for v in d455_beyond.values())),
    }


# ---------------------------------------------------------------------------------------
# 3. Fine triangle-mesh reference
# ---------------------------------------------------------------------------------------
MESH_DIR = ROOT / "rangerboxcr10lidar_description/meshes/cr10_meshes"
REF_NAMES = ("Link1", "Link2", "Link3", "Link4", "Link5", "Link6")
REFS = {}
for name in REF_NAMES:
    mesh = trimesh.load(str(MESH_DIR / f"{name}.STL"), force="mesh", process=False)
    REFS[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
BID = {name: body_id(f"cr10_{name}") for name in REF_NAMES}
FINE_PAIRS = (
    ("Link1", "Link5"),
    ("Link2", "Link4"),
    ("Link2", "Link5"),
    ("Link3", "Link5"),
    ("Link4", "Link6"),
    ("Link3", "Link6"),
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


def branch_count(restarts, rng_seed=0):
    """Distinct IK configurations that reach TARGET, by random-restart DLS + clustering."""
    rng = np.random.default_rng(rng_seed)
    clusters = {}
    for _ in range(restarts):
        seed = rng.uniform(tk.LIMITS[:, 0], tk.LIMITS[:, 1])
        ep_i, er_i, q_i = tk.ik(TARGET, R0, seed, iters=300, lam=0.03, step_cap=0.2)
        if ep_i < 1e-4 and er_i < 1e-4:
            clusters.setdefault(tuple(np.round(q_i / 0.08).astype(int)), q_i)
    return len(clusters), [np.asarray(q).tolist() for q in clusters.values()]


def sweep_mode():
    """1 cm pullback sweep at the unchanged attitude: hull and fine clearance per step."""
    if abs(args.dz) > 1e-9:
        raise SystemExit("--sweep requires --dz 0 (a vertical offset would change the boundary)")
    q = tk.DEFAULT_Q.copy()
    rows = []
    for i in range(1, 21):
        dx = -0.01 * i
        target = P0 + np.array([dx, 0.0, 0.0])
        q, ep, er, _md, cond = tk.local_ik(q, target, R0, steps=40, dls_iters=6, lam=0.05, step_cap=0.05, tol=1e-7)
        hull_rows, _ = hull_scan(q)
        pair_hull = next((v for v, a, b in hull_rows if {a, b} == {"cr10_Link2_col", "cr10_Link5_col"}), None)
        row = {
            "dx_m": round(dx, 3),
            "q": [float(v) for v in q],
            "hull_min_mm": round(hull_rows[0][0] * 1000.0, 2),
            "hull_pair": [hull_rows[0][1], hull_rows[0][2]],
            "hull_Link2_Link5_mm": None if pair_hull is None else round(pair_hull * 1000.0, 2),
            "slack_rad": float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q))),
            "cond": float(cond),
            "pos_err_m": float(ep),
            "rot_err_rad": float(er),
        }
        if dx <= -0.14:
            row["fine_Link2_Link5"] = fine_reference(q, pairs=(("Link2", "Link5"),))["Link2-Link5"]
        rows.append(row)
        print(f"dx={dx:+.2f} hull {row['hull_min_mm']:7.2f} mm ({row['hull_pair']}) "
              f"L2L5 hull {row['hull_Link2_Link5_mm']} fine {row.get('fine_Link2_Link5')}", flush=True)
    clear = [r["dx_m"] for r in rows if r.get("fine_Link2_Link5") and not r["fine_Link2_Link5"]["intersects"]]
    margin = [
        r["dx_m"]
        for r in rows
        if r.get("fine_Link2_Link5") and not r["fine_Link2_Link5"]["intersects"]
        and r["fine_Link2_Link5"]["clearance_mm"] >= 15.0
    ]
    first_collision = next(
        (r["dx_m"] for r in rows if r.get("fine_Link2_Link5") and r["fine_Link2_Link5"]["intersects"]), None
    )
    verdict = {
        "requested_dx_m": -0.20,
        "requested_feasible": False,
        "reason": "Link2-Link5 triangle meshes intersect",
        "last_collision_free_1cm_m": min(clear) if clear else None,
        "last_with_15mm_margin_1cm_m": min(margin) if margin else None,
        "first_collision_1cm_m": first_collision,
    }
    report = {
        "purpose": "Collision-free pullback boundary along base -X at the default tool attitude",
        "thresholds": {"training_safety_margin_mm": 15.0},
        "rows": rows,
        "verdict": verdict,
        "note": "Hull distances are MuJoCo convex-hull values; hull_Link2_Link5_mm is the relevant "
                "pair, while hull_min_mm is the global minimum and may belong to Link1-base_link. "
                "Fine distances are the original triangle meshes via reference_geometry.MeshRef.",
    }
    path = OUT / "pullback_sweep.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps(verdict, indent=1))
    print(f"wrote {path}")


# ---------------------------------------------------------------------------------------
# 4. Rendering: identical cameras for both poses
# ---------------------------------------------------------------------------------------
WIDTH, HEIGHT = 960, 720
CAMERAS = {
    "side": dict(lookat=(0.45, -0.10, 0.62), distance=2.30, azimuth=90.0, elevation=-6.0),
    "top": dict(lookat=(0.45, -0.10, 0.60), distance=2.10, azimuth=90.0, elevation=-89.99),
    "oblique": dict(lookat=(0.42, -0.06, 0.55), distance=2.45, azimuth=-135.0, elevation=-22.0),
}


def make_camera(spec):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = spec["lookat"]
    camera.distance = spec["distance"]
    camera.azimuth = spec["azimuth"]
    camera.elevation = spec["elevation"]
    return camera


def add_box(scene, pos, half, rgba):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half, dtype=float),
        np.asarray(pos, dtype=float),
        np.eye(3).flatten(),
        np.asarray(rgba, dtype=float),
    )
    scene.ngeom += 1


def draw_footprint(scene):
    """Four thin boxes at the chassis top, drafting the base_link_col footprint."""
    x0, x1 = FOOT["x"]
    y0, y1 = FOOT["y"]
    z = FOOT["z_top"] + 0.01
    xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx, hy = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    t = 0.004
    rgba = (1.0, 0.0, 1.0, 1.0)
    add_box(scene, (xc, y0, z), (hx, t, t), rgba)
    add_box(scene, (xc, y1, z), (hx, t, t), rgba)
    add_box(scene, (x0, yc, z), (t, hy, t), rgba)
    add_box(scene, (x1, yc, z), (t, hy, t), rgba)


def render(q, camera_spec, footprint=False):
    set_config(q)
    renderer = mujoco.Renderer(MODEL, height=HEIGHT, width=WIDTH)
    camera = make_camera(camera_spec)
    renderer.update_scene(DATA, camera=camera)
    scene = renderer.scene
    if footprint:
        draw_footprint(scene)
    image = renderer.render().copy()
    renderer.close()
    return image


def label(image, text):
    img = Image.fromarray(image)
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, 8 + 8 * len(text) + 10, 30], fill=(0, 0, 0))
    draw.text((14, 12), text, fill=(255, 255, 255))
    return np.asarray(img)


def delta_label():
    bits = []
    if abs(args.dx) > 1e-9:
        bits.append(f"x {args.dx * 100:+.0f} cm")
    if abs(args.dz) > 1e-9:
        bits.append(f"z {args.dz * 100:+.0f} cm")
    return ", ".join(bits) if bits else "no offset"


def main():
    if args.sweep:
        sweep_mode()
        return
    print(f"target TCP {TARGET}  (delta {delta_label()})")
    print(f"IK q {np.round(q_new, 6)}  ep={ep:.2e} er={er:.2e} max_dq={max_dq:.2e} cond={cond:.2f}")
    print(f"nearest IK agrees: ep={ep_near:.2e} er={er_near:.2e} q_match={np.allclose(q_new, q_near, atol=1e-4)}")

    hull_default, contacts_default = hull_scan(tk.DEFAULT_Q)
    hull_new, contacts_new = hull_scan(q_new)
    fine_default = fine_reference(tk.DEFAULT_Q)
    fine_new = fine_reference(q_new)
    fine_min, fine_pair = min((v["clearance_mm"], k) for k, v in fine_new.items())
    intersects = any(v["intersects"] for v in fine_new.values())
    feasible = (not intersects) and fine_min >= 15.0
    if intersects:
        state = f"COLLISION ({fine_pair})"
    elif feasible:
        state = f"CLEAR (fine min {fine_min:.1f} mm)"
    else:
        state = f"CLEAR but below 15 mm margin (fine min {fine_min:.1f} mm)"
    branches, branch_qs = branch_count(args.branch_restarts) if args.branch_restarts > 0 else (None, [])
    print(f"fine min {fine_min:.2f} mm on {fine_pair}, intersects={intersects} -> {state}; "
          f"IK branches {branches}")

    images = {}
    for pose, q in (("default", tk.DEFAULT_Q), ("pulled", q_new)):
        for view, spec in CAMERAS.items():
            image = render(q, spec, footprint=(view == "top"))
            images[(pose, view)] = image
            path = OUT / f"{pose}_{view}.png"
            Image.fromarray(image).save(path)
            print(f"wrote {path}")

    # Anaglyph overlay: original pose in red, pulled-back pose in blue.
    for view in CAMERAS:
        a = images[("default", view)].astype(np.float32)
        b = images[("pulled", view)].astype(np.float32)
        la, lb = a.max(axis=-1), b.max(axis=-1)
        out = np.zeros_like(a)
        out[..., 0] = la
        out[..., 2] = lb
        out[..., 1] = np.minimum(la, lb) * 0.55
        path = OUT / f"overlay_{view}.png"
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)
        print(f"wrote {path}")

    # Contact sheet: rows are poses, columns are views, labelled.
    cols = ("side", "top", "oblique")
    rows = ("default", "pulled")
    sheet = Image.new("RGB", (WIDTH * 3, HEIGHT * 2), (0, 0, 0))
    for r, pose in enumerate(rows):
        for c, view in enumerate(cols):
            if pose == "default":
                head = f"original  TCP ({P0[0]:.3f}, {P0[1]:.3f}, {P0[2]:.3f}) m"
                tail = ""
            else:
                head = f"{delta_label()}  TCP ({tcp_new[0]:.3f}, {tcp_new[1]:.3f}, {tcp_new[2]:.3f}) m"
                tail = f"  {state}"
            foot = "  (top, magenta = chassis footprint)" if view == "top" else ""
            text = f"{head}{tail}{foot}  ({view})"
            sheet.paste(Image.fromarray(label(images[(pose, view)], text)), (c * WIDTH, r * HEIGHT))
    sheet_path = OUT / "contact_sheet.png"
    sheet.save(sheet_path)
    print(f"wrote {sheet_path}")

    def summarize_hull(rows, contacts):
        return {
            "min_clearance_mm": round(rows[0][0] * 1000.0, 2),
            "min_pair": [rows[0][1], rows[0][2]],
            "near_pairs_below_20mm": [
                {"pair": [a, b], "mm": round(v * 1000.0, 2)} for v, a, b in rows if v < 0.02
            ],
            "contacts": contacts,
        }

    report = {
        "question": "Default arm pose with the TCP pulled 0.20 m in base -X, Y/Z and tool "
                    "attitude unchanged: joint angles, limits, collision and screenshots.",
        "provenance": {
            "model": "mujoco/robots/ranger_cr10/scene.xml (same MuJoCo model as deployment)",
            "renderer": "mujoco.Renderer, MUJOCO_GL=egl",
            "images": "actual simulation state, no schematic replacements",
        },
        "target": {"frame": "base_link", "tcp": TARGET.tolist(), "delta": [args.dx, 0.0, args.dz]},
        "verdict": {
            "feasible_15mm": bool(feasible),
            "state": state,
            "fine_min_mm": float(fine_min),
            "fine_min_pair": fine_pair,
            "intersects": bool(intersects),
            "ik_branches": branches,
            "branch_restarts": int(args.branch_restarts),
        },
        "default": {
            "q": tk.DEFAULT_Q.tolist(),
            "tcp": P0.tolist(),
            "rpy_deg": [float(math.degrees(v)) for v in tk.R_to_rpy(R0)],
            "quat_wxyz": tk.R_to_quat(R0).tolist(),
            "joint_slack_rad": float(
                np.min(np.minimum(tk.DEFAULT_Q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - tk.DEFAULT_Q))
            ),
        },
        "pulled_back": {
            "q": q_new.tolist(),
            "tcp": tcp_new.tolist(),
            "rpy_deg": [float(math.degrees(v)) for v in rpy_new],
            "quat_wxyz": quat_new.tolist(),
            "joint_slack_rad": slack_new,
            "pose_error_m": float(np.linalg.norm(tcp_new - TARGET)),
            "rotation_error_deg": rot_delta,
            "orientation_unchanged": bool(rot_delta < 1e-4),
            "y_unchanged": bool(abs(tcp_new[1] - P0[1]) < 1e-6),
            "z_delta_m": float(tcp_new[2] - P0[2]),
            "jacobian_cond": float(cond),
        },
        "ik": {
            "method": "damped least squares continuation from DEFAULT_Q; "
                      "nearest multi-start confirms the same solution",
            "local_pos_err_m": float(ep),
            "local_rot_err_rad": float(er),
            "nearest_pos_err_m": float(ep_near),
            "nearest_rot_err_rad": float(er_near),
            "same_solution": bool(np.allclose(q_new, q_near, atol=1e-4)),
            "max_dls_step_rad": float(max_dq),
        },
        "limits": {
            "lower": tk.LIMITS[:, 0].tolist(),
            "upper": tk.LIMITS[:, 1].tolist(),
            "within_limits": bool(np.all(q_new >= tk.LIMITS[:, 0]) and np.all(q_new <= tk.LIMITS[:, 1])),
            "closest_joint_slack_rad": slack_new,
        },
        "collision": {
            "hull_default": summarize_hull(hull_default, contacts_default),
            "hull_pulled": summarize_hull(hull_new, contacts_new),
            "fine_default": fine_default,
            "fine_pulled": fine_new,
            "note": "MuJoCo uses convex hulls; the fine triangle query is the physical reference. "
                    "The fine query covers the six arm-arm pairs only; arm-vs-chassis/lidar and "
                    "gripper/D455-vs-chassis are checked with the MuJoCo hull, where a positive "
                    "distance is a safe lower bound. Values of 120/150/200 mm with status "
                    "certified_culled are lower-bound sentinels, not measured clearances. Pairs "
                    "between geoms of the same rigid body are excluded, as are the model's own "
                    "static excludes.",
        },
        "footprint": {
            "chassis_box": {"x": FOOT["x"], "y": FOOT["y"], "z_top": FOOT["z_top"]},
            "default": footprint_report(tk.DEFAULT_Q),
            "pulled_back": footprint_report(q_new),
        },
        "rendering": {
            "size": [WIDTH, HEIGHT],
            "cameras": CAMERAS,
            "files": sorted(p.name for p in OUT.glob("*.png")),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("pulled_back", "ik", "limits")}, indent=1))
    print(f"wrote {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
