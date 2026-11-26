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

"""Stage 4.14, task A: can the tool be raised +0.80 m from its default pose?

The training box tops out at ``pos_z = +0.40`` (``TARGET_BOX_410``). This script answers the
question the config change depends on, without a policy:

1. **continuous IK path** from the default posture to ``+0.80 m`` with X/Y and the tool
   attitude held, 1 cm at a time. Per-step position/orientation residual, the Jacobian's
   smallest singular value and condition number, the closest joint-limit slack and the
   largest DLS step -- a branch jump would show up as one large step.
2. **MuJoCo collision along that path.** The current model is the imported mesh model, so
   ``mj_geomDistance`` sees the *convex hull* of every STL. Every pair that a moving part
   (arm link, gripper base, D455) can hit (chassis, lidar box, D435, box_link) plus the
   non-adjacent arm pairs is measured; the minimum and its pair are recorded per step.
3. **fine-geometry reference.** The convex hull over-fills a link that bends (Link3/Link5),
   so the near pairs are re-queried on the original triangles with
   ``reference_geometry.MeshRef``. Both numbers are reported; a negative hull distance with
   a positive fine distance is a hull artefact, not a contact.
4. **the proposed high box**, sampled: fraction of targets that a continuous path reaches
   from the default posture, and the clearance distribution over the ones it does reach.
5. **the maximum continuous height**, so an unreachable request has a measured ceiling.

Nothing here is a training signal: IK is used as a measuring instrument only.

Run:
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_high_reach_080.py --out outputs/stage414_high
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

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage414_high")
ap.add_argument("--step", type=float, default=0.01, help="path increment, m")
ap.add_argument("--max-z", type=float, default=1.05, help="probe the ceiling up to this offset")
ap.add_argument("--samples", type=int, default=160, help="random targets from the high box")
ap.add_argument("--fine-configs", type=int, default=5, help="configs re-queried on the fine mesh")
ap.add_argument("--fine-only", action="store_true", help="recompute only the fine-mesh section of an existing JSON")
args = ap.parse_args()

OUT = ROOT / args.out
OUT.mkdir(parents=True, exist_ok=True)

P0, R0 = tk.P_NEUTRAL, tk.R_NEUTRAL
FINE_PAIRS = (("Link2", "Link4"), ("Link3", "Link5"), ("Link4", "Link6"), ("Link3", "Link6"), ("Link2", "Link5"))


# ---------------------------------------------------------------------------------------
# MuJoCo model and pair list
# ---------------------------------------------------------------------------------------
import mujoco  # noqa: E402

MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco" / "robots" / "ranger_cr10" / "scene.xml"))
DATA = mujoco.MjData(MODEL)
GEOM = lambda name: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_GEOM, name)  # noqa: E731
MOVING = (
    "cr10_Link1_col",
    "cr10_Link2_col",
    "cr10_Link3_col",
    "cr10_Link4_col",
    "cr10_Link5_col",
    "cr10_Link6_col",
    "gripper_base_link_col0",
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


def _pair_list():
    pairs = []
    for a in MOVING:
        for b in STATIC:
            if (a, b) in ADJACENT:
                continue
            pairs.append((GEOM(a), GEOM(b), a, b))
    for i, a in enumerate(MOVING[:6]):
        for b in MOVING[i + 1 : 6]:
            if (a, b) in ADJACENT or (b, a) in ADJACENT:
                continue
            pairs.append((GEOM(a), GEOM(b), a, b))
    for a in MOVING[6:]:
        for b in MOVING[:6]:
            if {a, b} == {"gripper_base_link_col0", "cr10_Link6_col"}:
                continue
            pairs.append((GEOM(a), GEOM(b), a, b))
    return pairs


PAIRS = _pair_list()
_FROMTO = np.zeros(6)


def set_config(q):
    """Put the arm at ``q`` with the chassis at its home keyframe."""
    mujoco.mj_resetDataKeyframe(MODEL, DATA, MODEL.key("home").id)
    for i, value in enumerate(q, 1):
        joint = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        DATA.qpos[MODEL.jnt_qposadr[joint]] = value
    mujoco.mj_forward(MODEL, DATA)


def min_clearance(q):
    """Smallest convex-hull distance over the relevant pairs, and the pair that owns it."""
    set_config(q)
    worst = (1e9, None, None)
    for ga, gb, na, nb in PAIRS:
        value = mujoco.mj_geomDistance(MODEL, DATA, ga, gb, 0.30, _FROMTO)
        if value < worst[0]:
            worst = (float(value), na, nb)
    return worst


def contacts(q):
    set_config(q)
    out = []
    for c in range(DATA.ncon):
        ga, gb = DATA.contact[c].geom1, DATA.contact[c].geom2
        na = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, ga) or "?"
        nb = mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_GEOM, gb) or "?"
        if na in MOVING or nb in MOVING:
            out.append([na, nb, float(DATA.contact[c].dist)])
    return out


# ---------------------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------------------
def walk_to(x, y, z, R, q_start=None, steps=None):
    """Continuation from the default posture along a straight line to the offset target."""
    target = P0 + np.array([x, y, z], dtype=float)
    if steps is None:
        steps = max(8, int(np.ceil(np.linalg.norm(target - P0) / 0.02)))
    q = tk.DEFAULT_Q.copy() if q_start is None else np.asarray(q_start, float).copy()
    for k in range(1, steps + 1):
        q, ep, er, _max_dq, _cond = tk.local_ik(
            q, P0 + (k / steps) * (target - P0), R, steps=12, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6
        )
    return q, ep, er


def path_metrics(dz, R, step):
    """Walk +dz in ``step`` increments, keeping every per-step measurement."""
    q = tk.DEFAULT_Q.copy()
    rows = []
    for i in range(1, int(round(dz / step)) + 1):
        q, ep, er, max_dq, cond = tk.local_ik(
            q, P0 + np.array([0.0, 0.0, step * i]), R, steps=40, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6
        )
        sv = np.linalg.svd(tk.jacobian(q), compute_uv=False)
        slack = float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q)))
        clearance = min_clearance(q)
        contact_list = contacts(q)
        rows.append(
            {
                "dz_m": step * i,
                "pos_err_m": float(ep),
                "rot_err_rad": float(er),
                "sigma_min": float(sv[-1]),
                "cond": float(cond),
                "max_dls_step": float(max_dq),
                "joint_slack_rad": slack,
                "min_clearance_mm": clearance[0] * 1000.0,
                "min_pair": [clearance[1], clearance[2]],
                "contacts": contact_list,
                "q": q.tolist(),
                "tcp": tk.fk(q)[:3, 3].tolist(),
            }
        )
        if ep > 2e-3 or er > 2e-3:
            break
    return rows


# ---------------------------------------------------------------------------------------
# Fine-geometry reference
# ---------------------------------------------------------------------------------------
def fine_reference(q):
    """Triangle-mesh clearance for the arm pairs that the hull reports as close."""
    import trimesh
    from reference_geometry import MeshRef

    mesh_dir = ROOT / "rangerboxcr10lidar_description/meshes/cr10_meshes"
    refs = {}
    for name in ("Link2", "Link3", "Link4", "Link5", "Link6"):
        mesh = trimesh.load(str(mesh_dir / f"{name}.STL"), force="mesh", process=False)
        refs[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
    body = {n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, f"cr10_{n}") for n in refs}
    set_config(q)
    out = {}
    for a, b in FINE_PAIRS:
        Ra = DATA.xmat[body[a]].reshape(3, 3)
        Rb = DATA.xmat[body[b]].reshape(3, 3)
        rot = Ra.T @ Rb
        trans = Ra.T @ (DATA.xpos[body[b]] - DATA.xpos[body[a]])
        result = refs[a].closest_to_in_frame(refs[b], rot, trans, max_clearance=0.12)
        out[f"{a}-{b}"] = {
            "clearance_mm": round(float(result.clearance) * 1000.0, 2),
            "intersects": bool(result.intersects),
            "status": result.status,
        }
    return out


# ---------------------------------------------------------------------------------------
# Box sampling
# ---------------------------------------------------------------------------------------
def sample_box(n, seed=5):
    box = ws.HIGH_BOX_410
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x = rng.uniform(*box["pos_x"])
        y = rng.uniform(*box["pos_y"])
        z = rng.uniform(*box["pos_z"])
        rpy = np.array([rng.uniform(*box[axis]) for axis in ws.RPY_AXES])
        R = tk.euler_R(rpy) @ R0
        q, ep, er = walk_to(x, y, z, R)
        ok = ep < 2e-3 and er < 2e-3
        row = {
            "offset": [float(x), float(y), float(z)],
            "rpy_deg": [float(math.degrees(v)) for v in rpy],
            "reachable": bool(ok),
            "pos_err_m": float(ep),
            "rot_err_rad": float(er),
        }
        if ok:
            clearance = min_clearance(q)
            row["min_clearance_mm"] = clearance[0] * 1000.0
            row["min_pair"] = [clearance[1], clearance[2]]
            row["q"] = q.tolist()
        rows.append(row)
    return rows


def summarize_box(rows):
    ok = [r for r in rows if r["reachable"]]
    clear = np.array([r["min_clearance_mm"] for r in ok])
    high = [r for r in ok if r["offset"][2] >= 0.40]
    high_clear = np.array([r["min_clearance_mm"] for r in high])
    unreached = [r for r in rows if not r["reachable"]]
    summary = {
        "samples": len(rows),
        "reachable": len(ok),
        "reachable_fraction": len(ok) / max(len(rows), 1),
        "reachable_at_z_ge_040": len(high),
        "samples_at_z_ge_040": sum(1 for r in rows if r["offset"][2] >= 0.40),
        "clearance_mm": {
            "min": float(clear.min()) if len(clear) else None,
            "p05": float(np.percentile(clear, 5)) if len(clear) else None,
            "median": float(np.median(clear)) if len(clear) else None,
            "penetrations": int((clear < 0).sum()),
            "under_5mm": int((clear < 5.0).sum()),
        },
        "clearance_at_z_ge_040_mm": {
            "min": float(high_clear.min()) if len(high_clear) else None,
            "p05": float(np.percentile(high_clear, 5)) if len(high_clear) else None,
            "median": float(np.median(high_clear)) if len(high_clear) else None,
        },
        "worst": min(ok, key=lambda r: r["min_clearance_mm"]) if ok else None,
        "unreachable_offset_means": {
            axis: float(np.mean([r["offset"][axis] for r in unreached])) if unreached else None for axis in range(3)
        },
        "unreachable_rpy_means_deg": {
            axis: float(np.mean([r["rpy_deg"][axis] for r in unreached])) if unreached else None for axis in range(3)
        },
    }
    return summary


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------
def _fine_configs(rows):
    configs = [("default", tk.DEFAULT_Q.copy())]
    for dz in (0.40, 0.60, 0.80):
        idx = int(round(dz / args.step)) - 1
        if idx < len(rows):
            configs.append((f"+{dz:.2f}", np.asarray(rows[idx]["q"])))
    for rpy, label in (
        ((0.0, 0.0, math.radians(15.0)), "yaw+15@0.80"),
        ((0.0, 0.0, math.radians(-15.0)), "yaw-15@0.80"),
    ):
        R = tk.euler_R(rpy) @ R0
        q, ep, er = walk_to(0.0, -0.20, 0.80, R)
        if ep < 2e-3 and er < 2e-3:
            configs.append((label, q))
    return configs


def main():
    if args.fine_only:
        path = OUT / "high_reach_080.json"
        result = json.loads(path.read_text())
        rows = result["path_to_080"]
        result["fine_reference"] = {
            label: fine_reference(q) for label, q in _fine_configs(rows)[: args.fine_configs + 2]
        }
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps(result["fine_reference"], indent=1))
        print(f"updated {path}")
        return

    result = {
        "question": "Is TCP +0.80 m (offset from the default TCP, X/Y and attitude held) "
                    "kinematically reachable with a collision-free continuous path?",
        "default_tcp": P0.tolist(),
        "default_rpy_deg": [float(math.degrees(v)) for v in tk.R_to_rpy(R0)],
        "thresholds": {"pos_err_m": 2e-3, "rot_err_rad": 2e-3, "path_step_m": args.step},
    }

    print("1. continuous IK path, default X/Y and attitude, 0 -> +0.80 m")
    rows = path_metrics(0.80, R0, args.step)
    result["path_to_080"] = rows
    worst_clear = min(rows, key=lambda r: r["min_clearance_mm"])
    result["path_summary"] = {
        "steps": len(rows),
        "completed": bool(rows and rows[-1]["dz_m"] >= 0.799 and rows[-1]["pos_err_m"] < 2e-3),
        "final_pos_err_m": rows[-1]["pos_err_m"] if rows else None,
        "final_rot_err_rad": rows[-1]["rot_err_rad"] if rows else None,
        "min_joint_slack_rad": min(r["joint_slack_rad"] for r in rows) if rows else None,
        "min_sigma_min": min(r["sigma_min"] for r in rows) if rows else None,
        "max_cond": max(r["cond"] for r in rows) if rows else None,
        "max_dls_step": max(r["max_dls_step"] for r in rows) if rows else None,
        "min_clearance_mm": worst_clear["min_clearance_mm"],
        "min_clearance_pair": worst_clear["min_pair"],
        "min_clearance_dz": worst_clear["dz_m"],
        "contact_steps": sum(1 for r in rows if r["contacts"]),
        "final_tcp": rows[-1]["tcp"] if rows else None,
    }
    print(
        f"   completed={result['path_summary']['completed']} "
        f"min_clearance={result['path_summary']['min_clearance_mm']:.1f} mm "
        f"({result['path_summary']['min_clearance_pair']} at dz={result['path_summary']['min_clearance_dz']:.2f}) "
        f"min_sigma={result['path_summary']['min_sigma_min']:.3f} "
        f"cond<={result['path_summary']['max_cond']:.1f}"
    )

    print("2. maximum continuous height with the same X/Y and attitude")
    max_rows = path_metrics(args.max_z, R0, args.step)
    last_ok = [r for r in max_rows if r["pos_err_m"] < 2e-3 and r["rot_err_rad"] < 2e-3]
    result["max_continuous_z_m"] = last_ok[-1]["dz_m"] if last_ok else None
    result["max_continuous_stop_reason"] = (
        None
        if len(max_rows) == len(last_ok)
        else max_rows[len(last_ok)]["pos_err_m"]
        if len(last_ok) < len(max_rows)
        else None
    )
    print(f"   max={result['max_continuous_z_m']:.2f} m")

    print("3. fine mesh reference on the near pairs")
    configs = _fine_configs(rows)
    result["fine_reference"] = {}
    for label, q in configs[: args.fine_configs + 2]:
        result["fine_reference"][label] = fine_reference(q)
        print(f"   {label}: {result['fine_reference'][label]}")

    print(f"4. sampling the proposed high box ({args.samples} targets)")
    rows_box = sample_box(args.samples)
    result["high_box"] = {
        "box": {k: list(v) for k, v in ws.HIGH_BOX_410.items()},
        "summary": summarize_box(rows_box),
    }
    s = result["high_box"]["summary"]
    print(
        f"   reachable {s['reachable']}/{s['samples']} ({s['reachable_fraction'] * 100:.1f}%), "
        f"clearance min/p05/median {s['clearance_mm']['min']:.1f}/{s['clearance_mm']['p05']:.1f}/"
        f"{s['clearance_mm']['median']:.1f} mm, penetrations {s['clearance_mm']['penetrations']}"
    )

    (OUT / "high_reach_080.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {OUT / 'high_reach_080.json'}")


if __name__ == "__main__":
    main()
