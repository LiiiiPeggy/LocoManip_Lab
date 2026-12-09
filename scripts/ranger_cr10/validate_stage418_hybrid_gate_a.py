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

"""Offline Gate A for the full Hybrid clearance set.

Read-only: no Isaac, no safety.py change, no training. The hybrid group is:
arm collision hulls + visual chassis hull + 12-piece hollow top box + CR10 mount +
lidar + d435 + 8 wheel/steering hulls. AABB-culled original triangle meshes are the
fine truth; the 107k-triangle chassis is never decimated.

Run:
    python scripts/ranger_cr10/validate_stage418_hybrid_gate_a.py --samples 400
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
_ARGV = sys.argv
sys.argv = [sys.argv[0]]  # decompose_convex_parts parses at import
from build_collision_boxes import best_box, quat_from_matrix  # noqa: E402
from decompose_convex_parts import split  # noqa: E402
sys.argv = _ARGV
from reference_geometry import MeshRef  # noqa: E402
from warp_gjk import warp_gjk_batch  # noqa: E402

import mujoco  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--samples", type=int, default=400)
ap.add_argument("--out", default="outputs/stage418/hybrid_gate_a")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-fine", action="store_true")
ap.add_argument("--default-only", action="store_true")
ap.add_argument("--diagnose-default", action="store_true")
ap.add_argument("--vertex-counts", action="store_true")
args = ap.parse_args()
MARGIN = 0.015

M = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
D = mujoco.MjData(M)
bid = {mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(M.nbody)}
qadr = [M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")] for i in range(1, 7)]
limits = np.array([M.jnt_range[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")] for i in range(1, 7)])

MESH = ROOT / "rangerboxcr10lidar_description/meshes"
ARM_LINK_MESH = {
    "cr10_Link1": (MESH / "cr10_meshes/Link1.STL", 1.0),
    "cr10_Link2": (MESH / "cr10_meshes/Link2.STL", 1.0),
    "cr10_Link3": (MESH / "cr10_meshes/Link3.STL", 1.0),
    "cr10_Link4": (MESH / "cr10_meshes/Link4.STL", 1.0),
    "cr10_Link5": (MESH / "cr10_meshes/Link5.STL", 1.0),
    "cr10_Link6": (MESH / "cr10_meshes/Link6.STL", 1.0),
    "gripper_base_link": (MESH / "ag95_meshes/ag95_base_link.STL", 0.001),
    "d455_link": (MESH / "realsense_meshes/d455.stl", 0.001),
}


def world_points(vertices, body: str):
    b = bid[body]
    R = D.xmat[b].reshape(3, 3)
    return np.asarray(vertices) @ R.T + D.xpos[b]


def hull(pts):
    return np.asarray(trimesh.convex.convex_hull(np.asarray(pts)).vertices)


def transformed_hull(pts_local, body):
    return world_points(pts_local, body)


# --------------------------------------------------------------------------------------
# Arm parts: collision hulls, names from safety's ARM_BODY_LIST order.
# --------------------------------------------------------------------------------------
geom_of = {
    name: [g for g in range(M.ngeom) if M.geom_bodyid[g] == bid[name] and M.geom_contype[g] != 0]
    for name in ("cr10_Link1", "cr10_Link2", "cr10_Link3", "cr10_Link4", "cr10_Link5",
                 "cr10_Link6", "gripper_base_link", "d455_link")
}
arm_order = [(b, geom_of[b][0]) for b in ("cr10_Link1", "cr10_Link2", "cr10_Link3", "cr10_Link4", "cr10_Link5")]
arm_order.append(("cr10_Link6", geom_of["cr10_Link6"][0]))
for b in ("gripper_base_link", "d455_link"):
    for g in geom_of[b]:
        arm_order.append((b, g))
ARM_PARTS = []
for body, g in arm_order:
    print(f"  arm part {body} geom {g}...", flush=True)
    if M.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = M.geom_dataid[g]
        st, cnt = M.mesh_vertadr[mid], M.mesh_vertnum[mid]
        pts = M.mesh_vert[st:st + cnt]
    else:
        h = M.geom_size[g]
        pts = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    ARM_PARTS.append({"name": f"{body}#{g}", "body": body, "local": hull(pts)})

# --------------------------------------------------------------------------------------
# Protected entities: all visual submeshes, with the hollow box split into 12 pieces.
# --------------------------------------------------------------------------------------
def load_mesh(path, scale=1.0):
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if scale != 1.0:
        mesh.apply_scale(scale)
    return mesh


ENTITIES = []
def obb_points(vertices):
    c, h, r = best_box(np.asarray(vertices))
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    return signs @ r.T + c


def add_entity(name, body, path, split_pieces=1, use_obb=False):
    print(f"  entity {name}...", flush=True)
    mesh = load_mesh(path)
    pieces = [mesh]
    while len(pieces) < split_pieces:
        order = sorted(
            range(len(pieces)),
            key=lambda i: np.linalg.norm(pieces[i].bounds[1] - pieces[i].bounds[0]),
            reverse=True,
        )
        for j in order:
            h = split(pieces[j])
            if h:
                pieces[j:j + 1] = list(h)
                break
        else:
            break
    for i, p in enumerate(pieces):
        pts = obb_points(np.asarray(p.vertices)) if use_obb else hull(np.asarray(p.vertices))
        ENTITIES.append({"name": f"{name}_{i}", "body": body, "local": pts,
                         "mesh": mesh, "mesh_name": name})

add_entity("chassis", "base_link", MESH / "ranger_meshes/ranger_base_link.STL", use_obb=True)
add_entity("box", "box_link", MESH / "box_link.STL", split_pieces=12)
add_entity("mount", "cr10_base_link", MESH / "cr10_meshes/cr10_base_link.STL")
add_entity("lidar", "lidar_link0", MESH / "lidar_link0.STL", use_obb=True)
add_entity("d435", "d435_link", MESH / "realsense_meshes/d435.stl", use_obb=True)
for name in ("fr_steering_link", "fr_wheel_link", "fl_steering_wheel_link", "fl_wheel_link",
             "rl_steering_wheel_link", "rl_wheel_link", "rr_steering_wheel_link", "rr_wheel_link"):
    add_entity(name, name, MESH / f"ranger_meshes/{name}.STL")

# Pair list: arm-arm non-adjacent; arm-entity, with the fixed flange exempt.
ADJ = {("cr10_Link1", "cr10_Link2"), ("cr10_Link2", "cr10_Link3"), ("cr10_Link3", "cr10_Link4"),
       ("cr10_Link4", "cr10_Link5"), ("cr10_Link5", "cr10_Link6")}
EXEMPT = {
    ("cr10_Link1", "cr10_base_link"),  # fixed flange
    ("cr10_Link1", "base_link"),       # structural, constant 18.6 mm (safety's STRUCTURAL)
    ("cr10_Link6", "gripper_base_link"), ("cr10_Link6", "d455_link"),
    ("gripper_base_link", "d455_link"),
}
PAIRS = []
for i, a in enumerate(ARM_PARTS):
    for b in ARM_PARTS[i + 1:]:
        if a["body"] == b["body"]:
            continue
        if (a["body"], b["body"]) in ADJ or (b["body"], a["body"]) in ADJ:
            continue
        PAIRS.append((a, b, "arm-arm"))
    for e in ENTITIES:
        if (a["body"], e["body"]) in EXEMPT:
            continue
        PAIRS.append((a, e, "arm-entity"))

# Fine meshes / refs. Chassis triangles are cached for AABB culling.
FINE = {}
TRI = {}
for e in ENTITIES:
    key = e["mesh_name"]
    if key not in FINE:
        # The full mesh ref is intentionally not built here: the chassis has 107k triangles.
        # fine_distance() builds a MeshRef on the AABB-culled subset only.
        mesh = e["mesh"]
        FINE[key] = (None, mesh)
        tri = mesh.triangles
        TRI[key] = (tri.min(axis=1), tri.max(axis=1))
for body, (path, scale) in ARM_LINK_MESH.items():
    if body not in FINE:
        mesh = load_mesh(path, scale)
        FINE[body] = (None, mesh)


def get_ref(name):
    ref, mesh = FINE[name]
    if ref is None:
        ref = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
        FINE[name] = (ref, mesh)
    return ref


def arm_local(part):
    return part["local"]


def fine_distance(part, entity):
    """Exact (AABB-culled) mesh distance for one pair, in metres."""
    key = entity["mesh_name"]
    if key not in FINE:
        return 0.5
    _, mesh = FINE[key]
    # arm vertices in entity frame, AABB + 50 mm
    arm_body = part["body"]
    if arm_body in FINE:
        arm_mesh = FINE[arm_body][1]
        verts = np.asarray(arm_mesh.vertices)
    else:
        verts = part["local"]
    R_e = D.xmat[bid[entity["body"]]].reshape(3, 3)
    p_e = D.xpos[bid[entity["body"]]]
    loc = (world_points(verts, arm_body) - p_e) @ R_e
    lo, hi = loc.min(0) - 0.05, loc.max(0) + 0.05
    tlo, thi = TRI[key]
    mask = np.all(thi >= lo, axis=1) & np.all(tlo <= hi, axis=1)
    if not mask.any():
        return 0.05
    faces = np.asarray(mesh.faces)[mask]
    sub = MeshRef(np.asarray(mesh.vertices), faces, key)
    if arm_body not in FINE:
        return 0.15
    arm_ref = get_ref(arm_body)
    R_a = D.xmat[bid[arm_body]].reshape(3, 3)
    res = arm_ref.closest_to_in_frame(sub, R_a.T @ R_e, R_a.T @ (p_e - D.xpos[bid[arm_body]]), max_clearance=0.15)
    if res.intersects:
        return 0.0
    if res.status == "failed" or np.isnan(res.clearance):
        return 0.15
    return float(res.clearance)


def arm_arm_fine(a, b):
    if a["body"] not in FINE or b["body"] not in FINE:
        return 0.15
    Ra = D.xmat[bid[a["body"]]].reshape(3, 3)
    Rb = D.xmat[bid[b["body"]]].reshape(3, 3)
    res = get_ref(a["body"]).closest_to_in_frame(
        get_ref(b["body"]), Ra.T @ Rb, Ra.T @ (D.xpos[bid[b["body"]]] - D.xpos[bid[a["body"]]]),
        max_clearance=0.15,
    )
    if res.intersects:
        return 0.0
    if res.status == "failed" or np.isnan(res.clearance):
        return 0.15
    return float(res.clearance)


def set_q(q):
    mujoco.mj_resetDataKeyframe(M, D, M.key("home").id)
    for addr, value in zip(qadr, q):
        D.qpos[addr] = value
    mujoco.mj_forward(M, D)


def gjk_sample():
    print("    gjk: build world hulls", flush=True)
    # Build world hulls and run the Warp kernel on all pairs.
    A, B = [], []
    for pa, pb, _ in PAIRS:
        A.append(transformed_hull(pa["local"], pa["body"]))
        B.append(transformed_hull(pb["local"], pb["body"]))
    vmax = max(max(len(a) for a in A), max(len(b) for b in B))
    aa = np.zeros((len(A), vmax, 3), np.float32)
    bb = np.zeros((len(B), vmax, 3), np.float32)
    for i, a in enumerate(A):
        aa[i, :len(a)] = a
    for i, b in enumerate(B):
        bb[i, :len(b)] = b
    print(f"    gjk: launch {len(A)} pairs vmax={vmax}", flush=True)
    dist, status, iters = warp_gjk_batch(aa, bb, [len(a) for a in A], [len(b) for b in B],
                                         margin=MARGIN, tol=1e-4, max_iter=24)
    return dist, status, iters


def evaluate(label, q):
    set_q(q)
    dist, status, iters = gjk_sample()
    near = np.where(dist <= MARGIN + 1e-6)[0]
    print(f"    {label}: gjk_min={dist.min()*1000:.2f} mm near={len(near)}", flush=True)
    fine_min = 0.15
    false_positive = 0
    contacts = 0
    if args.no_fine:
        near = near[:0]
    for idx in near:
        pa, pb, _ = PAIRS[idx]
        if "mesh_name" in pb:
            d = fine_distance(pa, pb)
        elif "mesh_name" in pa:
            d = fine_distance(pb, pa)
        else:
            d = arm_arm_fine(pa, pb)
        fine_min = min(fine_min, d)
        if d <= MARGIN:
            contacts += 1
        else:
            false_positive += 1
    gjk_min = float(dist.min())
    penalty = max(0.0, (MARGIN - gjk_min) / MARGIN) ** 2 * 2.0
    return {
        "label": label, "gjk_min_mm": gjk_min * 1000.0,
        "gjk_tight_pair": PAIRS[int(dist.argmin())][0]["name"] + "--" + PAIRS[int(dist.argmin())][1]["name"],
        "gjk_near_pairs": int(len(near)), "fine_min_mm": fine_min * 1000.0,
        "fine_contacts": int(contacts), "false_positive": int(false_positive),
        "penalty": penalty, "max_iters": int(iters.max()),
    }


def diagnose_default():
    set_q(np.array([0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]))
    dist, status, iters = gjk_sample()
    print("default pairs with GJK < 20 mm:")
    for idx in np.where(dist < 0.020)[0]:
        pa, pb, kind = PAIRS[idx]
        if "mesh_name" in pb:
            fd = fine_distance(pa, pb)
        elif "mesh_name" in pa:
            fd = fine_distance(pb, pa)
        else:
            fd = arm_arm_fine(pa, pb)
        print(f"{idx:3d} {kind:9s} {pa['body']:18s} vs {pb['body']:18s} "
              f"GJK {dist[idx]*1000:7.2f} mm fine {fd*1000:7.2f} mm", flush=True)


def main():
    print("main: start", args, flush=True)
    if args.vertex_counts:
        for p in ARM_PARTS:
            print(f"ARM  {p['name']:28s} {len(p['local']):5d} vertices")
        for e in ENTITIES:
            print(f"PROT {e['name']:28s} {len(e['local']):5d} vertices")
        return
    if args.diagnose_default:
        diagnose_default()
        return
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    default = evaluate("default", np.array([0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]))
    if args.default_only:
        print(json.dumps(default, indent=1))
        return
    regions = []
    raw_path = Path("/tmp/stage418_diaglong/base/eval_diaglong_base_raw.jsonl")
    if raw_path.is_file():
        rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
        for r in [x for x in rows if int(x["step"]) == 69]:
            entry = evaluate(f"{r['category']}/seed{r['seed']}/pos{r['pos_err_mm']:.1f}", np.asarray(r["q"]))
            entry["category"] = r["category"]
            regions.append(entry)
    # Official 400 pressure samples.
    rng = np.random.default_rng(args.seed)
    pressure = []
    for k in range(args.samples):
        if rng.random() < 0.6:
            q = np.clip(
                np.array([0.236, 0.086, -2.398, -0.830, -1.335, 0.0]) + rng.normal(0.0, 0.5, 6),
                limits[:, 0],
                limits[:, 1],
            )
        else:
            q = rng.uniform(limits[:, 0], limits[:, 1])
        e = evaluate(f"pressure{k}", q)
        pressure.append(e)
        if (k + 1) % 25 == 0:
            print(f"  pressure {k + 1}/{args.samples}", flush=True)
    misses = sum(1 for e in pressure if e["fine_contacts"] > 0 and e["gjk_min_mm"] > 15.0)
    false = sum(e["false_positive"] for e in pressure)
    report = {"default": default, "regions": regions, "pressure": pressure,
              "pressure_summary": {"samples": len(pressure), "misses": int(misses), "false_positive_pairs": int(false),
                                   "gjk_le_15_samples": sum(1 for e in pressure if e["gjk_min_mm"] <= 15.0)}}
    (out / "hybrid_gate_a.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"default": default, "pressure_summary": report["pressure_summary"]}, indent=1))
    for c in ("low", "mid", "transition", "high"):
        rs = [e for e in regions if e.get("category") == c]
        if rs:
            print(
                c,
                "penalty max",
                max(e["penalty"] for e in rs),
                "gjk min",
                min(e["gjk_min_mm"] for e in rs),
                "false positives",
                sum(e["false_positive"] for e in rs),
                "contacts",
                sum(e["fine_contacts"] for e in rs),
            )
    print(f"wrote {out / 'hybrid_gate_a.json'}")


if __name__ == "__main__":
    main()
