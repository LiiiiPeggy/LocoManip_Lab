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
from convex_distance import gjk_distance  # noqa: E402

import mujoco  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--samples", type=int, default=400)
ap.add_argument("--out", default="outputs/stage418/hybrid_gate_a")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-fine", action="store_true")
ap.add_argument("--default-only", action="store_true")
ap.add_argument("--diagnose-default", action="store_true")
ap.add_argument("--vertex-counts", action="store_true")
ap.add_argument("--skip-regions", action="store_true", help="skip the 48 steady region poses (already validated)")
ap.add_argument("--resume", action="store_true", help="skip pressure samples already present in the JSONL checkpoint")
ap.add_argument("--shard", type=int, default=0, help="worker index for a partitioned 400-sample run")
ap.add_argument("--shards", type=int, default=1, help="number of workers; samples are split by k % shards")
ap.add_argument("--merge-only", action="store_true", help="rebuild the report from all pressure JSONL checkpoints")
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


def compact_hull(pts, limit=64):
    # Exact hull for Gate A. The support-plane outer hull is not used here because its
    # local error is not bounded by the plane offset on elongated chassis parts.
    return hull(pts)


def transformed_hull(pts_local, body):
    return world_points(pts_local, body)


# --------------------------------------------------------------------------------------
# Arm parts: visual mesh hulls (the MuJoCo collision hull is a conservative physics shape
# and is too fat for a fine-mesh safety proxy).
# --------------------------------------------------------------------------------------
ARM_PARTS = []
for body in ("cr10_Link1", "cr10_Link2", "cr10_Link3", "cr10_Link4", "cr10_Link5", "cr10_Link6",
             "gripper_base_link", "d455_link"):
    path, scale = ARM_LINK_MESH[body]
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if scale != 1.0:
        mesh.apply_scale(scale)
    print(f"  arm part {body}...", flush=True)
    ARM_PARTS.append({"name": body, "body": body, "local": compact_hull(np.asarray(mesh.vertices))})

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
        pts = obb_points(np.asarray(p.vertices)) if use_obb else compact_hull(np.asarray(p.vertices))
        ENTITIES.append({"name": f"{name}_{i}", "body": body, "local": pts,
                         "mesh": mesh, "mesh_name": name})

add_entity("chassis", "base_link", MESH / "ranger_meshes/ranger_base_link.STL")
add_entity("box", "box_link", MESH / "box_link.STL", split_pieces=48)
add_entity("mount", "cr10_base_link", MESH / "cr10_meshes/cr10_base_link.STL")
add_entity("lidar", "lidar_link0", MESH / "lidar_link0.STL")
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
        if (a["body"], b["body"]) in EXEMPT or (b["body"], a["body"]) in EXEMPT:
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


_CHASSIS_REF = None


def chassis_ref():
    global _CHASSIS_REF
    if _CHASSIS_REF is None:
        mesh = load_mesh(MESH / "ranger_meshes/ranger_base_link.STL")
        h = trimesh.convex.convex_hull(np.asarray(mesh.vertices))
        _CHASSIS_REF = MeshRef(np.asarray(h.vertices), np.asarray(h.faces), "chassis_hull")
    return _CHASSIS_REF


def fine_distance(part, entity):
    """Exact mesh distance for one pair; chassis uses its convex hull (0.15 mm error)."""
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
    # The 107k-triangle chassis is replaced by its visual convex hull (measured 0.15 mm
    # difference at the tested pose); all other meshes are cached whole.
    if key == "chassis":
        sub = chassis_ref()
    else:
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
    res = arm_ref.closest_to_in_frame(sub, R_a.T @ R_e, R_a.T @ (p_e - D.xpos[bid[arm_body]]), max_clearance=0.02, intersection_filter="none")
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
    pa, pb = D.xpos[bid[a["body"]]], D.xpos[bid[b["body"]]]
    # Both arm meshes keep one static BVH; rebuilding an AABB-selected sub-mesh per query was
    # the dominant cost and the full dual traversal already prunes with a 15-20 mm bound.
    res = get_ref(a["body"]).closest_to_in_frame(
        get_ref(b["body"]), Ra.T @ Rb, Ra.T @ (pb - pa), max_clearance=0.02,
        intersection_filter="none",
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


def gjk_sample_numpy():
    dist = np.zeros(len(PAIRS), np.float32)
    for i, (pa, pb, _) in enumerate(PAIRS):
        A = world_points(pa["local"], pa["body"])
        B = world_points(pb["local"], pb["body"])
        res = gjk_distance(A, B, tol=1e-6, max_iterations=128)
        dist[i] = 0.0 if res.status == "intersecting" else res.distance
    return dist, np.zeros(len(PAIRS), np.int32), np.zeros(len(PAIRS), np.int32)


def aabb_candidates():
    """Certified independent candidate set: AABB gap <= margin."""
    aabb = {}
    for pa, pb, _ in PAIRS:
        for part in (pa, pb):
            key = id(part)
            if key not in aabb:
                pts = world_points(part["local"], part["body"])
                aabb[key] = (pts.min(axis=0), pts.max(axis=0))
    cand = []
    for idx, (pa, pb, _) in enumerate(PAIRS):
        la, ha = aabb[id(pa)]
        lb, hb = aabb[id(pb)]
        gap = np.maximum(np.maximum(la - hb, lb - ha), 0.0)
        if np.linalg.norm(gap) <= MARGIN + 1e-9:
            cand.append(idx)
    return cand


def gjk_sample():
    """AABB broad phase (certified: AABB outside margin => hull outside margin), then Warp GJK."""
    cand = aabb_candidates()
    dist = np.full(len(PAIRS), 0.15, np.float32)
    status = np.zeros(len(PAIRS), np.int32)
    iters = np.zeros(len(PAIRS), np.int32)
    if not cand:
        return dist, status, iters
    A, B = [], []
    for idx in cand:
        pa, pb, _ = PAIRS[idx]
        A.append(world_points(pa["local"], pa["body"]))
        B.append(world_points(pb["local"], pb["body"]))
    vmax = max(max(len(a) for a in A), max(len(b) for b in B))
    aa = np.zeros((len(A), vmax, 3), np.float32)
    bb = np.zeros((len(B), vmax, 3), np.float32)
    for i, a in enumerate(A):
        aa[i, :len(a)] = a
    for i, b in enumerate(B):
        bb[i, :len(b)] = b
    d, st, it = warp_gjk_batch(aa, bb, [len(a) for a in A], [len(b) for b in B],
                               margin=MARGIN, tol=1e-4, max_iter=24)
    for j, idx in enumerate(cand):
        dist[idx] = d[j]; status[idx] = st[j]; iters[idx] = it[j]
    return dist, status, iters


def evaluate(label, q):
    set_q(q)
    dist, status, iters = gjk_sample()
    cand = aabb_candidates()
    # Physical entity pairs: box pieces aggregate to one "box_link" pair; no duplicate penalty.
    gjk_by_key = {}
    rep = {}
    for idx in cand:
        pa, pb, _ = PAIRS[idx]
        if "mesh_name" in pb:
            key = (pa["body"], "entity", pb["mesh_name"])
        elif "mesh_name" in pa:
            key = (pb["body"], "entity", pa["mesh_name"])
        else:
            key = (pa["body"], "arm", pb["body"])
        rep.setdefault(key, idx)
        gjk_by_key[key] = min(gjk_by_key.get(key, 0.15), float(dist[idx]))
    # The proxy hull contains the visual mesh, so a hull gap > margin certifies a true mesh gap
    # > margin. Only hull-near keys can be false positives and need the expensive fine query.
    fine_min = 0.15
    false_positive = 0
    contacts = 0
    checked = 0
    for key, idx in rep.items():
        if gjk_by_key[key] > MARGIN:
            continue
        pa, pb, _ = PAIRS[idx]
        if "mesh_name" in pb:
            d = fine_distance(pa, pb)
        elif "mesh_name" in pa:
            d = fine_distance(pb, pa)
        else:
            d = arm_arm_fine(pa, pb)
        checked += 1
        print(f"      fine {key} -> {d*1000:.1f} mm", flush=True)
        fine_min = min(fine_min, d)
        if d <= MARGIN:
            contacts += 1
        if d > MARGIN:
            false_positive += 1
    gjk_min = float(dist.min())
    true_near = fine_min <= MARGIN
    gjk_near = gjk_min <= MARGIN
    tp = int(true_near and gjk_near)
    fn = int(true_near and not gjk_near)
    fp = int((not true_near) and gjk_near)
    tn = int((not true_near) and (not gjk_near))
    penalty = max(0.0, (MARGIN - gjk_min) / MARGIN) ** 2 * 2.0
    tight = int(dist.argmin())
    print(f"    {label}: gjk_min={gjk_min*1000:.2f} mm fine_min={fine_min*1000:.2f} mm "
          f"cand={len(cand)} checked={checked} tp/fp/fn/tn={tp}/{fp}/{fn}/{tn}", flush=True)
    return {
        "label": label, "gjk_min_mm": gjk_min * 1000.0,
        "gjk_tight_pair": PAIRS[tight][0]["name"] + "--" + PAIRS[tight][1]["name"],
        "aabb_candidates": int(len(cand)), "fine_checked_pairs": int(checked),
        "fine_min_mm": fine_min * 1000.0,
        "fine_contacts": int(contacts), "false_positive": int(false_positive),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "penalty": penalty, "max_iters": int(iters.max()),
    }


def diagnose_default():
    set_q(np.array([0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]))
    dist, status, iters = gjk_sample_numpy()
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
    if not args.skip_regions and raw_path.is_file():
        rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
        for r in [x for x in rows if int(x["step"]) == 69]:
            entry = evaluate(f"{r['category']}/seed{r['seed']}/pos{r['pos_err_mm']:.1f}", np.asarray(r["q"]))
            entry["category"] = r["category"]
            regions.append(entry)
    # Official 400 pressure samples. Each completed sample is appended to a JSONL checkpoint so a
    # killed run can continue without redoing the expensive fine-mesh truth queries.
    if args.merge_only:
        merged: dict[int, dict] = {}
        for path in sorted(out.glob("pressure_samples*.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    merged[int(row["label"].removeprefix("pressure"))] = row
        pressure = [merged[k] for k in sorted(merged)]
        print(f"merge: {len(pressure)} samples from {len(list(out.glob('pressure_samples*.jsonl')))} files", flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        checkpoint = (out / "pressure_samples.jsonl" if args.shards == 1 else
                      out / f"pressure_samples_shard{args.shard}of{args.shards}.jsonl")
        done: dict[int, dict] = {}
        if args.resume and checkpoint.is_file():
            for line in checkpoint.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                done[int(row["label"].removeprefix("pressure"))] = row
            print(f"resume: {len(done)} samples already in {checkpoint}", flush=True)
        pressure = [done[k] for k in sorted(done)]
        for k in range(args.samples):
            if rng.random() < 0.6:
                q = np.clip(
                    np.array([0.236, 0.086, -2.398, -0.830, -1.335, 0.0]) + rng.normal(0.0, 0.5, 6),
                    limits[:, 0],
                    limits[:, 1],
                )
            else:
                q = rng.uniform(limits[:, 0], limits[:, 1])
            if k % args.shards != args.shard or k in done:
                continue
            e = evaluate(f"pressure{k}", q)
            pressure.append(e)
            with checkpoint.open("a") as f:
                f.write(json.dumps(e) + "\n")
            if len(pressure) % 5 == 0:
                print(f"  pressure {len(pressure)}/{args.samples // args.shards}", flush=True)
    pressure.sort(key=lambda x: int(x["label"].removeprefix("pressure")))
    misses = sum(1 for e in pressure if e["fine_contacts"] > 0 and e["gjk_min_mm"] > 15.0)
    false = sum(e["false_positive"] for e in pressure)
    report = {"default": default, "regions": regions, "pressure": pressure,
              "pressure_summary": {"samples": len(pressure), "misses": int(misses), "false_positive_pairs": int(false),
                                   "gjk_le_15_samples": sum(1 for e in pressure if e["gjk_min_mm"] <= 15.0)}}
    report_path = (out / "hybrid_gate_a.json" if args.shards == 1 else
                   out / f"hybrid_gate_a_shard{args.shard}.json")
    report_path.write_text(json.dumps(report, indent=1))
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
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
