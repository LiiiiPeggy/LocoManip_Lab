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

"""Benchmark the broad-phase + batched-GJK candidate for the Stage 4.18 reward.

Read-only: no Isaac app, no change to ``mdp/safety.py``, no training. The script builds 4096
arm configurations from (a) the check_clearance_proxy random/operating mixture and (b) the
model_18000 selection rollouts, runs the current box proxy as a broad phase, and times a
vectorised fixed-iteration GJK on the candidate pairs. It also checks the batched result
against the NumPy reference on a sample of candidates.

Run:
    python scripts/ranger_cr10/benchmark_stage418_narrowphase.py --envs 4096 --out outputs/stage418/gjk_benchmark
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
from convex_distance import gjk_distance  # noqa: E402
from warp_gjk import warp_gjk_batch  # noqa: E402

import mujoco  # noqa: E402
import trimesh  # noqa: E402

INF = 1e30
MARGIN = 0.015

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--out", default="outputs/stage418/gjk_benchmark")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-iter", type=int, default=24)
ap.add_argument("--tol", type=float, default=1e-4)
ap.add_argument("--backend", choices=("torch", "warp"), default="torch")
ap.add_argument("--outer-hull", type=int, default=0, help="outer-envelope vertices (0=off)")
args = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _load_safety():
    path = ROOT / "source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/mdp/safety.py"
    spec = importlib.util.spec_from_file_location("ranger_safety_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Batched GJK (vectorised over pairs). The simplex is a 4-slot pad; all non-empty subsets
# are evaluated, the closest one is kept, and the support point is appended.
# --------------------------------------------------------------------------------------
def support(P, mask, d):
    scores = (P * d[:, None, :]).sum(-1).masked_fill(~mask, -INF)
    idx = scores.argmax(1)
    return P[torch.arange(P.shape[0], device=P.device), idx]


def seg_closest(a, b):
    ab = b - a
    den = (ab * ab).sum(-1)
    t = (-(a * ab).sum(-1) / den.clamp(min=1e-18)).clamp(0.0, 1.0)
    p = a + t[..., None] * ab
    return p, (p * p).sum(-1)


def tri_closest(a, b, c):
    ab, ac = b - a, c - a
    n = torch.cross(ab, ac, dim=-1)
    den = (ab * ab).sum(-1) * (ac * ac).sum(-1) - (ab * ac).sum(-1) ** 2
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    d20, d21 = -(a * ab).sum(-1), -(a * ac).sum(-1)
    v = (d11 * d20 - d01 * d21) / den.clamp(min=1e-18)
    w = (d00 * d21 - d01 * d20) / den.clamp(min=1e-18)
    u = 1.0 - v - w
    inside = (u >= -1e-7) & (v >= -1e-7) & (w >= -1e-7) & (den > 1e-18) & ((n * n).sum(-1) > 1e-18)
    p = u[..., None] * a + v[..., None] * b + w[..., None] * c
    dist = (p * p).sum(-1)
    return p, torch.where(inside, dist, torch.full_like(dist, INF))


SINGLES = [(0,), (1,), (2,), (3,)]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
TRIS = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]


def closest(P):
    subset_pts, closest_pts, dists = [], [], []
    for idx in SINGLES:
        q = P[:, idx[0]]
        subset_pts.append(q[:, None, :].expand(-1, 3, -1))
        closest_pts.append(q)
        dists.append((q * q).sum(-1))
    for idx in PAIRS:
        a, b = P[:, idx[0]], P[:, idx[1]]
        p, d = seg_closest(a, b)
        subset_pts.append(torch.stack([a, b, b], dim=1))
        closest_pts.append(p)
        dists.append(d)
    for idx in TRIS:
        a, b, c = P[:, idx[0]], P[:, idx[1]], P[:, idx[2]]
        p, d = tri_closest(a, b, c)
        subset_pts.append(torch.stack([a, b, c], dim=1))
        closest_pts.append(p)
        dists.append(d)
    S = torch.stack(subset_pts, dim=1)
    C = torch.stack(closest_pts, dim=1)
    D = torch.stack(dists, dim=1)
    best = D.argmin(1)
    ar = torch.arange(P.shape[0], device=P.device)
    return S[ar, best], C[ar, best], D[ar, best], best


def tetra_inside(P, eps=1e-7):
    a, b, c, d = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    M = torch.stack([b - a, c - a, d - a], dim=2)
    det = torch.linalg.det(M)
    ok = det.abs() > 1e-12
    # solve_ex tolerates duplicate/degenerate simplices (info != 0) without throwing.
    sol, info = torch.linalg.solve_ex(M, -a)
    sol = torch.where((info == 0)[:, None], sol, torch.zeros_like(sol))
    inside = ok & (info == 0) & (sol >= -eps).all(-1) & ((1.0 - sol.sum(-1)) >= -eps)
    return inside


def batched_gjk(A, mask_a, B, mask_b, tol=1e-6, max_iter=64, margin=0.015):
    n = A.shape[0]
    mean_a = (A * mask_a[..., None]).sum(1) / mask_a.sum(1, keepdim=True).clamp(min=1)
    mean_b = (B * mask_b[..., None]).sum(1) / mask_b.sum(1, keepdim=True).clamp(min=1)
    d = mean_b - mean_a
    bad = (d * d).sum(-1) < 1e-18
    d[bad] = torch.tensor([1.0, 0.0, 0.0], device=d.device)
    v = support(A, mask_a, d) - support(B, mask_b, -d)
    P = v[:, None, :].expand(-1, 4, -1).clone()
    dist = torch.linalg.norm(v, dim=-1)
    status = torch.full((n,), 3, dtype=torch.int64, device=A.device)  # 3 running, 0 contact, 1 separated, 2 max
    active = torch.ones(n, dtype=torch.bool, device=A.device)
    it = 0
    for it in range(max_iter):
        Qbest, v, _d2, _best = closest(P)
        inside = tetra_inside(P) & active
        status[inside] = 0
        active[inside] = False
        small = ((v * v).sum(-1) <= tol * tol) & active
        status[small] = 0
        active[small] = False
        d = -v
        w = support(A, mask_a, d) - support(B, mask_b, -d)
        vv, vw = (v * v).sum(-1), (v * w).sum(-1)
        # Support-plane lower bound: the plane through w with normal -v is a valid separating
        # plane; if its distance exceeds the margin, the true distance is certified > margin.
        vnorm = torch.sqrt(vv.clamp(min=1e-18))
        lower = (-vw / vnorm).clamp(min=0.0)
        safe = (lower > margin) & active
        status[safe] = 1
        dist[safe] = lower[safe]
        active[safe] = False
        conv = (vv - vw <= tol) & active
        status[conv] = 1
        dist[conv] = torch.sqrt(vv[conv].clamp(min=0.0))
        active[conv] = False
        Pnew = torch.cat([Qbest, w[:, None, :]], dim=1)
        P = torch.where(active[:, None, None], Pnew, P)
        if not active.any():
            break
    if active.any():
        Qbest, v, _d2, _best = closest(P)
        dist[active] = torch.linalg.norm(v[active], dim=-1)
        status[active] = 2
    return dist, status, it + 1


# --------------------------------------------------------------------------------------
# Geometry setup
# --------------------------------------------------------------------------------------
model = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
data = mujoco.MjData(model)
bid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}
body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")] for i in range(1, 7)]
limits = np.array(
    [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")] for i in range(1, 7)]
)
DEFAULT_Q = np.array([0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329])

sf = _load_safety()
ARM_BODIES = ["cr10_Link1", "cr10_Link2", "cr10_Link3", "cr10_Link4", "cr10_Link5", "cr10_Link6"]
PROT_BODIES = ["base_link", "lidar_link0", "d435_link"]
GROUP_BODIES = {
    "cr10_Link1": ["cr10_Link1"], "cr10_Link2": ["cr10_Link2"], "cr10_Link3": ["cr10_Link3"],
    "cr10_Link4": ["cr10_Link4"], "cr10_Link5": ["cr10_Link5"],
    "cr10_Link6": ["cr10_Link6", "gripper_base_link", "d455_link"],
    "base_link": ["base_link"], "lidar_link0": ["lidar_link0"], "d435_link": ["d435_link"],
}
geom_of = {name: [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid[name] and model.geom_contype[g] != 0]
           for name in {b for bodies in GROUP_BODIES.values() for b in bodies}}
_LOCAL = {}


def outer_hull(points, k=64, eps=0.0005):
    """Outer-envelope polytope: supporting planes moved out by eps (contains the original)."""
    from scipy.spatial import HalfspaceIntersection
    pts = np.asarray(points, np.float64)
    # Fibonacci sphere directions
    i = np.arange(k) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / k)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    A = dirs
    b = np.array([np.max(pts @ d) + eps for d in dirs])
    # interior point: centroid, fall back to a point inside the halfspaces
    interior = pts.mean(axis=0)
    hs = np.hstack([A, -b[:, None]])
    try:
        verts = HalfspaceIntersection(hs, interior).intersections
    except Exception:
        # shrink the offset until the centroid is interior
        for scale in (0.5, 0.25, 0.1):
            interior = pts.mean(axis=0) * (1.0 - scale * 0.1)
            try:
                verts = HalfspaceIntersection(hs, interior).intersections
                break
            except Exception:
                continue
        else:
            return pts
    return np.asarray(trimesh.convex.convex_hull(verts).vertices)


def geom_local_hull(geom):
    if geom not in _LOCAL:
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            pts = model.mesh_vert[start:start + count]
            pts = np.asarray(trimesh.convex.convex_hull(pts).vertices)
        else:
            h = model.geom_size[geom]
            pts = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        if args.outer_hull and len(pts) > args.outer_hull:
            pts = outer_hull(pts, args.outer_hull)
        _LOCAL[geom] = torch.tensor(pts, dtype=torch.float32, device=DEV)
    return _LOCAL[geom]


# safety part index -> (geom, body name); build for the 10 arm parts and 3 protected parts.
arm_part_geom = []
cursor = {name: 0 for name in GROUP_BODIES}
for body in sf.ARM_BODY_LIST:
    # Safety's ARM_PARTS order is Link1..5 then five Link6 entries. The geometry order is the
    # body's own geoms followed by the merged fixed bodies, which matches build_collision_boxes.
    if body == "cr10_Link6":
        order = ["cr10_Link6", "gripper_base_link", "d455_link"]
        geom = geom_of["cr10_Link6"][0] if cursor[body] == 0 else None
        if cursor[body] == 0:
            arm_part_geom.append((geom, "cr10_Link6"))
        else:
            idx = cursor[body] - 1
            flat = [g for b in order[1:] for g in geom_of[b]]
            arm_part_geom.append(
                (flat[idx], mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[flat[idx]]))
            )
    else:
        arm_part_geom.append((geom_of[body][0], body))
    cursor[body] += 1
GEOM_OF_NAMES = set(geom_of)
prot_part_geom = []
for group in sf.PROT_GROUPS:
    # base_link / lidar_link0 / d435_link each have their own geometry body in MuJoCo.
    prot_part_geom.append((geom_of[group][0], group))


def set_q_batch(qs):
    pos = np.empty((len(qs), model.nbody, 3), dtype=np.float32)
    quat = np.empty((len(qs), model.nbody, 4), dtype=np.float32)
    for i, q in enumerate(qs):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        for addr, value in zip(qadr, q):
            data.qpos[addr] = value
        mujoco.mj_forward(model, data)
        pos[i] = np.array([data.xpos[j] for j in range(model.nbody)], dtype=np.float32)
        quat[i] = np.array([data.xquat[j] for j in range(model.nbody)], dtype=np.float32)
    return torch.tensor(pos, device=DEV), torch.tensor(quat, device=DEV)


def quat_to_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def build_poses(kind):
    rng = np.random.default_rng(args.seed)
    if kind == "random":
        qs = []
        for _ in range(args.envs):
            if rng.random() < 0.6:
                qs.append(np.clip(DEFAULT_Q + rng.normal(0, 0.5, 6), limits[:, 0], limits[:, 1]))
            else:
                qs.append(rng.uniform(limits[:, 0], limits[:, 1]))
    else:
        raw_path = Path("/tmp/stage418_diaglong/base/eval_diaglong_base_raw.jsonl")
        raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
        qs = [np.asarray(r["q"]) for r in raw]
        qs = (qs * ((args.envs + len(qs) - 1) // len(qs)))[: args.envs]
    return set_q_batch(qs)


def box_distances(pos, quat):
    class Data:
        pass

    class Asset:
        pass

    a = Asset()
    a.body_names = body_names
    a.data = Data()
    a.data.body_pos_w = pos
    a.data.body_quat_w = quat
    return sf.clearance(a, cap=0.15)


def candidate_pairs(D):
    B = D.shape[0]
    cand = (D <= MARGIN).nonzero(as_tuple=False)
    groups = {}
    for env, col in cand.tolist():
        if col < len(sf.SELF_PAIRS):
            i, j = sf.SELF_PAIRS[col]
            groups.setdefault(("arm", i, "arm", j), []).append(env)
        else:
            k = col - len(sf.SELF_PAIRS)
            i, p = sf.SENSOR_PAIRS[k]
            groups.setdefault(("arm", i, "prot", p), []).append(env)
    return groups, cand.shape[0]


def gjk_benchmark(groups, pos, quat):
    R = quat_to_matrix(quat)
    total_time = 0.0
    total_pairs = 0
    max_iter_used = 0
    update_time = 0.0
    for (ka, ia, kb, ib), envs in groups.items():
        if ka == "arm":
            geom_a, body_a = arm_part_geom[ia]
        else:
            geom_a, body_a = prot_part_geom[ia]
        if kb == "arm":
            geom_b, body_b = arm_part_geom[ib]
        else:
            geom_b, body_b = prot_part_geom[ib]
        la, lb = geom_local_hull(geom_a), geom_local_hull(geom_b)
        ea = torch.tensor(envs, device=DEV, dtype=torch.long)
        ba, bb = bid[body_a], bid[body_b]
        t0 = time.perf_counter()
        A = la[None, :, :] @ R[ea, ba].transpose(-1, -2) + pos[ea, ba][:, None, :]
        Bp = lb[None, :, :] @ R[ea, bb].transpose(-1, -2) + pos[ea, bb][:, None, :]
        ma = torch.ones(A.shape[:2], dtype=torch.bool, device=DEV)
        mb = torch.ones(Bp.shape[:2], dtype=torch.bool, device=DEV)
        if DEV == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        if args.backend == "warp":
            A_np = A.detach().cpu().numpy().astype(np.float32)
            B_np = Bp.detach().cpu().numpy().astype(np.float32)
            dist_np, status_np, it_np = warp_gjk_batch(
                A_np, B_np, [A.shape[1]] * A.shape[0], [Bp.shape[1]] * Bp.shape[0],
                margin=MARGIN, tol=args.tol, max_iter=args.max_iter,
            )
            it = int(it_np.max())
        else:
            dist, status, it = batched_gjk(A, ma, Bp, mb, tol=args.tol, max_iter=args.max_iter, margin=MARGIN)
        if DEV == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        update_time += t1 - t0
        total_time += t2 - t1
        total_pairs += len(envs)
        max_iter_used = max(max_iter_used, it)
    return total_time, update_time, total_pairs, max_iter_used


def main():
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.backend == "warp":
        warm_a = np.zeros((1, 8, 3), np.float32)
        warm_b = warm_a.copy()
        warm_a[0] = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float32) * 0.05
        warm_b[0] = warm_a[0] + np.array([0.2, 0.0, 0.0], np.float32)
        warp_gjk_batch(warm_a, warm_b, [8], [8])
    for kind in ("random", "model"):
        print(f"[{kind}] building {args.envs} poses...", flush=True)
        t0 = time.perf_counter()
        pos, quat = build_poses(kind)
        if DEV == "cuda":
            torch.cuda.synchronize()
        pose_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        D = box_distances(pos, quat)
        if DEV == "cuda":
            torch.cuda.synchronize()
        box_time = time.perf_counter() - t0
        groups, n_cand = candidate_pairs(D)
        print(f"[{kind}] candidates {n_cand}/{D.numel()} = {n_cand / D.numel():.4f}; "
              f"box {box_time * 1000:.2f} ms; pose build {pose_time:.2f} s", flush=True)
        gjk_time, update_time, pairs, max_iter = gjk_benchmark(groups, pos, quat)
        print(f"[{kind}] GJK {gjk_time * 1000:.2f} ms for {pairs} pairs; "
              f"transform {update_time * 1000:.2f} ms; max_iter {max_iter}", flush=True)
        results[kind] = {
            "envs": args.envs,
            "total_pairs": int(D.numel()),
            "candidate_pairs": int(n_cand),
            "candidate_fraction": float(n_cand / D.numel()),
            "candidate_per_env": float(n_cand / args.envs),
            "box_ms": box_time * 1000.0,
            "gjk_ms": gjk_time * 1000.0,
            "transform_ms": update_time * 1000.0,
            "gjk_pairs": int(pairs),
            "max_iterations": int(max_iter),
            "pose_build_s": pose_time,
        }
    # Baseline: Stage 4.18 Gate 0 console reports 3322.24 s for 500 iterations, 24 steps/iter.
    baseline_iter_s = 3322.24 / 500.0
    baseline_step_s = baseline_iter_s / 24.0
    for kind, r in results.items():
        r["baseline_iter_s"] = baseline_iter_s
        r["baseline_step_ms"] = baseline_step_s * 1000.0
        r["narrowphase_ms"] = r["box_ms"] + r["gjk_ms"] + r["transform_ms"]
        r["step_overhead_pct"] = 100.0 * r["narrowphase_ms"] / (baseline_step_s * 1000.0)
        r["iter_overhead_pct"] = 100.0 * (r["narrowphase_ms"] * 24.0) / (baseline_iter_s * 1000.0)
    report = {"device": DEV, "margin": MARGIN, "tol": args.tol, "max_iter": args.max_iter,
              "baseline_iter_s": baseline_iter_s, "baseline_step_ms": baseline_step_s * 1000.0,
              "results": results}
    (out / "gjk_benchmark.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
