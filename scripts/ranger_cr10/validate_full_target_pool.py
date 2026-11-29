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

"""Fine-mesh validation of the Stage 4.15 training target pool.

The pool was built with continuous IK and a joint-slack filter only; this script re-solves
each row's trajectory from the Stage 4.15 default and checks the fine triangle meshes at the
path midpoint and the endpoint (Link2-base, Link3-Link5, Link4-Link6). It records reachable,
intersecting and below-15-mm counts, the worst pair and the per-region distribution. It does
not modify the pool or the training experiment.

Run:
    python scripts/ranger_cr10/validate_full_target_pool.py --workers 12
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import teleop_kinematics as tk
import workspace_limits as ws

PAIRS = (("Link2", "cr10_base_link"), ("Link3", "Link5"), ("Link4", "Link6"))


def init_worker():
    global MODEL, DATA, REFS, BID, Q0, P0, R0
    import mujoco
    import trimesh
    from reference_geometry import MeshRef

    Q0 = np.asarray(ws.STAGE415_DEFAULT_Q)
    T0 = tk.fk(Q0)
    P0, R0 = T0[:3, 3], T0[:3, :3]
    mesh_dir = ROOT / "rangerboxcr10lidar_description" / "meshes" / "cr10_meshes"
    MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco" / "robots" / "ranger_cr10" / "scene.xml"))
    DATA = mujoco.MjData(MODEL)
    REFS, BID = {}, {}
    for name in ("Link2", "Link3", "Link4", "Link5", "Link6", "cr10_base_link"):
        mesh = trimesh.load(str(mesh_dir / f"{name}.STL"), force="mesh", process=False)
        REFS[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
        body = name if name == "cr10_base_link" else f"cr10_{name}"
        BID[name] = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, body)


def fine(q):
    import mujoco

    mujoco.mj_resetDataKeyframe(MODEL, DATA, MODEL.key("home").id)
    for index, value in enumerate(q, 1):
        joint = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{index}")
        DATA.qpos[MODEL.jnt_qposadr[joint]] = value
    mujoco.mj_forward(MODEL, DATA)
    out = {}
    for a, b in PAIRS:
        Ra = DATA.xmat[BID[a]].reshape(3, 3)
        Rb = DATA.xmat[BID[b]].reshape(3, 3)
        result = REFS[a].closest_to_in_frame(
            REFS[b], Ra.T @ Rb, Ra.T @ (DATA.xpos[BID[b]] - DATA.xpos[BID[a]]), max_clearance=0.15
        )
        out[f"{a}-{b}"] = {"mm": round(result.clearance * 1000, 2), "intersects": bool(result.intersects)}
    return out


def evaluate(item):
    index, row, region = item
    target = P0 + row[:3]
    R = tk.euler_R(row[3:]) @ R0
    q = Q0.copy()
    qs = []
    for k in range(1, 31):
        q, ep, er, _md, _cond = tk.local_ik(
            q, P0 + (k / 30) * (target - P0), R, steps=10, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-5
        )
        if ep > 3e-3 or er > 3e-3:
            return {"index": index, "region": region, "reachable": False, "target": row.tolist()}
        qs.append(q.copy())
    mid = fine(qs[len(qs) // 2])
    end = fine(qs[-1])
    mins = {}
    intersects = False
    for label, data in (("mid", mid), ("end", end)):
        for pair, value in data.items():
            mins[f"{label}:{pair}"] = value["mm"]
            intersects = intersects or value["intersects"]
    return {
        "index": index,
        "region": region,
        "reachable": True,
        "intersects": bool(intersects),
        "min_mm": min(mins.values()),
        "min_label": min(mins, key=mins.get),
        "below_15": bool(min(mins.values()) < 15.0),
        "mid": mid,
        "end": end,
        "target": row.tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=str(ROOT / "scripts" / "ranger_cr10" / "full_target_pool.npz"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "stage415" / "pool_fine_validation.json"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    pool = np.load(args.pool)
    targets, regions = pool["targets"], pool["regions"]
    items = [(i, targets[i], str(regions[i])) for i in range(len(targets))]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork"), initializer=init_worker
    ) as executor:
        results = list(executor.map(evaluate, items, chunksize=4))
    reachable = [r for r in results if r["reachable"]]
    intersecting = [r for r in reachable if r["intersects"]]
    below = [r for r in reachable if r["below_15"]]
    per_region = {}
    for name in ws.FULL_REGION_NAMES:
        subset = [r for r in reachable if r["region"] == name]
        per_region[name] = {
            "reachable": len(subset),
            "intersects": sum(1 for r in subset if r["intersects"]),
            "below_15mm": sum(1 for r in subset if r["below_15"]),
            "min_mm": min((r["min_mm"] for r in subset), default=None),
        }
    pair_worst = {}
    for r in reachable:
        if r["min_mm"] < pair_worst.get(r["min_label"], 1e9):
            pair_worst[r["min_label"]] = r["min_mm"]
    report = {
        "pool": args.pool,
        "n": len(results),
        "reachable": len(reachable),
        "unreachable": len(results) - len(reachable),
        "intersecting": len(intersecting),
        "below_15mm": len(below),
        "min_mm": min((r["min_mm"] for r in reachable), default=None),
        "per_region": per_region,
        "worst_per_pair": pair_worst,
        "note": "mid = path midpoint, end = endpoint; pairs Link2-base/Link3-Link5/Link4-Link6; 15 mm threshold",
        "rows": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("n", "reachable", "unreachable", "intersecting", "below_15mm", "min_mm")}, indent=1))
    print(json.dumps(per_region, indent=1))


if __name__ == "__main__":
    main()
