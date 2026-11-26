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

"""Fine-mesh collision check on the fixed-test evaluation trajectories.

The Isaac evaluation has self-collisions off, so its contact counters say nothing about
arm-arm clearance. This script reads the raw per-step joint positions saved by
``eval_high_checkpoints.py``, re-queries the original triangle meshes at every N-th step and
reports the minimum clearance per checkpoint / seed / target category.

Only the selected checkpoint iterations are processed so the run is affordable; every target
keeps its start, middle and end samples.

Run:
    MUJOCO_GL=egl python scripts/ranger_cr10/check_eval_fine.py \
        --raw "outputs/stage414_high/ppo_high060_10k_seed42/eval_shard*/checkpoint_eval_raw.jsonl" \
        --iterations 0 1000 5000 8000 9999 --every 5 --out outputs/stage414_high/ppo_high060_10k_seed42
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--raw", required=True, help="glob for checkpoint_eval_raw.jsonl files")
ap.add_argument("--iterations", type=int, nargs="+", required=True)
ap.add_argument("--every", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=6)
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
MESH_DIR = ROOT / "rangerboxcr10lidar_description/meshes/cr10_meshes"
FINE_PAIRS = (("Link2", "cr10_base_link"), ("Link3", "Link5"), ("Link4", "Link6"))
RAW = sorted(glob.glob(args.raw))
if not RAW:
    raise SystemExit(f"no raw files match {args.raw}")

_REF = {}
_MODEL = _DATA = None
_BID = {}


def _init():
    global _MODEL, _DATA, _BID
    import mujoco
    import trimesh
    from reference_geometry import MeshRef

    _MODEL = mujoco.MjModel.from_xml_path(str(ROOT / "mujoco/robots/ranger_cr10/scene.xml"))
    _DATA = mujoco.MjData(_MODEL)
    for name in ("Link2", "Link3", "Link4", "Link5", "Link6", "cr10_base_link"):
        mesh = trimesh.load(str(MESH_DIR / f"{name}.STL"), force="mesh", process=False)
        _REF[name] = MeshRef(np.asarray(mesh.vertices), np.asarray(mesh.faces), name)
        _BID[name] = mujoco.mj_name2id(
            _MODEL, mujoco.mjtObj.mjOBJ_BODY, name if name == "cr10_base_link" else f"cr10_{name}"
        )


def _check(row):
    import mujoco

    q = np.asarray(row["q"], dtype=float)
    mujoco.mj_resetDataKeyframe(_MODEL, _DATA, _MODEL.key("home").id)
    for i, value in enumerate(q, 1):
        joint = mujoco.mj_name2id(_MODEL, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        _DATA.qpos[_MODEL.jnt_qposadr[joint]] = value
    mujoco.mj_forward(_MODEL, _DATA)
    out = {}
    for a, b in FINE_PAIRS:
        Ra = _DATA.xmat[_BID[a]].reshape(3, 3)
        Rb = _DATA.xmat[_BID[b]].reshape(3, 3)
        result = _REF[a].closest_to_in_frame(
            _REF[b], Ra.T @ Rb, Ra.T @ (_DATA.xpos[_BID[b]] - _DATA.xpos[_BID[a]]), max_clearance=0.15
        )
        out[f"{a}-{b}"] = (round(float(result.clearance) * 1000.0, 2), bool(result.intersects))
    return out


def main():
    wanted = set(args.iterations)
    rows = []
    for path in RAW:
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if int(row["iteration"]) in wanted and int(row["step"]) % args.every == 0:
                    rows.append(row)
    print(f"{len(rows)} samples from {len(RAW)} raw files")

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=_init) as executor:
        results = list(executor.map(_check, rows, chunksize=4))

    per = defaultdict(list)
    for row, result in zip(rows, results):
        key = (int(row["iteration"]), int(row["seed"]), row["category"])
        per[key].append(result)

    summary = []
    for (iteration, seed, category), items in sorted(per.items()):
        mins = {}
        any_intersect = False
        for item in items:
            for pair, (mm, intersects) in item.items():
                any_intersect |= intersects
                mins[pair] = min(mins.get(pair, 1e9), mm)
        overall = 0.0 if any_intersect else min(mins.values())
        summary.append({
            "iteration": iteration,
            "seed": seed,
            "category": category,
            "samples": len(items),
            "min_clearance_mm": overall,
            "min_pair": min(mins, key=mins.get) if mins else None,
            "intersects": any_intersect,
            "pairs": {pair: {"min_mm": mm} for pair, mm in mins.items()},
        })

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoint_fine_collision.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out_dir / 'checkpoint_fine_collision.json'}")
    for row in summary:
        print(row["iteration"], row["seed"], row["category"], row["min_clearance_mm"], row["min_pair"], row["intersects"])


if __name__ == "__main__":
    main()
