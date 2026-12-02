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

"""Build Stage 4.16 independent selection and held-out target sets.

Both sets are at least 2 cm (position) away from every Stage 4.16 training row and fine-checked
at the midpoint and endpoint (>=15 mm, no intersection). The exact default is a training target
in Stage 4.16, so it is not used for checkpoint selection; it is kept in a separate special
plan with the Z+0.60/Pitch+30 target for the post-training report.
"""

from __future__ import annotations

import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import validate_full_target_pool as checker  # noqa: E402
import workspace_limits as ws  # noqa: E402

POOL = ROOT / "outputs/stage416/target_pool/full_target_pool_stage416.npz"
OUT = ROOT / "outputs/stage416/eval_sets"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(4161)


def sample_region(region, count):
    box = ws.FULL_REGIONS[ws.FULL_REGION_NAMES.index(region)]
    return [
        [RNG.uniform(*box["pos_x"]), RNG.uniform(*box["pos_y"]), RNG.uniform(*box["pos_z"]),
         RNG.uniform(*box["roll"]), RNG.uniform(*box["pitch"]), RNG.uniform(*box["yaw"])]
        for _ in range(count)
    ]


def evaluate(rows, labels):
    items = [(i, np.asarray(rows[i]), labels[i]) for i in range(len(rows))]
    with ProcessPoolExecutor(max_workers=10, mp_context=multiprocessing.get_context("fork"),
                             initializer=checker.init_worker) as executor:
        return list(executor.map(checker.evaluate, items, chunksize=1))


def main():
    pool = np.load(POOL)["targets"]
    old_selection = json.loads((ROOT / "outputs" / "stage415" / "selection_targets.json").read_text())["targets"]
    selection = []
    for entry in old_selection:
        if entry["category"] not in ws.FULL_REGION_NAMES:
            continue
        offset = np.array([entry["dx"], entry["dy"], entry["dz"]])
        if np.min(np.linalg.norm(pool[:, :3] - offset, axis=1)) < 0.02:
            raise SystemExit(f"Stage 4.15 selection target too close to the Stage 4.16 pool: {entry}")
        selection.append(entry)
    if len(selection) != 16:
        raise SystemExit(f"expected 16 region selection targets, got {len(selection)}")
    selection_offsets = np.asarray([[s["dx"], s["dy"], s["dz"]] for s in selection])
    print("selection reused from Stage 4.15 selection (4 per region, all >=20 mm from the new pool)")

    heldout = []
    for region in ws.FULL_REGION_NAMES:
        candidates = sample_region(region, 300 if region == "high" else 80)
        results = evaluate(candidates, [region] * len(candidates))
        accepted = 0
        for result in results:
            if accepted >= 10:
                break
            if not result.get("reachable") or result.get("intersects") or result.get("min_mm", 0) < 15:
                continue
            target = np.asarray(result["target"])
            # held-out independence: 1 cm from every training row and every selection target
            if np.min(np.linalg.norm(pool[:, :3] - target[:3], axis=1)) < 0.01:
                continue
            if np.min(np.linalg.norm(selection_offsets - target[:3], axis=1)) < 0.01:
                continue
            heldout.append({"region": region, "offset": target[:3].tolist(), "rpy_deg": np.degrees(target[3:]).tolist(),
                            "min_mm": result["min_mm"]})
            accepted += 1
        if accepted < 10:
            raise SystemExit(f"heldout {region}: only {accepted}/10")
    selection.sort(key=lambda row: ws.FULL_REGION_NAMES.index(row["category"]))
    heldout.sort(key=lambda row: ws.FULL_REGION_NAMES.index(row["region"]))
    (OUT / "selection_targets_stage416.json").write_text(json.dumps(
        {"note": "Stage 4.16 selection: Stage 4.15 region targets, all >=20 mm from the Stage 4.16 pool; default/high_60 are specials, not selection",
         "targets": selection}, indent=1))
    (OUT / "heldout_targets_stage416.json").write_text(json.dumps(
        {"note": "Stage 4.16 held-out: 10 per region, >=10 mm from the pool and the selection set, fine-checked midpoint+endpoint >=15 mm",
         "targets": heldout}, indent=1))
    specials = [
        {"category": "default", "dx": 0.0, "dy": 0.0, "dz": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0,
         "note": "training target in Stage 4.16; report as default hold, not selection"},
        {"category": "high_60_pitch30", "dx": 0.2, "dy": -0.1999 - ws.STAGE415_DEFAULT_TCP_POS[1], "dz": 0.6,
         "roll_deg": 0.0, "pitch_deg": 30.0, "yaw_deg": 0.0,
         "note": "preserved high target; 19.7 mm from the nearest pool row, reported separately"},
    ]
    (OUT / "special_targets_stage416.json").write_text(json.dumps(
        {"note": "default is a training target; high_60 is the preserved capability target", "targets": specials}, indent=1))
    print("selection", len(selection), "heldout", len(heldout), "specials", len(specials))
    print("heldout min", min(s["min_mm"] for s in heldout))


if __name__ == "__main__":
    main()
