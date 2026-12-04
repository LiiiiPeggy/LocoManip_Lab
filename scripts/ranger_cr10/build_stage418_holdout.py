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

"""Build the Stage 4.18 **final-only** hold-out set (40 targets).

This set is generated now and must NOT be read or evaluated by any Stage 4.17 short
ablation or checkpoint selection. It is independent of:
  * the Stage 4.16 training pool (position distance >= 1 cm),
  * the Stage 4.16 selection set (1 cm),
  * the Stage 4.16/4.15 held-out sets (1 cm).
It covers 8 targets in each of low/mid/transition/high plus 8 near-default targets, and
records 8 chassis-linked evaluation commands for the final acceptance protocol. Every target
is fine-screened at the path midpoint and endpoint (>=15 mm, no intersection).

Output: scripts/ranger_cr10/stage418_holdout_FINAL_ONLY.json (versioned; FINAL ONLY).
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
SELECTION = ROOT / "outputs/stage416/eval_sets/selection_targets_stage416.json"
OLD_HELDOUT = ROOT / "outputs/stage416/eval_sets/heldout_targets_stage416.json"
OUT = ROOT / "scripts" / "ranger_cr10" / "stage418_holdout_FINAL_ONLY.json"
RNG = np.random.default_rng(4180)


def sample_region(region, count):
    box = ws.FULL_REGIONS[ws.FULL_REGION_NAMES.index(region)]
    return [[RNG.uniform(*box["pos_x"]), RNG.uniform(*box["pos_y"]), RNG.uniform(*box["pos_z"]),
             RNG.uniform(*box["roll"]), RNG.uniform(*box["pitch"]), RNG.uniform(*box["yaw"])] for _ in range(count)]


def sample_default(count):
    rows = []
    for _ in range(count):
        radius = RNG.uniform(0.015, 0.04)
        direction = RNG.normal(size=3)
        direction /= np.linalg.norm(direction)
        offset = direction * radius
        rows.append([*offset, *np.radians(RNG.uniform(-6.0, 6.0, size=3))])
    return rows


def evaluate(rows, labels):
    items = [(i, np.asarray(rows[i]), labels[i]) for i in range(len(rows))]
    with ProcessPoolExecutor(max_workers=10, mp_context=multiprocessing.get_context("fork"),
                             initializer=checker.init_worker) as executor:
        return list(executor.map(checker.evaluate, items, chunksize=1))


def main():
    pool = np.load(POOL)["targets"][:, :3]
    blocked = []
    for path in (SELECTION, OLD_HELDOUT):
        for row in json.loads(path.read_text())["targets"]:
            off = row.get("offset", [row.get("dx"), row.get("dy"), row.get("dz")])
            blocked.append(np.asarray(off, dtype=np.float64))
    blocked = np.asarray(blocked)
    targets = []
    for region in ws.FULL_REGION_NAMES:
        candidates = sample_region(region, 25)
        results = evaluate(candidates, [region] * len(candidates))
        accepted = 0
        for result in results:
            if accepted >= 8:
                break
            if not result.get("reachable") or result.get("intersects") or result.get("min_mm", 0) < 15:
                continue
            t = np.asarray(result["target"])
            if np.min(np.linalg.norm(pool - t[:3], axis=1)) < 0.01:
                continue
            if blocked.size and np.min(np.linalg.norm(blocked - t[:3], axis=1)) < 0.01:
                continue
            targets.append({"category": region, "dx": float(t[0]), "dy": float(t[1]), "dz": float(t[2]),
                            "roll_deg": math.degrees(t[3]), "pitch_deg": math.degrees(t[4]),
                            "yaw_deg": math.degrees(t[5]), "min_mm": result["min_mm"]})
            accepted += 1
        if accepted < 8:
            raise SystemExit(f"{region}: only {accepted}/8")
    candidates = sample_default(150)
    results = evaluate(candidates, ["default"] * len(candidates))
    accepted = 0
    for result in results:
        if accepted >= 8:
            break
        if not result.get("reachable") or result.get("intersects") or result.get("min_mm", 0) < 15:
            continue
        t = np.asarray(result["target"])
        if np.min(np.linalg.norm(pool - t[:3], axis=1)) < 0.01:
            continue
        if blocked.size and np.min(np.linalg.norm(blocked - t[:3], axis=1)) < 0.01:
            continue
        targets.append({"category": "default", "dx": float(t[0]), "dy": float(t[1]), "dz": float(t[2]),
                        "roll_deg": math.degrees(t[3]), "pitch_deg": math.degrees(t[4]),
                        "yaw_deg": math.degrees(t[5]), "min_mm": result["min_mm"]})
        accepted += 1
    if accepted < 8:
        raise SystemExit(f"default: only {accepted}/8")
    targets.sort(key=lambda row: (*ws.FULL_REGION_NAMES, "default").index(row["category"]))
    report = {
        "usage": "FINAL ONLY - do not read/evaluate in Stage 4.17 ablations or checkpoint selection",
        "stage": "4.18",
        "targets": targets,
        "n": len(targets),
        "min_mm": min(t["min_mm"] for t in targets),
        "chassis_protocol": {
            "note": "final acceptance: run 8 of these targets with a nonzero base command; targets and commands are fixed here and must not be used for selection",
            "commands": [
                {"target_index": i, "vx": vx, "wz": wz}
                for i, (vx, wz) in zip((0, 5, 10, 15, 20, 25, 30, 35), ((0.1, 0.0), (0.0, 0.1), (-0.1, 0.0), (0.0, -0.1), (0.1, 0.1), (-0.1, 0.1), (0.1, -0.1), (-0.1, -0.1)))
            ],
        },
    }
    OUT.write_text(json.dumps(report, indent=1))
    print("wrote", OUT, "n", len(targets), "min_mm", report["min_mm"])
    print({c: sum(1 for t in targets if t["category"] == c) for c in (*ws.FULL_REGION_NAMES, "default")})


if __name__ == "__main__":
    main()
