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

"""Build and fine-screen the Stage 4.16 target pool.

Starts from the 1,597 Stage 4.15 pool rows that already passed the full fine check, fills the
one mid and two transition holes with new continuous-IK targets, and adds a 160-row default
neighbourhood quota (exact default + small X/Y/Z and RPY offsets). Every new row is checked on
the fine mesh at the midpoint and endpoint; the Stage 4.15 pool and training are untouched.

Outputs:
    outputs/stage416/target_pool/full_target_pool_stage416.npz
    outputs/stage416/target_pool/full_target_pool_stage416.json
"""

from __future__ import annotations

import hashlib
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

OUT = ROOT / "outputs" / "stage416" / "target_pool"
OUT.mkdir(parents=True, exist_ok=True)
STAGE415_VALIDATION = ROOT / "outputs" / "stage415" / "pool_fine_validation.json"
RNG = np.random.default_rng(416)


def candidate_rows():
    rows, labels = [], []
    # one mid + two transition replacements (the three Stage 4.15 fine failures)
    for region, needed in (("mid", 1), ("transition", 2)):
        box = ws.FULL_REGIONS[ws.FULL_REGION_NAMES.index(region)]
        for _ in range(needed * 40):
            rows.append([
                RNG.uniform(*box["pos_x"]), RNG.uniform(*box["pos_y"]), RNG.uniform(*box["pos_z"]),
                RNG.uniform(*box["roll"]), RNG.uniform(*box["pitch"]), RNG.uniform(*box["yaw"]),
            ])
            labels.append(region)
    # default neighbourhood: exact default, near ring and a wider ring
    rows.append([0.0] * 6)
    labels.append("default")
    for _ in range(60):
        rows.append([
            RNG.uniform(-0.02, 0.02), RNG.uniform(-0.02, 0.02), RNG.uniform(-0.02, 0.02),
            *np.radians(RNG.uniform(-3.0, 3.0, size=3)),
        ])
        labels.append("default")
    for _ in range(400):
        rows.append([
            RNG.uniform(-0.04, 0.04), RNG.uniform(-0.04, 0.04), RNG.uniform(-0.04, 0.04),
            *np.radians(RNG.uniform(-6.0, 6.0, size=3)),
        ])
        labels.append("default")
    return np.asarray(rows, dtype=np.float64), labels


def main():
    stage415 = json.loads(STAGE415_VALIDATION.read_text())
    safe = []
    for row in stage415["rows"]:
        if row["reachable"] and not row["intersects"] and row["min_mm"] >= 15.0:
            safe.append({"target": row["target"], "region": row["region"], "source": f"stage415_{row['index']}"})
    print(f"safe Stage 4.15 rows: {len(safe)}")
    missing = {name: 0 for name in ws.FULL_REGION_NAMES}
    for row in safe:
        missing[row["region"]] += 1
    for name, target_count in zip(ws.FULL_REGION_NAMES, (320, 480, 320, 480)):
        missing[name] = target_count - missing[name]
    print("fill counts", missing)

    rows, labels = candidate_rows()
    items = [(i, rows[i], labels[i]) for i in range(len(rows))]
    with ProcessPoolExecutor(
        max_workers=10, mp_context=multiprocessing.get_context("fork"), initializer=checker.init_worker
    ) as executor:
        results = list(executor.map(checker.evaluate, items, chunksize=1))
    accepted_replacements, accepted_default = [], []
    replacement_needed = {"mid": 1, "transition": 2}
    default_needed = 160
    for result in results:
        if not result.get("reachable") or result.get("intersects") or result.get("min_mm", 0.0) < 15.0:
            continue
        region = result["region"]
        entry = {"target": result["target"], "region": region, "source": "stage416_new",
                 "min_mm": result["min_mm"], "min_label": result["min_label"]}
        if region == "default" and len(accepted_default) < default_needed:
            accepted_default.append(entry)
        elif region in replacement_needed and replacement_needed[region] > 0:
            accepted_replacements.append(entry)
            replacement_needed[region] -= 1
        if len(accepted_default) >= default_needed and all(v == 0 for v in replacement_needed.values()):
            break
    print("replacement", {r: sum(1 for e in accepted_replacements if e["region"] == r) for r in ws.FULL_REGION_NAMES},
          "default", len(accepted_default))
    if len(accepted_default) < default_needed or any(v > 0 for v in replacement_needed.values()):
        raise SystemExit(f"not enough safe candidates: default {len(accepted_default)}/{default_needed}, "
                         f"missing {replacement_needed}")
    # exact default must be first default row; candidate_rows put it first, and it passed
    pool_rows = [row["target"] for row in safe] + [row["target"] for row in accepted_replacements] + [row["target"] for row in accepted_default]
    regions = [row["region"] for row in safe] + [row["region"] for row in accepted_replacements] + [row["region"] for row in accepted_default]
    sources = [row["source"] for row in safe] + [row["source"] for row in accepted_replacements] + [row["source"] for row in accepted_default]
    targets = np.asarray(pool_rows, dtype=np.float64)
    out_npz = OUT / "full_target_pool_stage416.npz"
    np.savez_compressed(out_npz, targets=targets, regions=np.asarray(regions), sources=np.asarray(sources))
    counts = {name: int(sum(1 for r in regions if r == name)) for name in (*ws.FULL_REGION_NAMES, "default")}
    report = {
        "pool": str(out_npz),
        "sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "rows": len(targets),
        "counts": counts,
        "ratios": {k: round(v / len(targets), 4) for k, v in counts.items()},
        "stage415_safe_reused": len(safe),
        "stage416_replacements": len(accepted_replacements),
        "default_quota": len(accepted_default),
        "new_rows_min_mm": min(e["min_mm"] for e in accepted_replacements + accepted_default),
        "screening": "continuous IK + fine midpoint/endpoint >=15 mm, no intersection; Stage 4.15 safe rows from the full fine validation",
        "default_offsets": [e["target"] for e in accepted_default[:3]],
    }
    (OUT / "full_target_pool_stage416.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
