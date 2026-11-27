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

"""Build the pre-validated Stage 4.15 target pool.

Each region is sampled at the requested ratio (20/30/20/30); a candidate is kept only when
continuous IK from the centered default posture reaches it (position <= 3 mm, rotation
<= 3 mrad) and the minimum joint-limit slack is at least 0.05 rad. The pool therefore cannot
contain the unreachable corners found by the random region validation, while still covering
the measured low / mid / transition / high boxes.

Output (next to ``workspace_limits.py``): ``full_target_pool.npz`` with
``targets`` (N x 6: x, y, z, roll, pitch, yaw as offsets/radians from the default) and
``regions`` (N region names).

Run:
    python scripts/ranger_cr10/build_full_target_pool.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=str(HERE / "full_target_pool.npz"))
ap.add_argument("--counts", type=int, nargs=4, default=[320, 480, 320, 480])
ap.add_argument("--seed", type=int, default=415)
ap.add_argument("--min-slack", type=float, default=0.05)
args = ap.parse_args()

Q0 = np.asarray(ws.STAGE415_DEFAULT_Q)
T0 = tk.fk(Q0)
P0, R0 = T0[:3, 3], T0[:3, :3]
rng = np.random.default_rng(args.seed)

rows = []
regions = []
stats = {}
for name, box, count in zip(ws.FULL_REGION_NAMES, ws.FULL_REGIONS, args.counts):
    accepted = 0
    attempts = 0
    while accepted < count and attempts < count * 20:
        attempts += 1
        off = np.array([rng.uniform(*box[a]) for a in ("pos_x", "pos_y", "pos_z")])
        rpy = np.array([rng.uniform(*box[a]) for a in ("roll", "pitch", "yaw")])
        R = tk.euler_R(rpy) @ R0
        target = P0 + off
        q = Q0.copy()
        ok = True
        for k in range(1, 31):
            q, ep, er, _md, _cond = tk.local_ik(
                q, P0 + (k / 30) * (target - P0), R, steps=10, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-5
            )
            if ep > 3e-3 or er > 3e-3:
                ok = False
                break
        if not ok:
            continue
        slack = float(np.min(np.minimum(q - tk.LIMITS[:, 0], tk.LIMITS[:, 1] - q)))
        if slack < args.min_slack:
            continue
        rows.append(np.concatenate([off, rpy]))
        regions.append(name)
        accepted += 1
        if accepted % 100 == 0:
            print(f"{name}: {accepted}/{count} ({attempts} attempts)", flush=True)
    stats[name] = {"accepted": accepted, "attempts": attempts, "ratio": accepted / attempts}

targets = np.asarray(rows, dtype=np.float64)
labels = np.asarray(regions)
np.savez_compressed(args.out, targets=targets, regions=labels)
meta = {
    "default_q": Q0.tolist(),
    "default_tcp": P0.tolist(),
    "counts": dict(zip(ws.FULL_REGION_NAMES, args.counts)),
    "min_slack_rad": args.min_slack,
    "acceptance": stats,
    "pool_size": len(targets),
    "out": args.out,
}
Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
