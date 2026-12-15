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

"""Export the frozen Gate A Hybrid hulls into the body frames Isaac actually carries.

MuJoCo keeps fixed bodies (box, mount, lidar, d435, gripper, d455) separate; Isaac merges them
into `base_link` or `cr10_Link6`. This writes one compact JSON with each part's local hull, the
candidate Isaac body, and the constant rigid transform used when the source body is absent.

Run:
    python scripts/ranger_cr10/export_stage418_hybrid_geometry.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
_ARGV = sys.argv
sys.argv = [sys.argv[0]]
import validate_stage418_hybrid_gate_a as hg  # noqa: E402
sys.argv = _ARGV

OUT = ROOT / "source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/mdp/hybrid_geometry.json"

# Source MuJoCo body -> Isaac body that carries it when fixed joints are merged.
FALLBACK = {
    "box_link": "base_link",
    "cr10_base_link": "base_link",
    "lidar_link0": "base_link",
    "d435_link": "base_link",
    "gripper_base_link": "cr10_Link6",
    "d455_link": "cr10_Link6",
}

hg.set_q(np.array([0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]))


def frame(body: str):
    b = hg.bid[body]
    return hg.D.xmat[b].reshape(3, 3).copy(), hg.D.xpos[b].copy()


parts: dict[str, dict] = {}
for pa, pb, kind in hg.PAIRS:
    for part in (pa, pb):
        name = part["name"]
        if name in parts:
            continue
        source = part["body"]
        target = FALLBACK.get(source, source)
        rs, ps = frame(source)
        rt, pt = frame(target)
        parts[name] = {
            "source_body": source,
            "body": target,
            "group": part.get("mesh_name", name),
            "rel_R": (rt.T @ rs).tolist(),
            "rel_t": (rt.T @ (ps - pt)).tolist(),
            "points": np.round(np.asarray(part["local"], dtype=np.float64), 6).tolist(),
        }

pairs = [[pa["name"], pb["name"], kind] for pa, pb, kind in hg.PAIRS]
payload = {"default_q": [0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329],
           "margin": 0.015, "parts": parts, "pairs": pairs}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, separators=(",", ":")))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB), parts {len(parts)}, pairs {len(pairs)}")
