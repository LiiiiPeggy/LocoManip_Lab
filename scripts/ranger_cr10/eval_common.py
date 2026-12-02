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

"""Small shared pieces of the Stage 4.15 fixed-test scripts.

The serial reference (``eval_full_checkpoints.py``) and the batched runner
(``eval_full_batched.py``) must use exactly the same target-plan semantics and error
definitions. This module holds only those two pieces; batching, rollout loops and CSV
schemas stay in the two scripts so their protocols remain independently readable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import teleop_kinematics as tk


def load_plan(path, root: Path):
    """Load ``category``/``region`` + offset/rpy targets in plan order.

    Accepts either ``{"dx","dy","dz","roll_deg","pitch_deg","yaw_deg"}`` (the selection
    format) or ``{"offset":[x,y,z],"rpy_deg":[r,p,y]}`` (the held-out format). The order is
    preserved because the raw JSONL and the per-episode grouping depend on it.
    """
    plan_path = Path(path)
    if not plan_path.is_absolute():
        plan_path = root / plan_path
    plan = []
    for entry in json.loads(plan_path.read_text())["targets"]:
        if "dx" in entry:
            dx, dy, dz = entry["dx"], entry["dy"], entry["dz"]
            roll, pitch, yaw = entry["roll_deg"], entry["pitch_deg"], entry["yaw_deg"]
        else:
            dx, dy, dz = entry["offset"]
            roll, pitch, yaw = entry["rpy_deg"]
        category = entry.get("category", entry.get("region"))
        if category is None:
            raise KeyError(f"plan entry has neither 'category' nor 'region': {entry}")
        plan.append((category, float(dx), float(dy), float(dz), float(roll), float(pitch), float(yaw)))
    return plan


def pose_error(target_pos, target_quat, actual_pos, actual_quat):
    """Position error in mm and orientation error in degrees, same formula as the report."""
    pos_vec = np.asarray(actual_pos, dtype=np.float64) - np.asarray(target_pos, dtype=np.float64)
    R_target = tk.quat_to_R(np.asarray(target_quat, dtype=np.float64))
    R_actual = tk.quat_to_R(np.asarray(actual_quat, dtype=np.float64))
    rot_vec = tk.log_R(R_target.T @ R_actual)
    return pos_vec, rot_vec, float(np.linalg.norm(pos_vec) * 1000.0), float(math.degrees(np.linalg.norm(rot_vec)))
