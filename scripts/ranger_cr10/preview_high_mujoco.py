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

"""Preview the +0.60 m high-task policy in MuJoCo on the new default pose.

The deployment entry assumes the 4.10 default posture, TCP and action offset. This wrapper
applies the new default pose from `workspace_limits` at runtime -- without editing the deploy
script, the default `config.yaml` or the MuJoCo XML:

* the model's ``home`` keyframe is patched so the arm starts at ``NEW_DEFAULT_Q`` and the arm
  position actuators start at the same target;
* ``ranger_policy.ARM_DEFAULT`` (observation joint offset and action target offset) and the
  TCP default used by ``ee_command_from_offset`` become ``NEW_DEFAULT_Q`` / ``NEW_TCP_POS``;
* the deploy module's imported copies of the same constants are replaced;
* the high keyboard profile ``4.14_high`` (the trained high box) is used by
  ``config_high060.yaml``.

Run interactively (needs a display; keep the terminal focused):
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/preview_high_mujoco.py
    # highest coarse-success checkpoint instead of the balanced one:
    ... preview_high_mujoco.py --policy <...>/model_8000.pt
    # headless smoke:
    ... preview_high_mujoco.py --headless --duration 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"
sys.path.insert(0, str(DEPLOY))
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))

import workspace_limits as ws  # noqa: E402

NEW_Q = np.asarray(ws.NEW_DEFAULT_Q, dtype=np.float64)
NEW_TCP = np.asarray(ws.NEW_DEFAULT_TCP_POS, dtype=np.float64)

import mujoco  # noqa: E402

# The deploy resets to the model's "home" keyframe before creating the policy; replace the
# arm entries there so the first observation is the posture the policy was trained on.
_orig_reset = mujoco.mj_resetDataKeyframe


def _patched_reset(model, data, key_id):
    _orig_reset(model, data, key_id)
    for i, value in enumerate(NEW_Q, 1):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        data.qpos[model.jnt_qposadr[joint]] = value
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"cr10_joint{i}_pos")
        if actuator >= 0:
            data.ctrl[actuator] = value
    mujoco.mj_forward(model, data)


mujoco.mj_resetDataKeyframe = _patched_reset

import ranger_policy as rp  # noqa: E402

rp.ARM_DEFAULT = NEW_Q.copy()
rp.TCP_DEFAULT_POS_B = NEW_TCP.copy()

import ranger_cr10_deploy as dep  # noqa: E402

dep.ARM_DEFAULT = NEW_Q.copy()
dep.TCP_DEFAULT_POS_B = NEW_TCP.copy()
dep.TCP_DEFAULT_QUAT_B = rp.TCP_DEFAULT_QUAT_B

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--policy", default=None, help="override the config's checkpoint")
ap.add_argument("--config", default="config_high060.yaml")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--duration", type=float, default=0.0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--demo", choices=("high",), default=None,
                help="scripted high-target timeline: Z -> +0.40..+0.60, X -> +0.20, Pitch -> +30 deg")
args, extra = ap.parse_known_args()

argv = sys.argv[:1] + ["--config", args.config, "--device", args.device]
if args.policy:
    argv += ["--policy", args.policy]
if args.headless:
    argv += ["--headless"]
if args.no_filter:
    argv += ["--no-filter"]
if args.duration:
    argv += ["--duration", str(args.duration)]
argv += extra
if args.demo and "--script" not in argv:
    argv += ["--script", args.demo]
# A scripted high-target timeline, so the viewer can be watched without touching the keys.
# The first Z press clamps the target to the profile's +0.40 lower edge, then the hold walks
# it towards +0.60; X walks to +0.20; Y clamps to -0.10; six "4" presses give Pitch +30 deg.
_orig_build_script = dep.build_script


def _build_script(name):
    if name == "high":
        events = [
            # "u" is Z+, "i" is X+, "l" is Y+; the first Z press clamps the target to
            # +0.40, the hold walks it to the +0.60 edge.
            (0.0, "press", "u"), (2.5, "release", "u"),
            (2.6, "press", "i"), (4.1, "release", "i"),
            (4.3, "press", "l"), (4.5, "release", "l"),
        ]
        for k in range(6):
            t = 4.7 + k * 0.25
            events += [(t, "press", "4"), (t + 0.1, "release", "4")]
        return events
    return _orig_build_script(name)


dep.build_script = _build_script
sys.argv = argv

print(f"preview default q {NEW_Q.tolist()}")
print(f"preview default TCP {NEW_TCP.tolist()}  profile 4.14_high")
dep.main()
