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

"""Smoke test for the Stage 4.15 `RANGER-CR10-TELEOP-FULL` env.

Checks the authored posture/TCP, the 8-D/117-D interface, the four-region sampling
proportions and 20 zero-action steps (NaN/termination). No policy quality is claimed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage415")
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--steps", type=int, default=20)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_env_cfg import ws  # noqa: E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_full_env_cfg import (  # noqa: E402
    RangerCr10TeleopFullEnvCfg,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
cfg = RangerCr10TeleopFullEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.observations.policy.enable_corruption = False
torch.manual_seed(0)
env = gym.make("RANGER-CR10-TELEOP-FULL", cfg=cfg)
u = env.unwrapped
obs, _ = env.reset()
robot = u.scene["robot"]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
default_q = robot.data.default_joint_pos[0, arm_ids].detach().cpu().numpy()
cmd = u.command_manager.get_term("ee_pose")
term = cmd.cfg

# Sample many commands without waiting for the 4-8 s timer.
offsets = []
for _ in range(40):
    ids = torch.arange(args.num_envs, device=u.device)
    cmd._resample_command(ids)
    offsets.append(cmd.pose_command_b[:, :3].clone())
offsets = torch.cat(offsets, dim=0)
default_pos = torch.tensor(term.default_pos_b, device=u.device, dtype=torch.float32)
off = (offsets - default_pos).cpu().numpy()

region_masks = {}
for name, box in zip(ws.FULL_REGION_NAMES, ws.FULL_REGIONS):
    inside = np.ones(len(off), dtype=bool)
    for k, axis in enumerate(("pos_x", "pos_y", "pos_z")):
        inside &= (off[:, k] >= box[axis][0] - 1e-6) & (off[:, k] <= box[axis][1] + 1e-6)
    region_masks[name] = inside
any_region = np.zeros(len(off), dtype=bool)
for mask in region_masks.values():
    any_region |= mask

nan = False
terminated = False
zero = torch.zeros(args.num_envs, 8, device=u.device)
for _ in range(args.steps):
    obs, rew, done, truncated, _info = env.step(zero)
    obs_t = obs["policy"] if isinstance(obs, dict) else obs
    nan = nan or bool((~torch.isfinite(obs_t)).any().item())
    terminated = terminated or bool(done.any().item()) or bool(truncated.any().item())

report = {
    "env_id": "RANGER-CR10-TELEOP-FULL",
    "num_envs": args.num_envs,
    "action_dim": int(u.action_manager.total_action_dim),
    "policy_obs_dim": int((obs["policy"] if isinstance(obs, dict) else obs).shape[-1]),
    "default_check": {
        "asset_default_q": [float(v) for v in default_q],
        "expected_q": list(ws.STAGE415_DEFAULT_Q),
        "matches": bool(np.allclose(default_q, ws.STAGE415_DEFAULT_Q, atol=1e-5)),
        "command_default_pos_b": [float(v) for v in term.default_pos_b],
        "expected_tcp": list(ws.STAGE415_DEFAULT_TCP_POS),
        "tcp_matches": bool(np.allclose(term.default_pos_b, ws.STAGE415_DEFAULT_TCP_POS, atol=1e-6)),
        "reset_joint_scale": list(u.cfg.events.reset_robot_joints.params["position_range"]),
    },
    "samples": int(len(off)),
    "regions": {
        name: {"count": int(mask.sum()), "fraction": float(mask.mean())} for name, mask in region_masks.items()
    },
    "in_any_region_fraction": float(any_region.mean()),
    "configured_ratios": {name: r for name, r in zip(ws.FULL_REGION_NAMES, ws.FULL_REGION_RATIOS)},
    "nan": bool(nan),
    "termination_or_timeout": bool(terminated),
}
os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, "full_env_smoke.json")
with open(path, "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps(report, indent=1))
print(f"wrote {path}")
env.close()
