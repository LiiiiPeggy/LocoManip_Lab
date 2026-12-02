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

"""Smoke test for the Stage 4.16 precision env.

Checks the reset q against the authored default (the q1 soft-limit clamp was the Stage 4.15
issue), soft==hard arm limits, 8-D/117-D interface, the Stage 4.16 pool composition (including
the default quota) and 20 zero-action steps for NaN/termination.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage416")
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--steps", type=int, default=20)
args = ap.parse_args()
app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_env_cfg import ws  # noqa: E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_precision_env_cfg import (  # noqa: E402
    RangerCr10TeleopPrecisionEnvCfg,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
cfg = RangerCr10TeleopPrecisionEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.observations.policy.enable_corruption = False
torch.manual_seed(0)
env = gym.make("RANGER-CR10-TELEOP-PRECISION", cfg=cfg)
u = env.unwrapped
obs, _ = env.reset()
robot = u.scene["robot"]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
reset_q = robot.data.joint_pos[0, arm_ids].detach().cpu().numpy()
default_q = robot.data.default_joint_pos[0, arm_ids].detach().cpu().numpy()
hard = robot.data.joint_pos_limits[0, arm_ids].detach().cpu().numpy()
soft = robot.data.soft_joint_pos_limits[0, arm_ids].detach().cpu().numpy()
cmd = u.command_manager.get_term("ee_pose")
term = cmd.cfg

pool = np.load(term.target_pool_path)
targets, regions = pool["targets"], pool["regions"]
default_distance = np.linalg.norm(targets[:, :3], axis=1)
pool_counts = {str(name): int((regions == name).sum()) for name in np.unique(regions)}

offsets = []
for _ in range(40):
    cmd._resample_command(torch.arange(args.num_envs, device=u.device))
    offsets.append(cmd.pose_command_b[:, :3].clone())
offsets = torch.cat(offsets, dim=0)
default_pos = torch.tensor(term.default_pos_b, device=u.device, dtype=torch.float32)
off = (offsets - default_pos).cpu().numpy()

nan = terminated = False
for _ in range(args.steps):
    obs, _rew, done, truncated, _ = env.step(torch.zeros(args.num_envs, 8, device=u.device))
    obs_t = obs["policy"] if isinstance(obs, dict) else obs
    nan = nan or bool((~torch.isfinite(obs_t)).any().item())
    terminated = terminated or bool(done.any().item()) or bool(truncated.any().item())

report = {
    "env_id": "RANGER-CR10-TELEOP-PRECISION",
    "action_dim": int(u.action_manager.total_action_dim),
    "policy_obs_dim": int((obs["policy"] if isinstance(obs, dict) else obs).shape[-1]),
    "reset_q": reset_q.tolist(),
    "default_q": default_q.tolist(),
    "expected_q": list(ws.STAGE415_DEFAULT_Q),
    "reset_q_matches_default": bool(np.allclose(reset_q, ws.STAGE415_DEFAULT_Q, atol=1e-5)),
    "default_q_matches_expected": bool(np.allclose(default_q, ws.STAGE415_DEFAULT_Q, atol=1e-5)),
    "soft_equals_hard": bool(np.allclose(soft, hard, atol=1e-5)),
    "arm_hard_limits": hard.tolist(),
    "arm_soft_limits": soft.tolist(),
    "default_tcp": [float(v) for v in term.default_pos_b],
    "pool": str(term.target_pool_path),
    "pool_counts": pool_counts,
    "pool_rows": int(len(targets)),
    "pool_default_fraction": float(np.mean(default_distance < 0.08)),
    "sampled_offsets_default_fraction": float(np.mean(np.linalg.norm(off, axis=1) < 0.08)),
    "nan": bool(nan),
    "termination_or_timeout": bool(terminated),
}
os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, "precision_env_smoke.json")
with open(path, "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps(report, indent=1))
print(f"wrote {path}")
env.close()
