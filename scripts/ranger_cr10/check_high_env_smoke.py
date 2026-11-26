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

"""Stage 4.14: smoke test for ``RANGER-CR10-TELEOP-HIGH``.

Answers, from the running env, the questions the interface must keep:

* the action is 8-D and the policy observation is 117-D (the frozen interface);
* the sampled command offsets stay inside ``workspace_limits.HIGH_BOX_410`` and a share of
  them come from the replay box, so the original workspace is still in the mixture;
* 20 zero-action steps produce no NaN and no termination;
* the PPO runner config resolves and carries a distinct experiment name.

Run:
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_high_env_smoke.py --out outputs/stage414_high
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="outputs/stage414_high")
ap.add_argument("--num_envs", type=int, default=8)
ap.add_argument("--steps", type=int, default=20)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_high_env_cfg import (  # noqa: E402
    RangerCr10TeleopHighEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_env_cfg import ws  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

cfg = RangerCr10TeleopHighEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.observations.policy.enable_corruption = False

torch.manual_seed(0)
env = gym.make("RANGER-CR10-TELEOP-HIGH", cfg=cfg)
u = env.unwrapped
obs, _ = env.reset()

cmd = u.command_manager.get_term("ee_pose")
term = cmd.cfg
robot = u.scene["robot"]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
default_q = robot.data.default_joint_pos[0, arm_ids].detach().cpu().numpy()
default_check = {
    "asset_default_joint_pos": [float(v) for v in default_q],
    "expected_new_q": list(ws.NEW_DEFAULT_Q),
    "matches_new_q": bool(np.allclose(default_q, ws.NEW_DEFAULT_Q, atol=1e-5)),
    "command_default_pos_b": [float(v) for v in term.default_pos_b],
    "expected_tcp": list(ws.NEW_DEFAULT_TCP_POS),
    "tcp_matches": bool(np.allclose(term.default_pos_b, ws.NEW_DEFAULT_TCP_POS, atol=1e-6)),
    "reset_joint_scale": list(u.cfg.events.reset_robot_joints.params["position_range"]),
}
box = ws.HIGH_BOX_060
axes = ("pos_x", "pos_y", "pos_z", "roll", "pitch", "yaw")

# Collect all sampled commands across several resamples: resampling only happens on a timer,
# so drive `_resample_command` directly rather than waiting 4-8 s of sim time.
all_samples = []
all_offsets = []
for _ in range(40):
    ids = torch.arange(args.num_envs, device=u.device)
    cmd._resample_command(ids)
    all_offsets.append(cmd.pose_command_b[:, :3].clone())
    all_samples.append(cmd.pose_command_b.clone())
offsets = torch.cat(all_offsets, dim=0)

default_pos = torch.tensor(term.default_pos_b, device=u.device, dtype=torch.float32)
offsets_np = (offsets - default_pos).cpu().numpy()

inside_high = np.ones(len(offsets_np), dtype=bool)
replay_hit = np.zeros(len(offsets_np), dtype=bool)
for k, axis in enumerate(("pos_x", "pos_y", "pos_z")):
    inside_high &= (offsets_np[:, k] >= box[axis][0] - 1e-6) & (offsets_np[:, k] <= box[axis][1] + 1e-6)
    replay_hit |= (offsets_np[:, k] < box[axis][0] - 1e-6) | (offsets_np[:, k] > box[axis][1] + 1e-6)

# replay off
replay_kwargs = ws.as_ranges_kwargs(ws.REPLAY_BOX_060)
inside_replay = np.ones(len(offsets_np), dtype=bool)
for k, axis in enumerate(("pos_x", "pos_y", "pos_z")):
    inside_replay &= (offsets_np[:, k] >= replay_kwargs[axis][0] - 1e-6) & (
        offsets_np[:, k] <= replay_kwargs[axis][1] + 1e-6
    )

zero_action = torch.zeros(args.num_envs, 8, device=u.device)
rewards = []
nan = False
terminated_any = False
for _ in range(args.steps):
    obs, rew, done, truncated, _info = env.step(zero_action)
    rewards.append(float(rew.mean().item()))
    obs_tensor = obs["policy"] if isinstance(obs, dict) else obs
    nan = nan or bool((~torch.isfinite(obs_tensor)).any().item()) or not np.isfinite(rew.cpu().numpy()).all()
    terminated_any = terminated_any or bool(done.any().item()) or bool(truncated.any().item())

import importlib  # noqa: E402

runner_cfg = gym.spec("RANGER-CR10-TELEOP-HIGH").kwargs["rsl_rl_cfg_entry_point"]
module_name, class_name = runner_cfg.split(":")
runner_cls = getattr(importlib.import_module(module_name), class_name)
runner_obj = runner_cls()

report = {
    "env_id": "RANGER-CR10-TELEOP-HIGH",
    "num_envs": args.num_envs,
    "action_dim": int(u.action_manager.total_action_dim),
    "policy_obs_dim": int(obs["policy"].shape[-1]) if isinstance(obs, dict) else int(obs.shape[-1]),
    "obs_groups": list(obs.keys()) if isinstance(obs, dict) else None,
    "command_ranges": {axis: list(getattr(term.ranges, axis)) for axis in axes},
    "limit_ranges": {axis: list(getattr(term.limit_ranges, axis)) for axis in axes},
    "replay_ranges": {axis: list(getattr(term.replay_ranges, axis)) for axis in axes},
    "replay_ratio": float(term.replay_ratio),
    "curriculum_enabled": bool(term.curriculum_enabled),
    "reach_filter": bool(getattr(term, "reach_filter", False)),
    "stages": list(term.stage_names),
    "default_pose_check": default_check,
    "samples": int(len(offsets_np)),
    "inside_high_box_fraction": float(inside_high.mean()),
    "outside_high_box_fraction": float((~inside_high).mean()),
    "outside_but_inside_replay_fraction": float(((~inside_high) & inside_replay).mean()),
    "z_offset": {
        "min": float(offsets_np[:, 2].min()),
        "max": float(offsets_np[:, 2].max()),
        "fraction_above_040": float((offsets_np[:, 2] > 0.40).mean()),
    },
    "steps": args.steps,
    "zero_action_reward_mean": float(np.mean(rewards)),
    "nan": bool(nan),
    "termination_or_timeout": bool(terminated_any),
    "ppo_runner_cfg": {"entry": runner_cfg, "experiment_name": str(runner_obj.experiment_name)},
    "ppo_max_iterations": int(runner_obj.max_iterations),
    "ppo_num_steps_per_env": int(runner_obj.num_steps_per_env),
    "ppo_actor_hidden": list(runner_obj.actor.hidden_dims),
    "ppo_critic_hidden": list(runner_obj.critic.hidden_dims),
}

os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, "high_env_smoke.json")
with open(path, "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps(report, indent=1))
print(f"wrote {path}")

env.close()
