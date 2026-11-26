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

"""Stage 4.14d: frozen `model_9999` on the new default pose and the +0.60 m band.

One env, headless. For a few fixed high targets (X offset, Z offset, Pitch) the command is
held, the policy runs for a settle window and a measurement window, and the TCP error, joint
tracking, base motion, terminations and non-wheel contacts are recorded. The policy was
trained on the 4.10 pose, so this is an out-of-distribution baseline for the fine-tune, not an
acceptance test.

Run:
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_high_policy_baseline.py --out outputs/stage414_high/high060_pitch30
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--checkpoint", default="models/ranger_cr10/model_9999.pt")
ap.add_argument("--out", default="outputs/stage414_high/high060_pitch30")
ap.add_argument("--settle-steps", type=int, default=30)
ap.add_argument("--measure-steps", type=int, default=60)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_high_env_cfg import (  # noqa: E402
    RangerCr10TeleopHighEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import (  # noqa: E402
    TCP_ANCHOR_BODY,
    tcp_pose_b,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402

NEW_Q = np.asarray(ws.NEW_DEFAULT_Q, dtype=float)
T0 = tk.fk(NEW_Q)
P0, R0 = T0[:3, 3], T0[:3, :3]

cfg = RangerCr10TeleopHighEnvCfg()
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 4.0
cfg.observations.policy.enable_corruption = False
cfg.commands.ee_pose.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.curriculum_enabled = False

torch.manual_seed(42)
np.random.seed(42)
env = gym.make("RANGER-CR10-TELEOP-HIGH", cfg=cfg)
u = env.unwrapped

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import yaml  # noqa: E402

ROOT_CKPT = os.path.join(ROOT, args.checkpoint)
with open(os.path.join(os.path.dirname(ROOT_CKPT), "params", "agent.yaml")) as handle:
    train_cfg = yaml.safe_load(handle)
train_cfg["device"] = str(u.device)
train_cfg["seed"] = 42
wrapper = RslRlVecEnvWrapper(env, clip_actions=train_cfg.get("clip_actions"))
runner = OnPolicyRunner(wrapper, train_cfg, log_dir=None, device=u.device)
runner.load(ROOT_CKPT)
policy = runner.get_inference_policy(device=u.device)

robot = u.scene["robot"]
contact_sensor = u.scene["contact_forces"]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
body_names = list(contact_sensor.body_names)
non_wheel = [i for i, name in enumerate(body_names) if not name.endswith("_wheel_link")]
term_names = list(u.termination_manager.active_terms)
cmd_term = u.command_manager.get_term("ee_pose")

obs, _ = wrapper.reset()
q_default_asset = robot.data.default_joint_pos[0, arm_ids].detach().cpu().numpy().copy()

TARGETS = (
    ("z0.40_p00_x0.20", 0.20, 0.40, 0.0),
    ("z0.50_p30_x0.20", 0.20, 0.50, 30.0),
    ("z0.60_p30_x0.20", 0.20, 0.60, 30.0),
    ("z0.60_pm30_x0.20", 0.20, 0.60, -30.0),
)

results = {}
for name, dx, dz, pitch in TARGETS:
    R = tk.euler_R((0.0, np.radians(pitch), 0.0)) @ R0
    target_b = torch.tensor([P0[0] + dx, P0[1], P0[2] + dz], dtype=torch.float32, device=u.device)
    target_q = torch.tensor(tk.R_to_quat(R), dtype=torch.float32, device=u.device)
    rows = []
    for i in range(args.settle_steps + args.measure_steps):
        cmd_term.pose_command_b[0, :3] = target_b
        cmd_term.pose_command_b[0, 3:] = target_q
        with torch.inference_mode():
            action = policy(obs)
            obs, _rew, _done, _info = wrapper.step(action)
        tcp_b, tcp_q = tcp_pose_b(robot, anchor_id, base_id)
        dot = float(torch.abs(torch.dot(tcp_q[0], target_q)).clamp(max=1.0).item())
        forces = contact_sensor.data.net_forces_w
        contacts = 0
        if forces is not None and non_wheel:
            contacts = int((torch.linalg.norm(forces[0, non_wheel], dim=-1) > 100.0).sum().item())
        row = {
            "step": i,
            "phase": "settle" if i < args.settle_steps else "measure",
            "pos_err_mm": float(torch.linalg.norm(tcp_b[0] - target_b).item()) * 1000.0,
            "vertical_err_mm": float((tcp_b[0, 2] - target_b[2]).item()) * 1000.0,
            "rot_err_rad": 2.0 * float(np.arccos(min(1.0, dot))),
            "tcp_b": [float(v) for v in tcp_b[0]],
            "q_actual": [float(v) for v in robot.data.joint_pos[0, arm_ids]],
            "q_vel": [float(v) for v in robot.data.joint_vel[0, arm_ids]],
            "base_pos_w": [float(v) for v in robot.data.body_pos_w[0, base_id]],
            "contacts": contacts,
            "terminated": bool(u.termination_manager.terminated[0].item()),
        }
        rows.append(row)
    meas = [r for r in rows if r["phase"] == "measure"]
    results[name] = {
        "dx": dx,
        "dz": dz,
        "pitch_deg": pitch,
        "target_b": [float(v) for v in target_b],
        "pos_err_mm_mean": float(np.mean([r["pos_err_mm"] for r in meas])),
        "pos_err_mm_final": meas[-1]["pos_err_mm"],
        "vertical_err_mm_mean": float(np.mean([r["vertical_err_mm"] for r in meas])),
        "rot_err_rad_mean": float(np.mean([r["rot_err_rad"] for r in meas])),
        "joint_speed_max_rad_s": float(np.max(np.abs([r["q_vel"] for r in meas]))),
        "base_xy_drift_mm": float(
            np.hypot(
                meas[-1]["base_pos_w"][0] - meas[0]["base_pos_w"][0],
                meas[-1]["base_pos_w"][1] - meas[0]["base_pos_w"][1],
            )
            * 1000.0
        ),
        "contact_steps": int(sum(1 for r in meas if r["contacts"])),
        "terminations": {n: int(sum(r["terminated"] for r in rows)) for n in term_names},
    }
    print(name, json.dumps(results[name]), flush=True)

report = {
    "checkpoint": args.checkpoint,
    "new_default_q": NEW_Q.tolist(),
    "asset_default_q": [float(v) for v in q_default_asset],
    "default_matches": bool(np.allclose(q_default_asset, NEW_Q, atol=1e-5)),
    "settle_steps": args.settle_steps,
    "measure_steps": args.measure_steps,
    "targets": results,
    "note": "model_9999 was trained on the 4.10 pose; these numbers are an OOD baseline for "
            "the fine-tune, not an acceptance criterion.",
}
os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, "policy_baseline_model9999.json")
with open(path, "w") as handle:
    json.dump(report, handle, indent=1)
print(f"wrote {path}")
env.close()
