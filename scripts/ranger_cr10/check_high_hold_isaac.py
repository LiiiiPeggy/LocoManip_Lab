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

"""Stage 4.14, task B: hold the tool at +0.80 m in Isaac Lab.

Two modes, one env, headless:

``ik``
    Feed the continuous-IK joint targets through the *real* arm action term (the same
    ``JointPositionAction`` with scale 0.25 the policy drives), ramping 0 -> +0.80 m at
    2 cm per policy step and holding 6 s. This isolates the mechanics the policy cannot
    change: actuator tracking, gravity droop and high-position stability.

``policy``
    Run the frozen ``model_9999`` with a fixed +0.80 m command. This is the out-of-
    distribution starting point the PPO experiment would begin from, not a verdict.

Metrics are in ``base_link`` (the frame the command lives in): TCP position/orientation
error, per-joint tracking error, the vertical component of the error (gravity droop),
the spread of the TCP over the hold window, base motion, terminations and non-wheel
contact events.

Run:
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_high_hold_isaac.py --mode ik --out outputs/stage414_high
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=("ik", "policy"), default="ik")
ap.add_argument("--out", default="outputs/stage414_high")
ap.add_argument("--checkpoint", default="models/ranger_cr10/model_9999.pt")
ap.add_argument("--target-z", type=float, default=0.80)
ap.add_argument("--target-x", type=float, default=0.0)
ap.add_argument("--target-y", type=float, default=-0.20)
ap.add_argument("--ramp-step", type=float, default=0.02, help="m per policy step")
ap.add_argument("--hold-steps", type=int, default=60, help="6 s at 10 Hz")
ap.add_argument("--settle-steps", type=int, default=20)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_high_env_cfg import (  # noqa: E402
    RangerCr10TeleopHighEnvCfg,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import (  # noqa: E402
    TCP_ANCHOR_BODY,
    tcp_pose_b,
)

cfg = RangerCr10TeleopHighEnvCfg()
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 4.0
cfg.observations.policy.enable_corruption = False
# Freeze both commands: this test asks about one height, not about the sampling distribution.
cfg.commands.ee_pose.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
# Zero chassis command (base curriculum disabled so it cannot widen it back to limit_ranges).
cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.curriculum_enabled = False

torch.manual_seed(42)
np.random.seed(42)
env = gym.make("RANGER-CR10-TELEOP-HIGH", cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
contact_sensor = u.scene["contact_forces"]

arm_ids, arm_names = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
body_names = list(contact_sensor.body_names)
non_wheel_rows = [i for i, name in enumerate(body_names) if not name.endswith("_wheel_link")]
term_names = list(u.termination_manager.active_terms)

obs, _ = env.reset()
q_default = robot.data.default_joint_pos[0, arm_ids].detach().clone()


def load_policy():
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    import yaml

    ckpt = os.path.join(ROOT, args.checkpoint)
    with open(os.path.join(os.path.dirname(ckpt), "params", "agent.yaml")) as handle:
        train_cfg = yaml.safe_load(handle)
    train_cfg["device"] = str(u.device)
    train_cfg["seed"] = 42
    wrapper = RslRlVecEnvWrapper(env, clip_actions=train_cfg.get("clip_actions"))
    runner = OnPolicyRunner(wrapper, train_cfg, log_dir=None, device=u.device)
    runner.load(ckpt)
    return wrapper, runner.get_inference_policy(device=u.device)


wrapper = None
policy = None
if args.mode == "policy":
    wrapper, policy = load_policy()
    obs, _ = wrapper.reset()

# The fixed high command, in base_link, exactly as a training sample would be.
target_b = torch.tensor(
    [tk.P_NEUTRAL[0] + args.target_x, tk.P_NEUTRAL[1] + args.target_y, tk.P_NEUTRAL[2] + args.target_z],
    dtype=torch.float32,
    device=u.device,
)
target_quat_b = torch.tensor(tk.R_to_quat(tk.R_NEUTRAL), dtype=torch.float32, device=u.device)
cmd_term = u.command_manager.get_term("ee_pose")


def set_fixed_command():
    cmd_term.pose_command_b[0, :3] = target_b
    cmd_term.pose_command_b[0, 3:] = target_quat_b


def step_env(action: torch.Tensor):
    with torch.inference_mode():
        if wrapper is not None:
            obs_next, _rew, dones, _info = wrapper.step(action)
            return obs_next, bool(dones[0].item()), False
        _obs, _rew, terminated, truncated, _info = env.step(action)
    return _obs, bool(terminated[0].item()), bool(truncated[0].item())


def record(phase: str, step_i: int, q_target: torch.Tensor | None):
    tcp_b, tcp_quat_b = tcp_pose_b(robot, anchor_id, base_id)
    pos_err = float(torch.linalg.norm(tcp_b[0] - target_b).item())
    # orientation error to the fixed command, via the quaternion dot
    cmd = cmd_term.pose_command_b[0, 3:]
    dot = float(torch.abs(torch.dot(tcp_quat_b[0], cmd)).clamp(max=1.0).item())
    rot_err = 2.0 * float(np.arccos(min(1.0, dot)))
    forces = contact_sensor.data.net_forces_w
    contacts = 0
    if forces is not None and non_wheel_rows:
        contacts = int((torch.linalg.norm(forces[0, non_wheel_rows], dim=-1) > 100.0).sum().item())
    base_pos = robot.data.body_pos_w[0, base_id]
    base_quat = robot.data.body_quat_w[0, base_id]
    q_actual = robot.data.joint_pos[0, arm_ids]
    row = {
        "phase": phase,
        "step": step_i,
        "tcp_b": [float(v) for v in tcp_b[0]],
        "target_b": [float(v) for v in target_b],
        "pos_err_mm": pos_err * 1000.0,
        "rot_err_rad": rot_err,
        "vertical_err_mm": float((tcp_b[0, 2] - target_b[2]).item()) * 1000.0,
        "q_actual": [float(v) for v in q_actual],
        "q_vel": [float(v) for v in robot.data.joint_vel[0, arm_ids]],
        "base_pos_w": [float(v) for v in base_pos],
        "base_quat_w": [float(v) for v in base_quat],
        "non_wheel_contacts": contacts,
        "terminated": bool(u.termination_manager.terminated[0].item()),
        "time_out": bool(u.termination_manager.time_outs[0].item()),
    }
    if q_target is not None:
        q_err = q_actual - q_target
        row["q_target"] = [float(v) for v in q_target]
        row["joint_err_rad"] = [float(v) for v in q_err]
        row["joint_err_max_rad"] = float(torch.max(torch.abs(q_err)).item())
    return row


def hold_ik(q_target):
    action = torch.zeros(1, 8, device=u.device)
    action[0, 2:] = (q_target - q_default) / 0.25
    return step_env(action)[0], action


rows = []
print(f"mode={args.mode} target_b={target_b.tolist()} default_q={q_default.tolist()}")

# settle at the default pose
set_fixed_command()
for i in range(args.settle_steps):
    if args.mode == "ik":
        action = torch.zeros(1, 8, device=u.device)
        step_env(action)
    else:
        set_fixed_command()
        a = policy(obs)
        obs, *_ = step_env(a)
    rows.append(record("settle", i, q_default if args.mode == "ik" else None))

if args.mode == "ik":
    # ramp in the base frame at a fixed step, keeping the joint branch
    q = q_default.clone()
    dz = 0.0
    while dz < args.target_z - 1e-9:
        dz = min(args.target_z, dz + args.ramp_step)
        tgt = torch.tensor(tk.P_NEUTRAL + np.array([args.target_x, args.target_y, dz]), dtype=torch.float32)
        q_np, ep, er, _md, _cond = tk.local_ik(
            q.cpu().numpy().astype(float), tgt.numpy().astype(float), tk.R_NEUTRAL,
            steps=20, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6,
        )
        q = torch.tensor(q_np, dtype=torch.float32, device=u.device)
        _obs, action = hold_ik(q)
        rows.append(record("ramp", len(rows), q))
    hold_q = q.clone()
    for i in range(args.hold_steps):
        set_fixed_command()
        hold_ik(hold_q)
        rows.append(record("hold", i, hold_q))
    # ramp back down (recovery sanity)
    while dz > 1e-9:
        dz = max(0.0, dz - args.ramp_step)
        tgt = torch.tensor(tk.P_NEUTRAL + np.array([args.target_x, args.target_y, dz]), dtype=torch.float32)
        q_np, ep, er, _md, _cond = tk.local_ik(
            q.cpu().numpy().astype(float), tgt.numpy().astype(float), tk.R_NEUTRAL,
            steps=20, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6,
        )
        q = torch.tensor(q_np, dtype=torch.float32, device=u.device)
        hold_ik(q)
        rows.append(record("return", len(rows), q))
    for i in range(20):
        action = torch.zeros(1, 8, device=u.device)
        step_env(action)
        rows.append(record("rest", i, q_default))
else:
    for i in range(args.hold_steps):
        set_fixed_command()
        a = policy(obs)
        obs, *_ = step_env(a)
        rows.append(record("policy_hold", i, None))

hold_rows = [r for r in rows if r["phase"] == ("hold" if args.mode == "ik" else "policy_hold")]
summary = {
    "mode": args.mode,
    "checkpoint": args.checkpoint if args.mode == "policy" else None,
    "target_b": [float(v) for v in target_b],
    "target_offset": [args.target_x, args.target_y, args.target_z],
    "hold_steps": len(hold_rows),
    "pos_err_mm": {
        "mean": float(np.mean([r["pos_err_mm"] for r in hold_rows])),
        "max": float(np.max([r["pos_err_mm"] for r in hold_rows])),
        "final": hold_rows[-1]["pos_err_mm"] if hold_rows else None,
    },
    "vertical_err_mm": {
        "mean": float(np.mean([r["vertical_err_mm"] for r in hold_rows])),
        "min": float(np.min([r["vertical_err_mm"] for r in hold_rows])),
        "max": float(np.max([r["vertical_err_mm"] for r in hold_rows])),
    },
    "rot_err_rad": {
        "mean": float(np.mean([r["rot_err_rad"] for r in hold_rows])),
        "max": float(np.max([r["rot_err_rad"] for r in hold_rows])),
    },
    "tcp_spread_mm": {
        axis: float(np.std([r["tcp_b"][axis] for r in hold_rows])) * 1000.0 for axis in range(3)
    },
    "tcp_hold_z_m": {
        "mean": float(np.mean([r["tcp_b"][2] for r in hold_rows])),
        "min": float(np.min([r["tcp_b"][2] for r in hold_rows])),
        "max": float(np.max([r["tcp_b"][2] for r in hold_rows])),
    },
    "joint_err_rad": None if args.mode != "ik" else {
        "mean_max": float(np.mean([r["joint_err_max_rad"] for r in hold_rows])),
        "final_max": hold_rows[-1]["joint_err_max_rad"] if hold_rows else None,
        "per_joint_final": hold_rows[-1]["joint_err_rad"] if hold_rows else None,
    },
    "gravity_droop_mm": None if args.mode != "ik" else float(np.mean([r["vertical_err_mm"] for r in hold_rows])),
    "base_motion": {
        "z_range_mm": float((max(r["base_pos_w"][2] for r in rows) - min(r["base_pos_w"][2] for r in rows)) * 1000.0),
        "xy_range_mm": float(
            max(
                np.hypot(r["base_pos_w"][0] - rows[0]["base_pos_w"][0], r["base_pos_w"][1] - rows[0]["base_pos_w"][1])
                for r in rows
            )
            * 1000.0
        ),
    },
    "terminations": {
        name: int(sum(r["terminated"] for r in rows)) for name in term_names
    },
    "non_wheel_contact_steps": int(sum(1 for r in rows if r["non_wheel_contacts"])),
    "max_non_wheel_contacts": int(max((r["non_wheel_contacts"] for r in rows), default=0)),
    "rows": rows,
}

os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, f"high_hold_{args.mode}.json")
with open(path, "w") as handle:
    json.dump(summary, handle, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
print(f"wrote {path}")

env.close()
