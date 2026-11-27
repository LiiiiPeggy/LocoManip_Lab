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

"""Stage 4.15: Isaac Lab check of the centered default and the +0.60 m / Pitch+30 path.

The full-workspace env config is used unchanged:

* the arm init joint positions are ``workspace_limits.STAGE415_DEFAULT_Q``;
* the command term's default TCP position is ``STAGE415_DEFAULT_TCP_POS``;
* the reset joint scaling is fixed at 1.0, so a reset can never land on the other
  (elbow-down, lidar-colliding) IK branch.

It then resets, settles with zero action, ramps the TCP to
``STAGE415_DEFAULT_TCP_POS + (dx, dy, hold_z)`` with the tool attitude tilted by ``pitch``,
holds 6 s and returns to the default. Diagnostics: actual joint pose vs
the commanded default, TCP vs the expected FK, gravity droop, joint tracking, base motion,
terminations and non-wheel contacts.

Run:
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/check_full_isaac.py --hold-z 0.60 --dx 0.20 --dy -0.1349 \
        --pitch 30 --out outputs/stage415/isaac_high_hold
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hold-z", type=float, default=0.80)
ap.add_argument("--dx", type=float, default=0.0)
ap.add_argument("--dy", type=float, default=0.0)
ap.add_argument("--pitch", type=float, default=0.0)
ap.add_argument("--replay", default=None, help="route_search.json whose steps[].q are replayed exactly")
ap.add_argument("--out", default="outputs/stage414_high/new_default_high_pitch")
ap.add_argument("--ramp-step", type=float, default=0.02)
ap.add_argument("--hold-steps", type=int, default=60)
ap.add_argument("--settle-steps", type=int, default=20)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_full_env_cfg import (  # noqa: E402
    RangerCr10TeleopFullEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import (  # noqa: E402
    TCP_ANCHOR_BODY,
    tcp_pose_b,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402

NEW_Q = np.asarray(ws.STAGE415_DEFAULT_Q, dtype=float)
T_NEW = tk.fk(NEW_Q)
P_NEW, R_NEW = T_NEW[:3, 3], T_NEW[:3, :3]

cfg = RangerCr10TeleopFullEnvCfg()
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

# The new default pose lives only in this process: the articulated config is deep-copied so
# the global RANGER_CR10_CFG and every other env keep the 4.10 posture.
robot_cfg = copy.deepcopy(cfg.scene.robot)
for name, value in zip([f"cr10_joint{i}" for i in range(1, 7)], ws.STAGE415_DEFAULT_Q):
    robot_cfg.init_state.joint_pos[name] = float(value)
cfg.scene.robot = robot_cfg
cfg.commands.ee_pose.default_pos_b = tuple(ws.STAGE415_DEFAULT_TCP_POS)

# Fixed reset: scale 1.0 means the authored (new) posture exactly, no branch lottery.
cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

torch.manual_seed(42)
np.random.seed(42)
env = gym.make("RANGER-CR10-TELEOP-FULL", cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
contact_sensor = u.scene["contact_forces"]

arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
body_names = list(contact_sensor.body_names)
non_wheel_rows = [i for i, name in enumerate(body_names) if not name.endswith("_wheel_link")]
term_names = list(u.termination_manager.active_terms)

obs, _ = env.reset()
q_default_asset = robot.data.default_joint_pos[0, arm_ids].detach().cpu().numpy().copy()

target_b = torch.tensor(
    [P_NEW[0] + args.dx, P_NEW[1] + args.dy, P_NEW[2] + args.hold_z], dtype=torch.float32, device=u.device
)
R_target = tk.euler_R((0.0, np.radians(args.pitch), 0.0)) @ R_NEW
target_quat_b = torch.tensor(tk.R_to_quat(R_target), dtype=torch.float32, device=u.device)
replay = None
if args.replay:
    replay_path = Path(args.replay)
    replay = json.loads(replay_path.read_text())
    target_b = torch.tensor(replay["route"]["target_tcp"], dtype=torch.float32, device=u.device)
    target_quat_b = torch.tensor(replay["route"]["target_quat_wxyz"], dtype=torch.float32, device=u.device)
    R_target = tk.quat_to_R(np.asarray(replay["route"]["target_quat_wxyz"]))
cmd_term = u.command_manager.get_term("ee_pose")


def set_fixed_command():
    cmd_term.pose_command_b[0, :3] = target_b
    cmd_term.pose_command_b[0, 3:] = target_quat_b


def step(action):
    with torch.inference_mode():
        _obs, _rew, terminated, truncated, _info = env.step(action)
    return _obs, bool(terminated[0].item()), bool(truncated[0].item())


def record(phase, step_i, q_target):
    tcp_b, tcp_quat_b = tcp_pose_b(robot, anchor_id, base_id)
    dot = float(torch.abs(torch.dot(tcp_quat_b[0], target_quat_b)).clamp(max=1.0).item())
    q_actual = robot.data.joint_pos[0, arm_ids]
    forces = contact_sensor.data.net_forces_w
    contacts = 0
    if forces is not None and non_wheel_rows:
        contacts = int((torch.linalg.norm(forces[0, non_wheel_rows], dim=-1) > 100.0).sum().item())
    row = {
        "phase": phase,
        "step": step_i,
        "tcp_b": [float(v) for v in tcp_b[0]],
        "target_b": [float(v) for v in target_b],
        "pos_err_mm": float(torch.linalg.norm(tcp_b[0] - target_b).item()) * 1000.0,
        "vertical_err_mm": float((tcp_b[0, 2] - target_b[2]).item()) * 1000.0,
        "rot_err_rad": 2.0 * float(np.arccos(min(1.0, dot))),
        "q_actual": [float(v) for v in q_actual],
        "q_vel": [float(v) for v in robot.data.joint_vel[0, arm_ids]],
        "base_pos_w": [float(v) for v in robot.data.body_pos_w[0, base_id]],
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


def ik_action(q_target):
    action = torch.zeros(1, 8, device=u.device)
    action[0, 2:] = (q_target - torch.tensor(q_default_asset, dtype=torch.float32, device=u.device)) / 0.25
    return action


rows = []
set_fixed_command()
for i in range(args.settle_steps):
    step(torch.zeros(1, 8, device=u.device))
    rows.append(record("settle", i, torch.tensor(NEW_Q, dtype=torch.float32, device=u.device)))

# reset diagnostics
tcp_b, _ = tcp_pose_b(robot, anchor_id, base_id)
reset_q = rows[-1]["q_actual"]
reset_info = {
    "default_joint_pos_asset": [float(v) for v in q_default_asset],
    "new_q": NEW_Q.tolist(),
    "default_joint_pos_matches_new_q": bool(np.allclose(q_default_asset, NEW_Q, atol=1e-5)),
    "actual_q_after_settle": reset_q,
    "gravity_sag_rad": [float(v) for v in (np.asarray(reset_q) - NEW_Q)],
    "gravity_sag_max_rad": float(np.max(np.abs(np.asarray(reset_q) - NEW_Q))),
    "tcp_b_after_settle": [float(v) for v in tcp_b[0]],
    "expected_tcp_b": P_NEW.tolist(),
    "tcp_delta_mm": float(np.linalg.norm(tcp_b[0].cpu().numpy() - P_NEW)) * 1000.0,
    "non_wheel_contacts": rows[-1]["non_wheel_contacts"],
    "terminated": rows[-1]["terminated"],
}

# ramp in base +Z from the expected new TCP to the requested height
q = torch.tensor(NEW_Q, dtype=torch.float32, device=u.device)
if replay is not None:
    for i, step_row in enumerate(replay["steps"]):
        q = torch.tensor(step_row["q"], dtype=torch.float32, device=u.device)
        set_fixed_command()
        step(ik_action(q))
        rows.append(record("replay", i, q))
else:
    dz = 0.0
    dR = tk.log_R(R_target @ R_NEW.T)
    while dz < args.hold_z - 1e-9:
        dz = min(args.hold_z, dz + args.ramp_step)
        t = dz / args.hold_z if args.hold_z > 1e-9 else 1.0
        p_t = P_NEW + np.array([args.dx * t, args.dy * t, dz])
        R_t = tk.exp_so3(t * dR) @ R_NEW
        q_np, ep, er, _md, _cond = tk.local_ik(
            q.detach().cpu().numpy().astype(float), p_t, R_t,
            steps=20, dls_iters=6, lam=0.05, step_cap=0.08, tol=1e-6,
        )
        q = torch.tensor(q_np, dtype=torch.float32, device=u.device)
        set_fixed_command()
        step(ik_action(q))
        rows.append(record("ramp", len(rows), q))

hold_q = q.clone()
for i in range(args.hold_steps):
    set_fixed_command()
    step(ik_action(hold_q))
    rows.append(record("hold", i, hold_q))

hold_rows = [r for r in rows if r["phase"] == "hold"]
report = {
    "new_default": {
        "q": NEW_Q.tolist(),
        "tcp_fk": P_NEW.tolist(),
        "rpy_deg": [float(v) for v in np.degrees(tk.R_to_rpy(R_NEW))],
    },
    "hold_z": args.hold_z,
    "dx": args.dx,
    "dy": args.dy,
    "pitch_deg": args.pitch,
    "replay": args.replay,
    "target_b": [float(v) for v in target_b],
    "reset": reset_info,
    "hold": {
        "steps": len(hold_rows),
        "pos_err_mm_mean": float(np.mean([r["pos_err_mm"] for r in hold_rows])),
        "pos_err_mm_max": float(np.max([r["pos_err_mm"] for r in hold_rows])),
        "vertical_err_mm_mean": float(np.mean([r["vertical_err_mm"] for r in hold_rows])),
        "rot_err_rad_mean": float(np.mean([r["rot_err_rad"] for r in hold_rows])),
        "joint_err_max_rad_mean": float(np.mean([r["joint_err_max_rad"] for r in hold_rows])),
        "tcp_spread_mm": {
            axis: float(np.std([r["tcp_b"][axis] for r in hold_rows])) * 1000.0 for axis in range(3)
        },
        "base_xy_drift_mm": float(
            np.hypot(
                hold_rows[-1]["base_pos_w"][0] - hold_rows[0]["base_pos_w"][0],
                hold_rows[-1]["base_pos_w"][1] - hold_rows[0]["base_pos_w"][1],
            )
            * 1000.0
        ),
        "non_wheel_contact_steps": int(sum(1 for r in hold_rows if r["non_wheel_contacts"])),
        "terminations": {name: int(sum(r["terminated"] for r in rows)) for name in term_names},
    },
    "note": "Self-collisions are OFF in this env (the 4.10 teleop asset), so an arm-arm "
            "interpenetration is not reported here; the MuJoCo fine-mesh check is the authority.",
    "rows": rows,
}

os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
path = os.path.join(ROOT, args.out, f"isaac_hold_z{int(round(args.hold_z * 100)):03d}.json")
with open(path, "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
print(f"wrote {path}")

env.close()
