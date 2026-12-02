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

"""Separate the sources of the Stage 4.15 default-pose error.

Measures, in order:

1. Isaac FK at the authored reset q (geometry/interface).
2. Isaac zero-action hold (gravity/PD target default q).
3. model_9000's action at the default observation and the resulting joint target.
4. Isaac policy hold for 30 steps (policy error).
5. MuJoCo FK at the same q and a zero-action/P D hold (cross-simulator geometry/gravity).

The default target is the published TCP/quaternion from config_full_best.yaml. No reward,
network, pose or model file is modified. Output: outputs/stage416/diagnostics/default_pose.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run-dir", default="logs/rsl_rl/stage415_centered_full_10k_seed42/2026-11-26_21-42-00_full_10k_seed42")
ap.add_argument("--policy", default="models/ranger_cr10/stage415/model_9000.pt")
ap.add_argument("--out", default="outputs/stage416/diagnostics/default_pose.json")
ap.add_argument("--settle-steps", type=int, default=30)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_full_env_cfg import (  # noqa: E402
    RangerCr10TeleopFullEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import TCP_ANCHOR_BODY, tcp_pose_b  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"))
import workspace_limits as ws  # noqa: E402
import teleop_kinematics as tk  # noqa: E402
from deploy_mujoco.ranger_cr10 import ranger_policy as rp  # noqa: E402

DEFAULT_Q = np.asarray(ws.STAGE415_DEFAULT_Q, dtype=np.float64)
CFG = yaml.safe_load((ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10" / "config_full_best.yaml").read_text())
DEFAULT_TCP = np.asarray(CFG["defaults"]["tcp_default_pos"], dtype=np.float64)
DEFAULT_QUAT = np.asarray(CFG["defaults"]["tcp_default_quat"], dtype=np.float64)
POLICY = ROOT / args.policy if not Path(args.policy).is_absolute() else Path(args.policy)
RUN_DIR = ROOT / args.run_dir

# 1-4 Isaac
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
env = gym.make("RANGER-CR10-TELEOP-FULL", cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
cmd = u.command_manager.get_term("ee_pose")
target_pos = torch.tensor(DEFAULT_TCP, dtype=torch.float32, device=u.device)
target_quat = torch.tensor(DEFAULT_QUAT, dtype=torch.float32, device=u.device)


def tcp_error():
    tcp_b, tcp_q = tcp_pose_b(robot, anchor_id, base_id)
    pos = float(torch.linalg.norm(tcp_b[0] - target_pos).item() * 1000.0)
    R_actual = rp.quat_to_matrix(tcp_q[0].detach().cpu().numpy())
    R_target = rp.quat_to_matrix(DEFAULT_QUAT)
    rot = float(np.degrees(np.linalg.norm(tk.log_R(R_target.T @ R_actual))))
    return pos, rot, tcp_b[0].detach().cpu().numpy(), tcp_q[0].detach().cpu().numpy()


obs, _ = env.reset()
q_reset = robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().copy()
pos_reset, rot_reset, tcp_reset, quat_reset = tcp_error()
cmd.pose_command_b[:, :3] = target_pos
cmd.pose_command_b[:, 3:] = target_quat
obs, *_ = env.step(torch.zeros(1, 8, device=u.device))
pos_zero0, rot_zero0, _, _ = tcp_error()
for _ in range(args.settle_steps):
    obs, *_ = env.step(torch.zeros(1, 8, device=u.device))
pos_zero, rot_zero, tcp_zero, quat_zero = tcp_error()
q_zero = robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().copy()
actor, kind = rp.load_actor(str(POLICY), "cpu")
policy_obs = obs["policy"][0].detach().cpu().numpy() if isinstance(obs, dict) else obs[0].detach().cpu().numpy()
action = rp.act(actor, policy_obs, "cpu")
arm_delta = 0.25 * action[2:]
for _ in range(30):
    cmd.pose_command_b[:, :3] = target_pos
    cmd.pose_command_b[:, 3:] = target_quat
    with torch.no_grad():
        action_t = torch.as_tensor(action, dtype=torch.float32, device=u.device).unsqueeze(0)
    obs, *_ = env.step(action_t)
    policy_obs = obs["policy"][0].detach().cpu().numpy() if isinstance(obs, dict) else obs[0].detach().cpu().numpy()
    action = rp.act(actor, policy_obs, "cpu")
pos_policy, rot_policy, tcp_policy, quat_policy = tcp_error()
q_policy = robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().copy()
env.close()

# 5 MuJoCo FK + zero action hold
model = mujoco.MjModel.from_xml_path(str(ROOT / CFG["scene_path"].replace("{CURRENT_ROOT_DIR}", str(ROOT))))
model.opt.timestep = 0.005
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
for index, value in enumerate(DEFAULT_Q, 1):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{index}")
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"cr10_joint{index}_pos")
    data.qpos[model.jnt_qposadr[jid]] = value
    if aid >= 0:
        data.ctrl[aid] = value
mujoco.mj_forward(model, data)
ee = rp.EndEffector(model, data)
p_fk, q_fk = ee.tcp_pose_b()
pos_mj_fk = float(np.linalg.norm(p_fk - DEFAULT_TCP) * 1000.0)
rot_mj_fk = float(np.degrees(np.linalg.norm(tk.log_R(rp.quat_to_matrix(DEFAULT_QUAT).T @ rp.quat_to_matrix(q_fk)))))
for _ in range(600):
    data.ctrl[[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_pos") for n in rp.ARM_JOINT_NAMES]] = DEFAULT_Q
    mujoco.mj_step(model, data)
p_hold, q_hold = ee.tcp_pose_b()
pos_mj_hold = float(np.linalg.norm(p_hold - DEFAULT_TCP) * 1000.0)
rot_mj_hold = float(np.degrees(np.linalg.norm(tk.log_R(rp.quat_to_matrix(DEFAULT_QUAT).T @ rp.quat_to_matrix(q_hold)))))

report = {
    "default_q": DEFAULT_Q.tolist(), "default_tcp": DEFAULT_TCP.tolist(), "default_quat": DEFAULT_QUAT.tolist(),
    "policy": str(POLICY), "policy_sha256": __import__("hashlib").sha256(POLICY.read_bytes()).hexdigest(),
    "isaac": {
        "q_reset": q_reset.tolist(), "reset_pos_mm": pos_reset, "reset_rot_deg": rot_reset,
        "reset_tcp": tcp_reset.tolist(), "reset_quat": quat_reset.tolist(),
        "zero_action_pos_mm": pos_zero0, "zero_action_rot_deg": rot_zero0,
        "zero_hold_pos_mm": pos_zero, "zero_hold_rot_deg": rot_zero,
        "q_zero_hold": q_zero.tolist(), "zero_hold_tcp": tcp_zero.tolist(),
        "policy_hold_pos_mm": pos_policy, "policy_hold_rot_deg": rot_policy,
        "q_policy_hold": q_policy.tolist(), "policy_hold_tcp": tcp_policy.tolist(),
        "action_at_default": action.tolist(), "arm_target_delta_rad": arm_delta.tolist(),
    },
    "mujoco": {
        "fk_pos_mm": pos_mj_fk, "fk_rot_deg": rot_mj_fk, "fk_tcp": p_fk.tolist(), "fk_quat": q_fk.tolist(),
        "zero_hold_pos_mm": pos_mj_hold, "zero_hold_rot_deg": rot_mj_hold,
        "zero_hold_tcp": p_hold.tolist(), "zero_hold_quat": q_hold.tolist(),
    },
}
out = ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
