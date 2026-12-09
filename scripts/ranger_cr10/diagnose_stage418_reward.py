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

"""Read-only reward audit for the Stage 4.18 default task.

Runs the Stage 4.16 precision environment with exactly one environment and the exact
authored default command, then compares two rollouts over the fixed-evaluation window
(10 zero-action settle steps, 30 measured steps):

* ``zero``: every action is zero (the PD target stays at the authored default);
* ``policy``: the deterministic actor mean of ``model_18000.pt``.

For every reward term the script records its weighted per-step value, its contribution to
the 30-step return, the TCP position/orientation error, the raw action norm and the joint
positions. Reward weights and the environment are not modified.

Run:
    python scripts/ranger_cr10/diagnose_stage418_reward.py \
        --policy models/ranger_cr10/stage416/model_18000.pt \
        --out outputs/stage418/diagnostics/default_reward_breakdown.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--policy", default="models/ranger_cr10/stage416/model_18000.pt")
ap.add_argument("--out", default="outputs/stage418/diagnostics/default_reward_breakdown.json")
ap.add_argument("--settle-steps", type=int, default=10)
ap.add_argument("--measured-steps", type=int, default=30)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_precision_env_cfg import (  # noqa: E402,E501
    RangerCr10TeleopPrecisionEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import (  # noqa: E402
    TCP_ANCHOR_BODY,
    tcp_pose_b,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"))
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402
from deploy_mujoco.ranger_cr10 import ranger_policy as rp  # noqa: E402

POLICY = ROOT / args.policy if not Path(args.policy).is_absolute() else Path(args.policy)
DEFAULT_POS = np.asarray(ws.STAGE415_DEFAULT_TCP_POS, dtype=np.float64)
DEFAULT_QUAT = np.asarray(rp.TCP_DEFAULT_QUAT_B, dtype=np.float64)

cfg = RangerCr10TeleopPrecisionEnvCfg()
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 4.0
cfg.observations.policy.enable_corruption = False
cfg.commands.ee_pose.resampling_time_range = (1e9, 1e9)
cfg.commands.ee_pose.default_ratio = 0.0
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.lin_vel_x = (0.0, 0.0)
cfg.commands.base_velocity.limit_ranges.ang_vel_z = (0.0, 0.0)
cfg.commands.base_velocity.curriculum_enabled = False

torch.manual_seed(42)
env = gym.make("RANGER-CR10-TELEOP-PRECISION", cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
cmd_term = u.command_manager.get_term("ee_pose")
rm = u.reward_manager
term_names = list(rm._term_names)
term_weights = [float(cfg.weight) for cfg in rm._term_cfgs]
target_pos = torch.tensor(DEFAULT_POS, dtype=torch.float32, device=u.device)
target_quat = torch.tensor(DEFAULT_QUAT, dtype=torch.float32, device=u.device)
dt = float(u.step_dt)

actor, actor_kind = rp.load_actor(str(POLICY), "cpu")


def set_default_command() -> None:
    cmd_term.pose_command_b[:, :3] = target_pos
    cmd_term.pose_command_b[:, 3:] = target_quat


def tcp_error() -> tuple[float, float]:
    tcp_b, tcp_q = tcp_pose_b(robot, anchor_id, base_id)
    pos = float(torch.linalg.norm(tcp_b[0] - target_pos).item() * 1000.0)
    R_actual = rp.quat_to_matrix(tcp_q[0].detach().cpu().numpy())
    R_target = rp.quat_to_matrix(DEFAULT_QUAT)
    rot = float(math.degrees(np.linalg.norm(tk.log_R(R_target.T @ R_actual))))
    return pos, rot


def policy_obs(obs):
    return obs["policy"][0].detach().cpu().numpy() if isinstance(obs, dict) else obs[0].detach().cpu().numpy()


def rollout(kind: str) -> dict:
    obs, _ = env.reset()
    set_default_command()
    for _ in range(args.settle_steps):
        set_default_command()
        obs, _rew, _term, _trunc, _info = env.step(torch.zeros(1, 8, device=u.device))
    reward_rows = []
    term_rows = []
    action_rows = []
    q_rows = []
    for _ in range(args.measured_steps):
        set_default_command()
        if kind == "zero":
            action = np.zeros(8, dtype=np.float64)
        else:
            action = rp.act(actor, policy_obs(obs), "cpu")
        action_t = torch.as_tensor(action, dtype=torch.float32, device=u.device).unsqueeze(0)
        obs, reward, _term, _trunc, _info = env.step(action_t)
        reward_rows.append(float(reward[0].item()))
        term_rows.append(rm._step_reward[0].detach().cpu().numpy().copy())
        action_rows.append(action.copy())
        q_rows.append(robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().copy())
    reward_rows = np.asarray(reward_rows)
    term_rows = np.asarray(term_rows)
    action_rows = np.asarray(action_rows)
    q_rows = np.asarray(q_rows)
    pos, rot = tcp_error()
    tcp_b, _ = tcp_pose_b(robot, anchor_id, base_id)
    return {
        "pos_mm": pos,
        "rot_deg": rot,
        "tcp_b": [float(v) for v in tcp_b[0]],
        "total_return": float(reward_rows.sum()),
        "mean_step_return": float(reward_rows.mean()),
        "action_full_norm_mean": float(np.linalg.norm(action_rows, axis=1).mean()),
        "action_arm_norm_mean": float(np.linalg.norm(action_rows[:, 2:], axis=1).mean()),
        "action_arm_abs_mean": float(np.abs(action_rows[:, 2:]).mean()),
        "q_mean": q_rows.mean(axis=0).tolist(),
        "q_final": q_rows[-1].tolist(),
        "terms": {
            name: {
                "weight": term_weights[index],
                "mean_weighted_per_step": float(term_rows[:, index].mean()),
                "sum_contribution": float(term_rows[:, index].sum() * dt),
            }
            for index, name in enumerate(term_names)
        },
        "term_order": term_names,
        "dt": dt,
    }


zero = rollout("zero")
policy = rollout("policy")

report = {
    "policy": str(POLICY),
    "policy_sha256": __import__("hashlib").sha256(POLICY.read_bytes()).hexdigest(),
    "protocol": {
        "task": "RANGER-CR10-TELEOP-PRECISION",
        "target_tcp": DEFAULT_POS.tolist(),
        "target_quat": DEFAULT_QUAT.tolist(),
        "settle_steps": args.settle_steps,
        "measured_steps": args.measured_steps,
        "dt": dt,
        "terms": term_names,
        "weights": term_weights,
    },
    "zero": zero,
    "policy": policy,
    "delta": {
        "total_return_policy_minus_zero": policy["total_return"] - zero["total_return"],
        "pos_mm_policy_minus_zero": policy["pos_mm"] - zero["pos_mm"],
        "rot_deg_policy_minus_zero": policy["rot_deg"] - zero["rot_deg"],
        "terms_policy_minus_zero": {
            name: policy["terms"][name]["sum_contribution"] - zero["terms"][name]["sum_contribution"]
            for name in term_names
        },
    },
}

out = ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))

print(f"{'term':38} {'weight':>9} {'zero':>12} {'policy':>12} {'delta':>12}")
for name in term_names:
    zw = zero["terms"][name]["mean_weighted_per_step"]
    pw = policy["terms"][name]["mean_weighted_per_step"]
    print(f"{name:38} {zero['terms'][name]['weight']:9.5f} {zw:12.5f} {pw:12.5f} {pw - zw:12.5f}")
zero_total = sum(zero["terms"][n]["mean_weighted_per_step"] for n in term_names)
policy_total = sum(policy["terms"][n]["mean_weighted_per_step"] for n in term_names)
print(f"{'TOTAL (weighted per step)':38} {'':>9} {zero_total:12.5f} {policy_total:12.5f}")
print(f"zero:   pos {zero['pos_mm']:.2f} mm rot {zero['rot_deg']:.2f} deg return {zero['total_return']:.4f} "
      f"arm|a| {zero['action_arm_norm_mean']:.3f}")
print(f"policy: pos {policy['pos_mm']:.2f} mm rot {policy['rot_deg']:.2f} deg return {policy['total_return']:.4f} "
      f"arm|a| {policy['action_arm_norm_mean']:.3f} ({actor_kind})")
print(f"delta return {report['delta']['total_return_policy_minus_zero']:+.4f}")
print(f"wrote {out}")
env.close()
