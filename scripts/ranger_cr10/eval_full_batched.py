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

"""Batched fixed-command evaluation for the Stage 4.15 checkpoints.

Same target plan and protocol as ``eval_full_checkpoints.py`` (reset, fixed base pose,
10 zero-action settle steps, then 30 measured policy steps), but one environment per
(target, seed) pair, so all 54 episodes of a checkpoint run in one 54-env scene. This is the
practical evaluator for the 13-checkpoint sweep; the sequential script remains the reference
implementation.

Run:
    python scripts/ranger_cr10/eval_full_batched.py \
        --run-dir logs/rsl_rl/stage415_centered_full_10k_seed42/<run> \
        --plan outputs/stage415/selection_targets.json --tag selection \
        --iterations 0 250 500 1000 2000 3000 4000 5000 6000 7000 8000 9000 9999 \
        --settle-at-target  # optional: steady-hold mode, use --steps 60 --settle-steps 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--out", default="outputs/stage415/ppo_centered_full_10k_seed42")
ap.add_argument("--plan", default="outputs/stage415/selection_targets.json")
ap.add_argument("--tag", default="selection")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--settle-steps", type=int, default=10)
ap.add_argument("--settle-at-target", action="store_true")
ap.add_argument("--max-targets", type=int, default=0)
ap.add_argument("--iterations", type=int, nargs="*", default=None)
args = ap.parse_args()

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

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

Q0 = np.asarray(ws.STAGE415_DEFAULT_Q)
P0 = np.asarray(ws.STAGE415_DEFAULT_TCP_POS)
R0 = tk.fk(Q0)[:3, :3]

PLAN_JSON = Path(args.plan)
if not PLAN_JSON.is_absolute():
    PLAN_JSON = Path(ROOT) / PLAN_JSON
PLAN = []
for entry in json.loads(PLAN_JSON.read_text())["targets"]:
    if "dx" in entry:
        dx, dy, dz = entry["dx"], entry["dy"], entry["dz"]
        roll, pitch, yaw = entry["roll_deg"], entry["pitch_deg"], entry["yaw_deg"]
    else:
        dx, dy, dz = entry["offset"]
        roll, pitch, yaw = entry["rpy_deg"]
    category = entry.get("category", entry.get("region"))
    if category is None:
        raise KeyError(f"plan entry has neither 'category' nor 'region': {entry}")
    PLAN.append((category, float(dx), float(dy), float(dz), float(roll), float(pitch), float(yaw)))
if args.max_targets:
    PLAN = PLAN[: args.max_targets]

SEEDS = list(args.seeds)
EPISODES = [(category, dx, dy, dz, roll, pitch, yaw, seed) for category, dx, dy, dz, roll, pitch, yaw in PLAN for seed in SEEDS]
N = len(EPISODES)
SEED_POSES = {42: (0.0, 0.0, 0.0), 43: (0.15, -0.08, 0.25), 44: (-0.15, 0.08, -0.25)}

cfg = RangerCr10TeleopFullEnvCfg()
cfg.scene.num_envs = N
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
env = gym.make("RANGER-CR10-TELEOP-FULL", cfg=cfg)
u = env.unwrapped

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

run_dir = Path(args.run_dir)
with (run_dir / "params" / "agent.yaml").open() as handle:
    train_cfg = yaml.unsafe_load(handle)
train_cfg["device"] = str(u.device)
train_cfg["seed"] = 42
wrapper = RslRlVecEnvWrapper(env, clip_actions=train_cfg.get("clip_actions"))
runner = OnPolicyRunner(wrapper, train_cfg, log_dir=None, device=u.device)

robot = u.scene["robot"]
contact_sensor = u.scene["contact_forces"]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
body_names = list(contact_sensor.body_names)
non_wheel = [i for i, name in enumerate(body_names) if not name.endswith("_wheel_link")]
term_names = list(u.termination_manager.active_terms)
cmd_term = u.command_manager.get_term("ee_pose")

target_pos = torch.zeros(N, 3, device=u.device)
target_quat = torch.zeros(N, 4, device=u.device)
for index, (category, dx, dy, dz, roll, pitch, yaw, seed) in enumerate(EPISODES):
    R = tk.euler_R((np.radians(roll), np.radians(pitch), np.radians(yaw))) @ R0
    target_pos[index] = torch.tensor(P0 + np.array([dx, dy, dz]), dtype=torch.float32, device=u.device)
    target_quat[index] = torch.tensor(tk.R_to_quat(R), dtype=torch.float32, device=u.device)

base_xy_yaw = torch.tensor([SEED_POSES[s] for *_rest, s in EPISODES], dtype=torch.float32, device=u.device)


def set_base_poses():
    z = robot.data.root_pos_w[:, 2].clone()
    yaw = base_xy_yaw[:, 2]
    quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], dim=-1)
    pose = torch.cat([torch.stack([base_xy_yaw[:, 0], base_xy_yaw[:, 1], z], dim=-1), quat], dim=-1)
    ids = torch.arange(N, device=u.device)
    with torch.no_grad():
        robot.write_root_pose_to_sim(pose, ids)
        robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=u.device), ids)


checkpoints = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
if args.iterations:
    wanted = set(args.iterations)
    checkpoints = [p for p in checkpoints if int(p.stem.split("_")[1]) in wanted]
if not checkpoints:
    raise SystemExit(f"no checkpoints under {run_dir} for {args.iterations}")
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
raw_path = out_dir / f"eval_{args.tag}_raw.jsonl"
raw_path.write_text("")
aggregate = []

for ckpt in checkpoints:
    iteration = int(ckpt.stem.split("_")[1])
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=u.device)
    obs, _ = wrapper.reset()
    set_base_poses()
    if args.settle_at_target:
        cmd_term.pose_command_b[:, :3] = target_pos
        cmd_term.pose_command_b[:, 3:] = target_quat
    for _ in range(args.settle_steps):
        obs, *_ = wrapper.step(torch.zeros(N, 8, device=u.device))
    records = {i: {"pos": [], "rot": [], "succ50": [], "succ30": [], "contacts": 0, "base0": None} for i in range(N)}
    for step in range(args.steps):
        cmd_term.pose_command_b[:, :3] = target_pos
        cmd_term.pose_command_b[:, 3:] = target_quat
        with torch.no_grad():
            action = policy(obs)
        obs, _rew, _done, _info = wrapper.step(action)
        tcp_b, tcp_q = tcp_pose_b(robot, anchor_id, base_id)
        forces = contact_sensor.data.net_forces_w
        for i in range(N):
            target = target_pos[i].detach().cpu().numpy()
            actual = tcp_b[i].detach().cpu().numpy()
            R_actual = tk.quat_to_R(tcp_q[i].detach().cpu().numpy())
            R_target = tk.quat_to_R(target_quat[i].detach().cpu().numpy())
            rot = tk.log_R(R_target.T @ R_actual)
            pos_vec = actual - target
            succ50 = bool(np.linalg.norm(pos_vec) < 0.05 and np.linalg.norm(rot) < np.radians(5.0))
            succ30 = bool(np.linalg.norm(pos_vec) < 0.03 and np.linalg.norm(rot) < np.radians(2.0))
            contacts = 0
            if forces is not None and non_wheel:
                contacts = int((torch.linalg.norm(forces[i, non_wheel], dim=-1) > 100.0).sum().item())
            rec = records[i]
            rec["pos"].append(float(np.linalg.norm(pos_vec) * 1000.0))
            rec["rot"].append(float(np.degrees(np.linalg.norm(rot))))
            rec["succ50"].append(succ50)
            rec["succ30"].append(succ30)
            rec["contacts"] += contacts
            if rec["base0"] is None:
                rec["base0"] = robot.data.body_pos_w[i, base_id].detach().cpu().numpy().copy()
            category, *_ = EPISODES[i]
            raw_path.open("a").write(json.dumps({
                "checkpoint": ckpt.name,
                "iteration": iteration,
                "seed": EPISODES[i][-1],
                "category": category,
                "step": step,
                "target_b": target.tolist(),
                "pos_vec_mm": (pos_vec * 1000.0).tolist(),
                "pos_err_mm": float(np.linalg.norm(pos_vec) * 1000.0),
                "rot_vec_deg": (np.degrees(rot)).tolist(),
                "rot_err_deg": float(np.degrees(np.linalg.norm(rot))),
                "success50_5": succ50,
                "success30_2": succ30,
                "q": [float(v) for v in robot.data.joint_pos[i, arm_ids]],
                "tcp_b": [float(v) for v in tcp_b[i]],
                "base_pos_w": [float(v) for v in robot.data.body_pos_w[i, base_id]],
                "contacts": contacts,
                "terminated": bool(u.termination_manager.terminated[i].item()),
            }) + "\n")
    for i, (category, dx, dy, dz, roll, pitch, yaw, seed) in enumerate(EPISODES):
        rec = records[i]
        pos = np.array(rec["pos"])
        rot = np.array(rec["rot"])
        base_end = robot.data.body_pos_w[i, base_id].detach().cpu().numpy()
        aggregate.append({
            "checkpoint": ckpt.name,
            "iteration": iteration,
            "seed": seed,
            "category": category,
            "target_b": target_pos[i].detach().cpu().numpy().tolist(),
            "dz": dz,
            "pitch_deg": pitch,
            "roll_deg": roll,
            "yaw_deg": yaw,
            "n": len(pos),
            "pos_mean_mm": float(pos.mean()),
            "pos_median_mm": float(np.median(pos)),
            "pos_p95_mm": float(np.percentile(pos, 95)),
            "rot_mean_deg": float(rot.mean()),
            "rot_median_deg": float(np.median(rot)),
            "rot_p95_deg": float(np.percentile(rot, 95)),
            "success50_5_num": int(sum(rec["succ50"])),
            "success50_5_den": len(pos),
            "success50_5_frac": float(np.mean(rec["succ50"])),
            "success30_2_num": int(sum(rec["succ30"])),
            "success30_2_den": len(pos),
            "success30_2_frac": float(np.mean(rec["succ30"])),
            "contact_steps": int(rec["contacts"]),
            "base_drift_mm": float(np.hypot(*(base_end[:2] - rec["base0"][:2])) * 1000.0),
        })
    print(f"{ckpt.name}: overall pos {np.mean([r['pos_mean_mm'] for r in aggregate[-N:]]):.1f} mm "
          f"success50 {np.mean([r['success50_5_frac'] for r in aggregate[-N:]]):.3f} "
          f"success30 {np.mean([r['success30_2_frac'] for r in aggregate[-N:]]):.3f}", flush=True)

with (out_dir / f"eval_{args.tag}.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(aggregate[0].keys()))
    writer.writeheader()
    for row in aggregate:
        writer.writerow({**row, "target_b": json.dumps(row["target_b"])})
print(f"wrote {out_dir / f'eval_{args.tag}.csv'} and {raw_path}")
env.close()
