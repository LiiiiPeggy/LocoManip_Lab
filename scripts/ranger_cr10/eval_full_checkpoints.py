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

"""Fixed-command checkpoint evaluation for the Stage 4.15 full-workspace PPO run.

Same protocol as ``eval_high_checkpoints.py`` (one env, deterministic mean action, no
observation corruption, fixed base poses, 10 settle steps then 30 measured steps), extended
to the Stage 4.15 env and a plan of absolute TCP targets from a JSON file.

The plan is one of:

* ``selection_targets.json`` -- independent targets used to choose the checkpoint; never
  used in training (the training pool and the 40 held-out targets are excluded by distance);
* ``heldout_targets.json`` -- the final generalisation set, used once after selection.

``--settle-at-target`` sets the target before the settle steps and is used with
``--steps 60 --settle-steps 20`` for the 6 s steady-hold check of the best candidate. Without
it, the target is set only when measurement starts, exactly as in the Stage 4.14 protocol.

Run:
    python scripts/ranger_cr10/eval_full_checkpoints.py \
        --run-dir logs/rsl_rl/stage415_centered_full_10k_seed42/<run> \
        --plan outputs/stage415/selection_targets.json --tag selection \
        --iterations 0 250 500 1000 2000 3000 4000 5000 6000 7000 8000 9000 9999
"""

from __future__ import annotations

import argparse
import csv
import glob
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
ap.add_argument("--max-targets", type=int, default=0, help="0 = all targets (smoke testing)")
ap.add_argument("--iterations", type=int, nargs="*", default=None,
                help="checkpoint iterations to evaluate; default = every model_*.pt in the run")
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

PLAN_JSON = Path(args.plan)
if not PLAN_JSON.is_absolute():
    PLAN_JSON = Path(ROOT) / PLAN_JSON

Q0 = np.asarray(ws.STAGE415_DEFAULT_Q)
P0 = np.asarray(ws.STAGE415_DEFAULT_TCP_POS)
R0 = tk.fk(Q0)[:3, :3]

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

SEED_POSES = {42: (0.0, 0.0, 0.0), 43: (0.15, -0.08, 0.25), 44: (-0.15, 0.08, -0.25)}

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

checkpoints = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
if args.iterations:
    wanted = set(args.iterations)
    checkpoints = [p for p in checkpoints if int(p.stem.split("_")[1]) in wanted]
if not checkpoints:
    raise SystemExit(f"no checkpoints under {run_dir} for {args.iterations}")
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
raw_path = out_dir / f"checkpoint_eval_{args.tag}_raw.jsonl"
raw_path.write_text("")


def set_base_pose(seed: int):
    x, y, yaw = SEED_POSES[seed]
    z = float(robot.data.root_pos_w[0, 2].item())
    quat = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device=u.device)
    pose = torch.tensor([x, y, z], device=u.device).unsqueeze(0)
    pose = torch.cat([pose, quat.unsqueeze(0)], dim=-1)
    ids = torch.tensor([0], device=u.device)
    with torch.no_grad():
        robot.write_root_pose_to_sim(pose, ids)
        robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=u.device), ids)


def set_target(target_b, target_q):
    cmd_term.pose_command_b[0, :3] = target_b
    cmd_term.pose_command_b[0, 3:] = target_q


aggregate = []
for ckpt in checkpoints:
    iteration = int(ckpt.stem.split("_")[1])
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=u.device)
    for seed in args.seeds:
        for category, dx, dy, dz, roll, pitch, yaw in PLAN:
            R = tk.euler_R((np.radians(roll), np.radians(pitch), np.radians(yaw))) @ R0
            target_b = torch.tensor(
                [P0[0] + dx, P0[1] + dy, P0[2] + dz], dtype=torch.float32, device=u.device
            )
            target_q = torch.tensor(tk.R_to_quat(R), dtype=torch.float32, device=u.device)
            obs, _ = wrapper.reset()
            set_base_pose(seed)
            if args.settle_at_target:
                set_target(target_b, target_q)
            for _ in range(args.settle_steps):
                obs, *_ = wrapper.step(torch.zeros(1, 8, device=u.device))
            rows = []
            for step in range(args.steps):
                set_target(target_b, target_q)
                with torch.no_grad():
                    action = policy(obs)
                obs, _rew, _done, _info = wrapper.step(action)
                tcp_b, tcp_q = tcp_pose_b(robot, anchor_id, base_id)
                pos_vec = (tcp_b[0] - target_b).detach().cpu().numpy()
                R_tcp = tk.quat_to_R(tcp_q[0].detach().cpu().numpy())
                rot_vec = tk.log_R(R.T @ R_tcp)
                forces = contact_sensor.data.net_forces_w
                contacts = 0
                if forces is not None and non_wheel:
                    contacts = int((torch.linalg.norm(forces[0, non_wheel], dim=-1) > 100.0).sum().item())
                rows.append({
                    "checkpoint": ckpt.name,
                    "iteration": iteration,
                    "seed": seed,
                    "category": category,
                    "step": step,
                    "target_b": [float(v) for v in target_b],
                    "pos_vec_mm": (pos_vec * 1000.0).tolist(),
                    "pos_err_mm": float(np.linalg.norm(pos_vec) * 1000.0),
                    "rot_vec_deg": (np.degrees(rot_vec)).tolist(),
                    "rot_err_deg": float(np.degrees(np.linalg.norm(rot_vec))),
                    "success50_5": bool(np.linalg.norm(pos_vec) < 0.05 and np.linalg.norm(rot_vec) < np.radians(5.0)),
                    "success30_2": bool(np.linalg.norm(pos_vec) < 0.03 and np.linalg.norm(rot_vec) < np.radians(2.0)),
                    "q": [float(v) for v in robot.data.joint_pos[0, arm_ids]],
                    "tcp_b": [float(v) for v in tcp_b[0]],
                    "base_pos_w": [float(v) for v in robot.data.body_pos_w[0, base_id]],
                    "root_lin_vel_b": [float(v) for v in robot.data.root_lin_vel_b[0]],
                    "root_ang_vel_w": [float(v) for v in robot.data.root_ang_vel_w[0]],
                    "contacts": contacts,
                    "terminated": bool(u.termination_manager.terminated[0].item()),
                })
            with raw_path.open("a") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            pos = np.array([r["pos_err_mm"] for r in rows])
            rot = np.array([r["rot_err_deg"] for r in rows])
            pos_vecs = np.array([r["pos_vec_mm"] for r in rows])
            rot_vecs = np.array([r["rot_vec_deg"] for r in rows])
            aggregate.append({
                "checkpoint": ckpt.name,
                "iteration": iteration,
                "seed": seed,
                "category": category,
                "dz": dz,
                "pitch_deg": pitch,
                "roll_deg": roll,
                "yaw_deg": yaw,
                "target_b": [float(v) for v in target_b],
                "n": len(rows),
                "pos_mean_mm": float(pos.mean()),
                "pos_median_mm": float(np.median(pos)),
                "pos_p95_mm": float(np.percentile(pos, 95)),
                "rot_mean_deg": float(rot.mean()),
                "rot_median_deg": float(np.median(rot)),
                "rot_p95_deg": float(np.percentile(rot, 95)),
                "pos_x_mean_mm": float(pos_vecs[:, 0].mean()),
                "pos_y_mean_mm": float(pos_vecs[:, 1].mean()),
                "pos_z_mean_mm": float(pos_vecs[:, 2].mean()),
                "rot_roll_mean_deg": float(rot_vecs[:, 0].mean()),
                "rot_pitch_mean_deg": float(rot_vecs[:, 1].mean()),
                "rot_yaw_mean_deg": float(rot_vecs[:, 2].mean()),
                "success50_5_num": int(sum(r["success50_5"] for r in rows)),
                "success50_5_den": len(rows),
                "success50_5_frac": float(np.mean([r["success50_5"] for r in rows])),
                "success30_2_num": int(sum(r["success30_2"] for r in rows)),
                "success30_2_den": len(rows),
                "success30_2_frac": float(np.mean([r["success30_2"] for r in rows])),
                "contact_steps": int(sum(1 for r in rows if r["contacts"])),
                "terminations": {name: int(sum(r["terminated"] for r in rows)) for name in term_names},
                "base_drift_mm": float(
                    np.hypot(
                        rows[-1]["base_pos_w"][0] - rows[0]["base_pos_w"][0],
                        rows[-1]["base_pos_w"][1] - rows[0]["base_pos_w"][1],
                    )
                    * 1000.0
                ),
            })
            print(ckpt.name, seed, category, "pos %.1f mm rot %.2f deg" % (pos.mean(), rot.mean()), flush=True)

with (out_dir / f"checkpoint_evaluation_{args.tag}.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(aggregate[0].keys()))
    writer.writeheader()
    for row in aggregate:
        writer.writerow({**row, "terminations": json.dumps(row["terminations"]), "target_b": json.dumps(row["target_b"])})
print(f"wrote {out_dir / f'checkpoint_evaluation_{args.tag}.csv'} and {raw_path}")
env.close()
