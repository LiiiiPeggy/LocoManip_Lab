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

"""Export the 10k high-task PPO run to structured CSV (TensorBoard + hook JSONL).

Two sources, merged on the iteration index:

* the TensorBoard event file written by RSL-RL: reward, episode length, the reward terms, the
  tracking/collision metrics, termination rates, losses, mean std and performance timings;
* ``training_metrics.jsonl`` written by ``ppo_metric_hook``: per-iteration KL mean/max, actor
  and critic gradient norms, per-dimension action std, value/return statistics and finiteness.

The run's iteration ``i`` is the ``i``-th new update (0-based), matching ``model_<i>.pt``.
Global environment steps are ``(i + 1) * num_steps_per_env * num_envs``; both factors are read
from the run's ``params/agent.yaml`` and ``params/env.yaml`` so the export cannot silently use
the wrong scale.

Run:
    python scripts/ranger_cr10/export_training_metrics.py \
        --run-dir logs/rsl_rl/ranger_cr10_teleop_high/<run> \
        --metrics outputs/stage414_high/ppo_high060_10k_seed42/training_metrics.jsonl \
        --out outputs/stage414_high/ppo_high060_10k_seed42
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--metrics", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

run_dir = Path(args.run_dir)
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

# These are the run's own dumped configs (trusted, written by dump_yaml with python/tuple tags).
with (run_dir / "params" / "agent.yaml").open() as handle:
    agent_cfg = yaml.unsafe_load(handle)
with (run_dir / "params" / "env.yaml").open() as handle:
    env_cfg = yaml.unsafe_load(handle)

num_steps_per_env = int(agent_cfg.get("num_steps_per_env", 24))
num_envs = int(env_cfg.get("scene", {}).get("num_envs", 0) or 0)
if num_envs == 0:
    # The env yaml may store the value under a nested key depending on the configclass.
    num_envs = int(env_cfg.get("num_envs", 0) or 0)
env_steps_per_iter = num_steps_per_env * num_envs

# -- TensorBoard scalars ----------------------------------------------------------------
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

events = sorted(glob.glob(str(run_dir / "events.out.tfevents.*")))
if not events:
    raise SystemExit(f"no TensorBoard event file under {run_dir}")
acc = EventAccumulator(events[-1])
acc.Reload()
scalars = {}
for tag in acc.Tags()["scalars"]:
    scalars[tag] = {int(step): float(value) for step, value in ((e.step, e.value) for e in acc.Scalars(tag))}

# -- hook JSONL -------------------------------------------------------------------------
hook = {}
metrics_path = Path(args.metrics)
if metrics_path.is_file():
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        hook[int(record["index"])] = record

# Exclude the `/time` tags: their step axis is wall-clock seconds, not the iteration index.
iteration_steps = [set(v) for tag, v in scalars.items() if not tag.endswith("/time")]
iterations = sorted(set().union(*iteration_steps, set(hook)))
if not iterations:
    raise SystemExit("no iterations found")

# -- wide CSV ---------------------------------------------------------------------------
metric_tags = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Loss/value",
    "Loss/surrogate",
    "Loss/entropy",
    "Loss/learning_rate",
    "Policy/mean_std",
    "Perf/total_fps",
    "Perf/collection_time",
    "Perf/learning_time",
    "Metrics/base_velocity/error_vel_xy",
    "Metrics/base_velocity/error_vel_yaw",
    "Metrics/ee_pose/position_error",
    "Metrics/ee_pose/orientation_error",
    "Metrics/ee_pose/success",
    "Metrics/ee_pose/min_clearance",
    "Metrics/ee_pose/collision",
    "Metrics/ee_pose/clearance_self",
    "Metrics/ee_pose/clearance_sensor",
    "Metrics/ee_pose/collision_self",
    "Metrics/ee_pose/collision_sensor",
    "Metrics/ee_pose/clearance_Link3_Link5",
    "Metrics/ee_pose/clearance_Link4_Link6",
    "Metrics/ee_pose/clearance_Link3_Link6",
    "Episode_Termination/time_out",
    "Episode_Termination/base_contact",
    "Episode_Termination/bad_orientation",
]
reward_tags = [tag for tag in scalars if tag.startswith("Episode_Reward/")]

hook_fields = [
    "update_time_s", "value_loss", "surrogate_loss", "entropy", "learning_rate",
    "kl_mean", "kl_max", "actor_grad_norm_mean", "actor_grad_norm_max",
    "critic_grad_norm_mean", "critic_grad_norm_max", "value_mean", "value_std",
    "return_mean", "return_std", "params_finite",
]

header = ["iteration", "env_steps"]
header += [tag.replace("/", "_") for tag in metric_tags + reward_tags]
header += hook_fields
header += [f"action_std_{i}" for i in range(8)]
header += ["elapsed_s_cumulative"]

rows = []
elapsed = 0.0
for it in iterations:
    row = {"iteration": it, "env_steps": (it + 1) * env_steps_per_iter}
    for tag in metric_tags + reward_tags:
        row[tag.replace("/", "_")] = scalars.get(tag, {}).get(it)
    record = hook.get(it, {})
    for field in hook_fields:
        row[field] = record.get(field)
    std = record.get("action_std") or []
    for i in range(8):
        row[f"action_std_{i}"] = std[i] if i < len(std) else None
    collection = row.get("Perf_collection_time")
    learning = row.get("Perf_learning_time")
    if collection is not None and learning is not None:
        elapsed += float(collection) + float(learning)
    row["elapsed_s_cumulative"] = elapsed
    rows.append(row)

csv_path = out_dir / "training_metrics.csv"
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "run_dir": str(run_dir),
    "iterations": len(iterations),
    "last_iteration": max(iterations),
    "num_envs": num_envs,
    "num_steps_per_env": num_steps_per_env,
    "env_steps_per_iteration": env_steps_per_iter,
    "csv": str(csv_path),
    "tensorboard_tags": len(scalars),
    "hook_records": len(hook),
}
(out_dir / "training_metrics_export.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
print(f"wrote {csv_path}")
