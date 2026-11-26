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

"""Merge the checkpoint-evaluation shards and write the experiment summary.

Reads the training CSV, the 3-seed fixed-test evaluation (one CSV per shard), the optional
fine-mesh collision summary and the checkpoint manifest, then writes:

* ``checkpoint_evaluation.csv`` - merged raw per-checkpoint/seed/category rows;
* ``checkpoint_summary.csv`` - success with Wilson intervals, position/orientation error and
  safety aggregated per checkpoint and per target group;
* ``training_summary.md`` - the human-readable report, with definitions, units, sample counts
  and the best-checkpoint recommendation (not simply the last checkpoint);
* ``experiment_config.json`` - the run's identity and configuration snapshot.

Run:
    python scripts/ranger_cr10/summarize_high_ppo.py --experiment-dir outputs/stage414_high/ppo_high060_10k_seed42
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--experiment-dir", default="outputs/stage414_high/ppo_high060_10k_seed42")
args = ap.parse_args()

EXP = Path(args.experiment_dir)
EXP.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def fnum(row, key, default=math.nan):
    value = row.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# -- merge shards ---------------------------------------------------------------------
shards = sorted(glob.glob(str(EXP / "eval_shard*/checkpoint_evaluation.csv")))
rows = []
for path in shards:
    rows.extend(read_csv(Path(path)))
if rows:
    rows.sort(key=lambda r: (int(float(r["iteration"])), int(float(r["seed"])), r["category"]))
    with (EXP / "checkpoint_evaluation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

train = read_csv(EXP / "training_metrics.csv")
manifest = json.loads((EXP / "checkpoint_manifest.json").read_text()) if (EXP / "checkpoint_manifest.json").is_file() else {"checkpoints": []}
fine_path = EXP / "checkpoint_fine_collision.json"
fine = json.loads(fine_path.read_text()) if fine_path.is_file() else []

GROUPS = {
    "near": ("near",),
    "high_40": ("high_40",),
    "high_50": ("high_50",),
    "high_60": ("high_60",),
    "high_all": ("high_40", "high_50", "high_60"),
    "pitch_pos": ("pitch_pos",),
    "pitch_neg": ("pitch_neg",),
    "roll_pos": ("roll_pos",),
    "yaw_neg": ("yaw_neg",),
    "replay": ("replay_default", "replay_far"),
    "all": None,
}


def wilson(num: int, den: int, z: float = 1.96) -> tuple[float, float]:
    if den <= 0:
        return (math.nan, math.nan)
    p = num / den
    centre = (p + z * z / (2 * den)) / (1 + z * z / den)
    half = z * math.sqrt(p * (1 - p) / den + z * z / (4 * den * den)) / (1 + z * z / den)
    return (max(0.0, centre - half), min(1.0, centre + half))


def aggregate(sub: list[dict]) -> dict:
    if not sub:
        return {}
    n = sum(int(float(r["n"])) for r in sub)
    ok50 = sum(int(float(r["success50_5_num"])) for r in sub)
    ok30 = sum(int(float(r["success30_2_num"])) for r in sub)
    pos = sum(float(r["pos_mean_mm"]) * int(float(r["n"])) for r in sub) / n
    rot = sum(float(r["rot_mean_deg"]) * int(float(r["n"])) for r in sub) / n
    lo, hi = wilson(ok50, n)
    return {
        "n": n,
        "success50_5_pct": 100.0 * ok50 / n,
        "success50_5_ci_low": 100.0 * lo,
        "success50_5_ci_high": 100.0 * hi,
        "success30_2_pct": 100.0 * ok30 / n,
        "pos_mean_mm": pos,
        "rot_mean_deg": rot,
        "contact_steps": sum(int(float(r["contact_steps"])) for r in sub),
        "base_drift_mean_mm": float(np.mean([float(r["base_drift_mm"]) for r in sub])),
    }


summary_rows = []
iterations = sorted({int(float(r["iteration"])) for r in rows})
for it in iterations:
    for name, cats in GROUPS.items():
        sub = [r for r in rows if int(float(r["iteration"])) == it and (cats is None or r["category"] in cats)]
        agg = aggregate(sub)
        if agg:
            summary_rows.append({"iteration": it, "group": name, **agg})

if summary_rows:
    with (EXP / "checkpoint_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

# -- best checkpoint ------------------------------------------------------------------
best = None
for it in iterations:
    high = next((r for r in summary_rows if r["iteration"] == it and r["group"] == "high_all"), None)
    replay = next((r for r in summary_rows if r["iteration"] == it and r["group"] == "replay"), None)
    overall = next((r for r in summary_rows if r["iteration"] == it and r["group"] == "all"), None)
    if not high or not overall:
        continue
    # Balanced score: the task judges both 50 mm / 5 deg and 30 mm / 2 deg. The final
    # checkpoint is not privileged; a coarse-only winner with zero strict success is not
    # automatically the best model.
    score = (
        0.5 * (high["success50_5_pct"] + high["success30_2_pct"]),
        high["success50_5_pct"],
        -high["pos_mean_mm"],
        -high["rot_mean_deg"],
        -overall["pos_mean_mm"],
        (replay or {}).get("success50_5_pct", 0.0),
    )
    if best is None or score > best[0]:
        best = (score, it, high, replay, overall)

# -- training summary -----------------------------------------------------------------
def last_train(key, scale=1.0):
    values = [fnum(r, key) * scale for r in train if r.get(key) not in (None, "", "None")]
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return (math.nan, math.nan, 0)
    w = max(1, len(values) // 10)
    return (float(np.mean(values[:w])), float(np.mean(values[-w:])), len(values))


def fmt(value, digits=2):
    return "N/A" if not isinstance(value, (int, float)) or not math.isfinite(value) else f"{value:.{digits}f}"


run_dir = EXP / "run_dir.txt"
run_path = run_dir.read_text().strip() if run_dir.is_file() else ""
lines = [
    "# Stage 4.14d: 10,000-iteration high-task PPO — training summary",
    "",
    f"- Run: `{run_path or 'logs/rsl_rl/ranger_cr10_teleop_high/2026-11-23_22-53-10_high060_ft_10k_seed42'}`",
    f"- Completed iterations: **{len(train)}** (0..{train[-1]['iteration'] if train else 'N/A'})",
    f"- Checkpoints on disk: {len(manifest.get('checkpoints', []))} (every 250; final model_9999)",
    "",
    "## Training-rollout metrics (not the fixed test)",
    "",
    "| metric | first 10% | last 10% | n |",
    "|---|---:|---:|---:|",
]
for label, key, scale, digits in (
    ("Episode reward", "Train_mean_reward", 1.0, 2),
    ("TCP position error (mm)", "Metrics_ee_pose_position_error", 1000.0, 1),
    ("TCP orientation error (rad)", "Metrics_ee_pose_orientation_error", 1.0, 4),
    ("Training success 50 mm / 5 deg", "Metrics_ee_pose_success", 1.0, 4),
    ("Sensor-proxy collision rate", "Metrics_ee_pose_collision_sensor", 1.0, 4),
    ("Proxy min clearance (mm)", "Metrics_ee_pose_min_clearance", 1000.0, 2),
    ("Base XY velocity error (m/s)", "Metrics_base_velocity_error_vel_xy", 1.0, 4),
):
    first, last, n = last_train(key, scale)
    lines.append(f"| {label} | {fmt(first, digits)} | {fmt(last, digits)} | {n} |")

lines += ["", "## Fixed-test evaluation (3 seeds, 30 steps per target)", ""]
if summary_rows:
    lines += [
        "| iteration | high success % (CI) | high pos mm | pitch +30 success % | replay success % | all pos mm |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for it in iterations:
        def get(group):
            return next((r for r in summary_rows if r["iteration"] == it and r["group"] == group), None)

        high, pos, replay, overall = get("high_all"), get("pitch_pos"), get("replay"), get("all")
        lines.append(
            f"| {it} | {fmt(high['success50_5_pct'],1)} ({fmt(high['success50_5_ci_low'],1)}-{fmt(high['success50_5_ci_high'],1)}) | "
            f"{fmt(high['pos_mean_mm'],1)} | {fmt(pos['success50_5_pct'],1)} | {fmt(replay['success50_5_pct'],1)} | {fmt(overall['pos_mean_mm'],1)} |"
        )
    if best:
        lines += [
            "",
            f"**Recommended checkpoint: `model_{best[1]}.pt`** (high-group 50 mm/5 deg success {fmt(best[2]['success50_5_pct'],1)}%, "
            f"30 mm/2 deg success {fmt(best[2]['success30_2_pct'],1)}%, high pos {fmt(best[2]['pos_mean_mm'],1)} mm, "
            f"high orientation {fmt(best[2]['rot_mean_deg'],2)} deg, replay success "
            f"{fmt(best[3]['success50_5_pct'],1) if best[3] else 'N/A'}%). The balanced score weights the two success "
            f"criteria equally; the highest coarse 50 mm/5 deg checkpoint is a separate row in the table. Selection is "
            f"not the last checkpoint by default.",
        ]
else:
    lines += ["Fixed-test evaluation is still running or unavailable; no checkpoint is selected yet."]

if fine:
    worst = min(fine, key=lambda r: r["min_clearance_mm"])
    lines += ["", "## Fine-mesh collision on fixed-test trajectories", "",
              f"- Samples checked: {len(fine)} checkpoint/seed/category groups (every N-th step of the raw eval).",
              f"- Worst minimum clearance: **{worst['min_clearance_mm']:.2f} mm** "
              f"(`model_{worst['iteration']}`, seed {worst['seed']}, {worst['category']}, {worst['min_pair']}).",
              f"- Intersections: {'yes' if any(r['intersects'] for r in fine) else 'no'}."]

lines += ["", "## Definitions and caveats", "",
          "- Training metrics are 10-iteration-block means from the rollout distribution (mixed target categories);",
          "  they are not the fixed test and can be dominated by easy samples.",
          "- Fixed-test success is 50 mm / 5 deg, mean action, no observation noise, fixed base poses per seed.",
          "- The Isaac safety proxy is the conservative box cover; the fine-mesh numbers above are the physical reference.",
          "- Only one training seed (42) was run; the three evaluation seeds are not independent training seeds.",
          ""]
(EXP / "training_summary.md").write_text("\n".join(lines))

experiment = {
    "run_dir": run_path,
    "task": "RANGER-CR10-TELEOP-HIGH",
    "num_envs": 4096,
    "iterations": len(train),
    "seed": 42,
    "init_checkpoint": "models/ranger_cr10/model_9999.pt",
    "save_interval": 250,
    "differences_from_4_10": "new default pose/TCP, high box Z 0.40..0.60, reset joint scale 1.0, replay orientation subset",
    "checkpoints": manifest.get("checkpoints", []),
    "eval_groups": {k: list(v) if v else "all" for k, v in GROUPS.items()},
}
(EXP / "experiment_config.json").write_text(json.dumps(experiment, indent=1))
print(f"wrote {EXP / 'checkpoint_evaluation.csv'} ({len(rows)} rows)")
print(f"wrote {EXP / 'checkpoint_summary.csv'} ({len(summary_rows)} rows)")
print(f"wrote {EXP / 'training_summary.md'}")
print(f"wrote {EXP / 'experiment_config.json'}")
if best:
    print("best", best[1], best[2])
