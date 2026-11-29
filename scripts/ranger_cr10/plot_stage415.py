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

"""Paper figures for the Stage 4.14 high run and the Stage 4.15 full workspace.

Every figure is written as PNG, PDF and SVG under ``outputs/stage415/paper_data``.
The four-region categorical palette is the reference palette's fixed order
(blue/orange/aqua/yellow); the validator reports a contrast WARN for aqua/yellow, so every
figure with those series also carries a legend and direct labels, and the numerical table
is written next to the figures. Scatter figures use small multiples with a single actual
colour instead of four overlapping categorical colours.

Run:
    python scripts/ranger_cr10/plot_stage415.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "stage415" / "paper_data"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
REGION_COLORS = {"low": BLUE, "mid": ORANGE, "transition": AQUA, "high": YELLOW}
REGIONS = tuple(REGION_COLORS)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def rolling(series: pd.Series, window: int = 100) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


# ---------------------------------------------------------------------------
# 1 training curves, 4.14 vs 4.15
# ---------------------------------------------------------------------------
t414 = pd.read_csv(ROOT / "outputs/stage414_high/ppo_high060_10k_seed42/training_metrics.csv")
t415 = pd.read_csv(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/training_metrics.csv")
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
panels = [
    ("Train_mean_reward", "Mean reward", 1.0),
    ("Metrics_ee_pose_success", "EE pose success (50 mm / 5°)", 1.0),
    ("Metrics_ee_pose_position_error", "EE position error (m)", 1.0),
    ("Metrics_ee_pose_orientation_error", "EE orientation error (rad)", 1.0),
]
for ax, (column, label, scale) in zip(axes.flat, panels):
    for data, name, color in ((t414, "Stage 4.14 high (10k)", BLUE), (t415, "Stage 4.15 full (10k)", ORANGE)):
        y = rolling(data[column] * scale)
        ax.plot(data["iteration"], y, color=color, lw=1.8, label=name)
    ax.set_ylabel(label)
    ax.set_xlabel("PPO iteration")
    ax.set_ylim(bottom=0)
axes[0, 0].legend(loc="lower right")
fig.suptitle("Training convergence: Stage 4.14 high task vs Stage 4.15 full workspace")
save(fig, "fig01_training_curves")

# ---------------------------------------------------------------------------
# 2/3 region success and errors vs checkpoint
# ---------------------------------------------------------------------------
summary = pd.read_csv(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/checkpoint_summary_selection.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for region in REGIONS:
    axes[0].plot(summary.iteration, summary[f"{region}_success50"], color=REGION_COLORS[region], lw=1.8, label=region)
    axes[1].plot(summary.iteration, summary[f"{region}_success30"], color=REGION_COLORS[region], lw=1.8, label=region)
axes[0].set_title("50 mm / 5° success (stepwise)")
axes[1].set_title("30 mm / 2° success (stepwise)")
for ax in axes:
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("success fraction")
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, loc="upper left")
save(fig, "fig02_region_success")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for region in REGIONS:
    axes[0].plot(summary.iteration, summary[f"{region}_pos_mm"], color=REGION_COLORS[region], lw=1.8, label=region)
    axes[1].plot(summary.iteration, summary[f"{region}_rot_deg"], color=REGION_COLORS[region], lw=1.8, label=region)
axes[0].set_title("Position error (mm, stepwise mean)")
axes[1].set_title("Orientation error (deg, stepwise mean)")
for ax in axes:
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("error")
    ax.legend(ncol=4, loc="upper right")
save(fig, "fig03_region_errors")

# ---------------------------------------------------------------------------
# 4 height / pitch performance at the selected checkpoint
# ---------------------------------------------------------------------------
sel = pd.read_csv(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/eval_selection.csv")
sel = sel[sel.iteration == 9000]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for region in REGIONS:
    sub = sel[sel.category == region]
    axes[0].scatter(sub.dz * 1000, sub.pos_mean_mm, s=22, color=REGION_COLORS[region], label=region, alpha=0.8)
    axes[1].scatter(sub.pitch_deg, sub.rot_mean_deg, s=22, color=REGION_COLORS[region], label=region, alpha=0.8)
axes[0].set_xlabel("target ΔZ from default (mm)")
axes[0].set_ylabel("position error (mm)")
axes[1].set_xlabel("target pitch (deg)")
axes[1].set_ylabel("orientation error (deg)")
axes[0].set_title("Position error vs height")
axes[1].set_title("Orientation error vs pitch")
axes[0].legend(ncol=4, loc="upper left")
save(fig, "fig04_height_pitch")

# ---------------------------------------------------------------------------
# 5 target vs actual, 3D small multiples
# ---------------------------------------------------------------------------
raw = pd.read_json(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/eval_selection_raw.jsonl", lines=True)
raw = raw[raw.iteration == 9000].copy()
raw["target_key"] = raw["target_b"].astype(str)
last = raw[raw.step == raw.groupby(["seed", "category", "target_key"]).step.transform("max")]
fig = plt.figure(figsize=(11, 8))
for index, region in enumerate(REGIONS, 1):
    ax = fig.add_subplot(2, 2, index, projection="3d")
    sub = last[last.category == region]
    tgt = np.array([list(v) for v in sub.target_b])
    act = np.array([list(v) for v in sub.tcp_b])
    ax.scatter(tgt[:, 0], tgt[:, 1], tgt[:, 2], s=30, facecolors="none", edgecolors=MUTED, label="target")
    ax.scatter(act[:, 0], act[:, 1], act[:, 2], s=22, color=BLUE, label="actual")
    ax.set_title(region)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="upper left")
fig.suptitle("Target vs reached TCP at the selected checkpoint (model_9000)")
save(fig, "fig05_target_actual_3d")

# ---------------------------------------------------------------------------
# 6 workspace projections
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (i, j, labels) in zip(axes, ((0, 1, ("X (m)", "Y (m)")), (0, 2, ("X (m)", "Z (m)")), (1, 2, ("Y (m)", "Z (m)")))):
    tgt = np.array([list(v) for v in last.target_b])
    act = np.array([list(v) for v in last.tcp_b])
    ax.scatter(tgt[:, i], tgt[:, j], s=18, facecolors="none", edgecolors=MUTED, label="target", alpha=0.6)
    ax.scatter(act[:, i], act[:, j], s=14, color=BLUE, label="reached", alpha=0.7)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_aspect("equal", adjustable="box")
axes[0].legend(loc="upper left")
fig.suptitle("Safe target envelope and reached workspace (model_9000, selection targets)")
save(fig, "fig06_workspace_projections")

# ---------------------------------------------------------------------------
# 7 typical trajectory
# ---------------------------------------------------------------------------
traj = raw[(raw.seed == 42) & (raw.category == "high_60_pitch30")].sort_values("step")
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for axis, color, label in zip(range(3), (BLUE, ORANGE, AQUA), ("X", "Y", "Z")):
    axes[0].plot(traj.step, [v[axis] for v in traj.target_b], color=color, ls="--", lw=1.2)
    axes[0].plot(traj.step, [v[axis] for v in traj.tcp_b], color=color, lw=1.8, label=label)
axes[0].set_ylabel("TCP position (m)")
axes[0].legend(ncol=3)
axes[1].plot(traj.step, traj.pos_err_mm, color=BLUE, lw=1.8, label="position error (mm)")
axes[1].plot(traj.step, traj.rot_err_deg, color=ORANGE, lw=1.8, label="orientation error (deg)")
axes[1].set_xlabel("policy step (10 Hz)")
axes[1].set_ylabel("error")
axes[1].legend()
fig.suptitle("Typical Z+0.60 / Pitch+30 trajectory (model_9000, seed 42)")
save(fig, "fig07_typical_trajectory")

# ---------------------------------------------------------------------------
# 8 chassis + arm
# ---------------------------------------------------------------------------
muj = pd.read_csv(ROOT / "outputs/stage415/mujoco_best/mujoco_full_test.csv")
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(muj.sim_time_s, muj.base_vx, color=BLUE, lw=1.8)
axes[0].set_ylabel("base vx (m/s)")
axes[0].set_title("MuJoCo chassis + arm teleoperation (model_9000)")
axes[1].plot(muj.sim_time_s, muj.pos_err_mm, color=ORANGE, lw=1.8)
axes[1].set_ylabel("TCP position error (mm)")
axes[1].set_xlabel("simulation time (s)")
start = muj[muj.phase == "chassis_arm"].sim_time_s.min()
end = muj[muj.phase == "chassis_arm"].sim_time_s.max()
for ax in axes:
    ax.axvspan(start, end, color=GRID, alpha=0.6, label="chassis + arm" if ax is axes[0] else None)
axes[0].legend(loc="upper left")
save(fig, "fig08_chassis_arm")

# ---------------------------------------------------------------------------
# 9 clearance distributions
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
pool_path = ROOT / "outputs/stage415/pool_fine_validation.json"
if pool_path.is_file():
    pool = json.loads(pool_path.read_text())
    values = [r["min_mm"] for r in pool["rows"] if r["reachable"]]
    axes[0].hist(values, bins=40, color=BLUE, alpha=0.85)
    axes[0].axvline(15, color=ORANGE, lw=1.5, ls="--", label="15 mm")
    axes[0].set_title(f"Training pool fine clearance (n={len(values)})")
    axes[0].legend()
else:
    axes[0].text(0.5, 0.5, "pool validation pending", ha="center")
fine_path = ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/checkpoint_fine_collision.json"
if fine_path.is_file():
    fine = pd.DataFrame(json.loads(fine_path.read_text()))
    labels = [r for r in REGIONS if r in set(fine.category)]
    for index, region in enumerate(labels):
        values = fine[fine.category == region].min_clearance_mm.to_numpy()
        axes[1].scatter(np.full(len(values), index) + np.random.default_rng(0).uniform(-0.08, 0.08, len(values)),
                        values, s=18, color=REGION_COLORS[region], label=region, alpha=0.8)
    axes[1].axhline(15, color=ORANGE, lw=1.5, ls="--")
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_title("Fixed-trajectory fine clearance (model_9000)")
    axes[1].set_ylabel("min clearance (mm)")
    axes[1].legend(ncol=4)
else:
    axes[1].text(0.5, 0.5, "fine evaluation pending", ha="center")
save(fig, "fig09_clearance")

# ---------------------------------------------------------------------------
# 10 selected vs final checkpoint
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, metric, title in ((axes[0], "success50", "50 mm / 5° success"), (axes[1], "success30", "30 mm / 2° success")):
    x = np.arange(len(REGIONS))
    for offset, iteration, color, name in ((-0.2, 9000, BLUE, "model_9000 (selected)"), (0.2, 9999, ORANGE, "model_9999 (final)")):
        row = summary[summary.iteration == iteration].iloc[0]
        ax.bar(x + offset, [row[f"{region}_{metric}"] for region in REGIONS], width=0.36, color=color, label=name)
    ax.set_xticks(x, REGIONS)
    ax.set_title(title)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("success fraction")
axes[0].legend(loc="upper left")
save(fig, "fig10_best_vs_final")

# ---------------------------------------------------------------------------
# workspace layers table (kinematic / safe target / PPO effective)
# ---------------------------------------------------------------------------
layers = []
region_raw = json.loads((ROOT / "outputs/stage415/region_validation_raw_box.json").read_text())["summary"]
held = pd.read_csv(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/eval_heldout.csv")
for region in REGIONS:
    layers.append({
        "region": region,
        "kinematic_reachable_raw_box": region_raw[region]["reach"] / region_raw[region]["n"],
        "fine_safe_pool": (
            (pool["per_region"][region]["reachable"] - pool["per_region"][region]["below_15mm"] - pool["per_region"][region]["intersects"])
            / max(1, sum(1 for r in pool["rows"] if r["region"] == region))
        ) if pool_path.is_file() else np.nan,
        "ppo_effective_heldout_50_5": held[held.category == region].success50_5_frac.mean(),
        "ppo_effective_heldout_30_2": held[held.category == region].success30_2_frac.mean(),
    })
pd.DataFrame(layers).to_csv(OUT / "workspace_layers.csv", index=False)
print(f"wrote figures and tables to {OUT}")
