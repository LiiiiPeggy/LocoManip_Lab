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

"""Stage 4.16 paper figures from the raw CSV/JSONL. All figures are regenerable."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "stage416" / "paper_data"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
REGIONS = ("low", "mid", "transition", "high")
COLORS = dict(zip(REGIONS, (BLUE, ORANGE, AQUA, YELLOW)))
MUTED, GRID = "#52514e", "#e5e4df"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def roll(s, n=100):
    return s.rolling(n, min_periods=1).mean()


train = pd.read_csv(ROOT / "outputs/stage416/ppo_precision_20k_seed42/training_metrics.csv")
old = pd.read_csv(ROOT / "outputs/stage415/ppo_centered_full_10k_seed42/training_metrics.csv")
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for ax, (col, label) in zip(axes.flat, (("Train_mean_reward", "Mean reward"), ("Metrics_ee_pose_success", "EE success 50 mm/5°"),
                                        ("Metrics_ee_pose_position_error", "Position error (m)"), ("Metrics_ee_pose_orientation_error", "Orientation error (rad)"))):
    ax.plot(old.iteration, roll(old[col]), color=BLUE, lw=1.5, label="Stage 4.15 10k")
    ax.plot(train.iteration, roll(train[col]), color=ORANGE, lw=1.7, label="Stage 4.16 20k")
    ax.set_ylabel(label); ax.set_xlabel("PPO iteration"); ax.set_ylim(bottom=0)
axes[0, 0].legend()
fig.suptitle("Training convergence: Stage 4.15 vs 4.16")
save(fig, "fig01_training_curves")

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
axes[0, 0].plot(train.iteration, roll(train.kl_mean), color=BLUE); axes[0, 0].set_ylabel("KL mean")
axes[0, 1].plot(train.iteration, train.learning_rate, color=ORANGE); axes[0, 1].set_ylabel("learning rate"); axes[0, 1].set_yscale("log")
axes[1, 0].plot(train.iteration, roll(train.value_loss), color=AQUA); axes[1, 0].set_ylabel("value loss")
axes[1, 1].plot(train.iteration, roll(train.action_std_0), color=YELLOW, label="action std 0")
axes[1, 1].plot(train.iteration, roll(train.action_std_3), color=BLUE, label="action std 3")
axes[1, 1].set_ylabel("action std"); axes[1, 1].legend()
for ax in axes.flat: ax.set_xlabel("PPO iteration")
fig.suptitle("PPO optimisation diagnostics, Stage 4.16")
save(fig, "fig02_optimization")

summary = pd.read_csv(ROOT / "outputs/stage416/ppo_precision_20k_seed42/checkpoint_summary_selection.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for region in REGIONS:
    axes[0].plot(summary.iteration, summary[f"{region}_success50"], color=COLORS[region], lw=1.8, label=region)
    axes[1].plot(summary.iteration, summary[f"{region}_success30"], color=COLORS[region], lw=1.8, label=region)
axes[0].set_title("50 mm / 5° (selection)"); axes[1].set_title("30 mm / 2° (selection)")
for ax in axes: ax.set_xlabel("PPO iteration"); ax.set_ylabel("success"); ax.set_ylim(0, 1); ax.legend(ncol=4)
save(fig, "fig03_selection_success")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for region in REGIONS:
    axes[0].plot(summary.iteration, summary[f"{region}_pos_mm"], color=COLORS[region], lw=1.8, label=region)
    axes[1].plot(summary.iteration, summary[f"{region}_rot_deg"], color=COLORS[region], lw=1.8, label=region)
axes[0].set_title("Position error (mm)"); axes[1].set_title("Orientation error (deg)")
for ax in axes: ax.set_xlabel("PPO iteration"); ax.set_ylabel("error"); ax.legend(ncol=4)
save(fig, "fig04_selection_errors")

special_rows = []
for path in sorted(glob.glob(str(ROOT / "outputs/stage416/ppo_precision_20k_seed42/eval_special_*.csv"))):
    it = int(path.split("_")[-1].split(".")[0]); df = pd.read_csv(path); g = df.groupby("category")[["pos_mean_mm", "rot_mean_deg", "success50_5_frac"]].mean()
    special_rows.append({"iteration": it, "default_pos": g.loc["default", "pos_mean_mm"], "default_rot": g.loc["default", "rot_mean_deg"],
                         "default_s50": g.loc["default", "success50_5_frac"], "high60_pos": g.loc["high_60_pitch30", "pos_mean_mm"],
                         "high60_rot": g.loc["high_60_pitch30", "rot_mean_deg"], "high60_s50": g.loc["high_60_pitch30", "success50_5_frac"]})
sp = pd.DataFrame(special_rows).sort_values("iteration")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
axes[0].plot(sp.iteration, sp.default_pos, color=BLUE, marker="o", label="default position")
axes[0].plot(sp.iteration, sp.high60_pos, color=ORANGE, marker="s", label="high_60 position")
axes[0].set_ylabel("position error (mm)"); axes[0].legend()
axes[1].plot(sp.iteration, sp.default_s50, color=BLUE, marker="o", label="default success 50/5")
axes[1].plot(sp.iteration, sp.high60_s50, color=ORANGE, marker="s", label="high_60 success 50/5")
axes[1].set_ylabel("success"); axes[1].set_ylim(0, 1); axes[1].legend()
for ax in axes: ax.set_xlabel("checkpoint iteration")
fig.suptitle("Default hold and Z+0.60/Pitch+30 at candidate checkpoints")
save(fig, "fig05_specials")

held = {}
for tag in ("415_9000", "416_16000", "416_18000"):
    held[tag] = pd.read_csv(ROOT / f"outputs/stage416/ppo_precision_20k_seed42/eval_heldout_{tag}.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(REGIONS)); width = 0.26
for offset, (tag, df), color, name in zip((-0.26, 0, 0.26), held.items(), (BLUE, AQUA, ORANGE),
                                           ("Stage 4.15 9000", "4.16 16000", "4.16 18000")):
    vals = [df[df.category == r].pos_mean_mm.mean() for r in REGIONS]
    axes[0].bar(x + offset, vals, width=width, color=color, label=name)
    vals = [df[df.category == r].rot_mean_deg.mean() for r in REGIONS]
    axes[1].bar(x + offset, vals, width=width, color=color, label=name)
for ax, title in zip(axes, ("Held-out position error (mm)", "Held-out orientation error (deg)")):
    ax.set_xticks(x, REGIONS); ax.set_title(title); ax.set_ylabel("error")
axes[0].legend()
save(fig, "fig06_heldout_compare")

steady = pd.read_json(ROOT / "outputs/stage416/ppo_precision_20k_seed42/eval_steady_416_18000_raw.jsonl", lines=True)
steady["target_key"] = steady.target_b.astype(str); last = steady[steady.step >= 30]
agg = last.groupby(["category", "seed", "target_key"]).agg(p50=("success50_5", "mean"), p30=("success30_2", "mean"), pos=("pos_err_mm", "mean"), rot=("rot_err_deg", "mean")).reset_index()
g = agg.groupby("category")[["p50", "p30", "pos", "rot"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(REGIONS))
axes[0].bar(x - 0.2, [g.loc[r, "p50"] for r in REGIONS], width=0.36, color=BLUE, label="50 mm/5°")
axes[0].bar(x + 0.2, [g.loc[r, "p30"] for r in REGIONS], width=0.36, color=ORANGE, label="30 mm/2°")
axes[0].set_xticks(x, REGIONS); axes[0].set_ylim(0, 1); axes[0].set_ylabel("success"); axes[0].legend()
axes[1].bar(x - 0.2, [g.loc[r, "pos"] for r in REGIONS], width=0.36, color=BLUE, label="position")
axes[1].bar(x + 0.2, [g.loc[r, "rot"] for r in REGIONS], width=0.36, color=ORANGE, label="orientation")
axes[1].set_xticks(x, REGIONS); axes[1].set_ylabel("error"); axes[1].legend()
fig.suptitle("6 s steady hold, model_18000 (last 30 steps)")
save(fig, "fig07_steady")

muj = pd.read_csv(ROOT / "outputs/stage416/mujoco_best/mujoco_full_test.csv")
phases = [p for p in ("default_hold", "low", "high", "high_pitch30", "chassis_arm") if p in set(muj.phase)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(phases, [muj[muj.phase == p].pos_err_mm.mean() for p in phases], color=BLUE)
axes[0].set_ylabel("position error (mm)"); axes[0].tick_params(axis="x", rotation=30)
axes[1].bar(phases, [muj[muj.phase == p].rot_err_deg.mean() for p in phases], color=ORANGE)
axes[1].set_ylabel("orientation error (deg)"); axes[1].tick_params(axis="x", rotation=30)
fig.suptitle("MuJoCo keyboard phases, model_18000")
save(fig, "fig08_mujoco")

fine_path = ROOT / "outputs/stage416/ppo_precision_20k_seed42/checkpoint_fine_collision.json"
if fine_path.is_file():
    fine = pd.DataFrame(json.loads(fine_path.read_text()))
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [r for r in REGIONS if r in set(fine.category)]
    for i, region in enumerate(labels):
        vals = fine[fine.category == region].min_clearance_mm.to_numpy()
        ax.scatter(np.full(len(vals), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(vals)), vals, color=COLORS[region], s=20, label=region)
    ax.axhline(15, color=ORANGE, ls="--", lw=1.5, label="15 mm")
    ax.set_xticks(range(len(labels)), labels); ax.set_ylabel("min clearance (mm)"); ax.legend(ncol=5)
    ax.set_title("model_18000 fixed-trajectory fine clearance (every 5 steps)")
    save(fig, "fig09_fine")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, metric, title in ((axes[0], "success50", "50 mm/5° success"), (axes[1], "success30", "30 mm/2° success")):
    x = np.arange(len(REGIONS))
    for offset, it, color, name in ((-0.2, 18000, BLUE, "model_18000 (selected)"), (0.2, 19999, ORANGE, "model_19999 (final)")):
        row = summary[summary.iteration == it].iloc[0]
        ax.bar(x + offset, [row[f"{r}_{metric}"] for r in REGIONS], width=0.36, color=color, label=name)
    ax.set_xticks(x, REGIONS); ax.set_title(title); ax.set_ylim(0, 1)
axes[0].set_ylabel("success"); axes[0].legend()
save(fig, "fig10_best_vs_final")
print(f"wrote figures to {OUT}")
