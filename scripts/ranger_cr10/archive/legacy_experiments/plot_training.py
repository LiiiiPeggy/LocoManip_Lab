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

"""Paper figures for the 10k +0.60 m PPO run.

Reads ``training_metrics.csv`` (training rollout, one row per PPO iteration) and, when it
exists, ``checkpoint_evaluation.csv`` (fixed-command evaluation at the selected checkpoints,
three evaluation seeds). Training curves and fixed-test curves are kept visually separate:
solid thin = raw training values, dashed = rolling mean with the window stated in the legend,
markers = fixed-test means with the per-seed spread.

Figures 4, 5, 8 and 9 need the fixed-test CSV; if it is absent they are written as explicit
"N/A" placeholders, never fabricated.

Run:
    python scripts/ranger_cr10/archive/legacy_experiments/plot_training.py \
        --experiment-dir outputs/stage414_high/ppo_high060_10k_seed42
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--experiment-dir", default="outputs/stage414_high/ppo_high060_10k_seed42")
ap.add_argument("--window", type=int, default=50, help="rolling-mean window in iterations")
args = ap.parse_args()

EXP = Path(args.experiment_dir)
FIG = EXP / "figures"
DATA = EXP / "figure_data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def num(row, key, scale=1.0):
    value = row.get(key)
    if value in (None, "", "None"):
        return math.nan
    try:
        return float(value) * scale
    except ValueError:
        return math.nan


def rolling(values, window):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or window <= 1:
        return arr
    out = np.full_like(arr, np.nan)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        seg = arr[lo : i + 1]
        finite = seg[np.isfinite(seg)]
        if len(finite):
            out[i] = finite.mean()
    return out


train = load_csv(EXP / "training_metrics.csv")
eval_rows = load_csv(EXP / "checkpoint_evaluation.csv")
it = np.array([num(r, "iteration") for r in train]) if train else np.array([])
steps = np.array([num(r, "env_steps") for r in train]) if train else np.array([])
W = args.window


def raw_and_smooth(ax, key, scale=1.0, label=None, color=None):
    y = np.array([num(r, key, scale) for r in train])
    if len(y) == 0:
        return
    ax.plot(it, y, color=color, alpha=0.25, linewidth=0.6)
    ax.plot(it, rolling(y, W), color=color, linewidth=1.4,
            label=label or f"{key} (rolling {W})")
    ax.set_xlabel("PPO iteration")
    ax.legend(fontsize=7)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def placeholder(name, text):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color="0.3")
    save(fig, name)


# 1. PPO convergence -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.4))
raw_and_smooth(ax, "Train_mean_reward", label=f"mean episode reward (rolling {W})", color="tab:blue")
ax.set_ylabel("Episode reward")
ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ticks = ax.get_xticks()
ax2.set_xticks(ticks)
ax2.set_xticklabels([f"{int(t * 98304 / 1e6):.0f}M" for t in ticks], fontsize=7)
ax2.set_xlabel("Environment steps", fontsize=8)
save(fig, "fig01_reward_convergence")

# 2/3. tracking errors (training rollout) ---------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.2))
raw_and_smooth(ax, "Metrics_ee_pose_position_error", scale=1000.0,
               label=f"TCP position error, mm (rolling {W})", color="tab:orange")
ax.set_ylabel("TCP position error (mm)")
save(fig, "fig02_position_error")

fig, ax = plt.subplots(figsize=(7, 3.2))
y = np.array([num(r, "Metrics_ee_pose_orientation_error") for r in train])
if len(y):
    ax.plot(it, np.degrees(y), color="tab:green", alpha=0.25, linewidth=0.6)
    ax.plot(it, np.degrees(rolling(y, W)), color="tab:green", linewidth=1.4,
            label=f"TCP orientation error, deg (rolling {W})")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("TCP orientation error (deg)")
    ax.legend(fontsize=7)
save(fig, "fig03_orientation_error")

# 4/5. fixed-test success --------------------------------------------------------------
def eval_success(group):
    out = []
    for checkpoint_iter in sorted({int(float(r["iteration"])) for r in eval_rows}):
        sub = [r for r in eval_rows if int(float(r["iteration"])) == checkpoint_iter and r.get("category") in group]
        num_ok = sum(int(float(r["success50_5_num"])) for r in sub)
        den = sum(int(float(r["success50_5_den"])) for r in sub)
        out.append((checkpoint_iter, 100.0 * num_ok / den if den else math.nan, num_ok, den))
    return out


if eval_rows:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for label, group, color in (
        ("high Z 0.40-0.60", ("high_40", "high_50", "high_60"), "tab:blue"),
        ("Pitch +30", ("pitch_pos",), "tab:green"),
        ("Replay (old workspace)", ("replay_default", "replay_far"), "tab:red"),
    ):
        data = eval_success(group)
        if data:
            xs = [d[0] for d in data]
            ys = [d[1] for d in data]
            ax.plot(xs, ys, marker="o", label=label, color=color)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Fixed-test success 50 mm / 5 deg (%)")
    ax.legend(fontsize=7)
    save(fig, "fig04_high_success")
else:
    placeholder("fig04_high_success", "N/A - fixed-test evaluation runs after training")

if eval_rows:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for label, cat, color in (
        ("replay: old default", "replay_default", "tab:orange"),
        ("replay: far old target", "replay_far", "tab:red"),
    ):
        data = [d for d in eval_success((cat,))]
        if data:
            ax.plot([d[0] for d in data], [d[1] for d in data], marker="o", label=label, color=color)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Replay success 50 mm / 5 deg (%)")
    ax.legend(fontsize=7)
    save(fig, "fig05_replay_success")
else:
    placeholder("fig05_replay_success", "N/A - fixed-test evaluation runs after training")

# 6. numerical stability ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(7, 6.2), sharex=True)
for ax, key, color, ylabel in (
    (axes[0], "value_loss", "tab:red", "Value loss"),
    (axes[1], "kl_mean", "tab:purple", "KL mean"),
    (axes[2], "learning_rate", "tab:brown", "Learning rate"),
):
    y = np.array([num(r, key) for r in train])
    if len(y):
        ax.plot(it, y, color=color, alpha=0.25, linewidth=0.6)
        ax.plot(it, rolling(y, W), color=color, linewidth=1.4)
    ax.set_ylabel(ylabel)
axes[-1].set_xlabel("PPO iteration")
save(fig, "fig06_numerical_stability")

# 7. safety ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.2))
raw_and_smooth(ax, "Metrics_ee_pose_collision_sensor", scale=100.0,
               label=f"sensor-proxy collision env-steps, % (rolling {W})", color="tab:red")
ax.set_ylabel("Proxy collision rate (%)")
ax2 = ax.twinx()
y = np.array([num(r, "Metrics_ee_pose_min_clearance", 1000.0) for r in train])
if len(y):
    ax2.plot(it, rolling(y, W), color="tab:gray", linewidth=1.1,
             linestyle="--", label="min clearance, mm")
    ax2.set_ylabel("Proxy min clearance (mm)")
ax2.legend(loc="lower right", fontsize=7)
ax.legend(loc="upper right", fontsize=7)
save(fig, "fig07_safety")

# 8/9. error vs Z / pitch (fixed test) -------------------------------------------------
def metric_vs(value_key, name, xlabel, rotation=False):
    if not eval_rows:
        placeholder(name, "N/A - fixed-test evaluation runs after training")
        return
    last = max(int(float(r["iteration"])) for r in eval_rows)
    rows = [r for r in eval_rows if int(float(r["iteration"])) == last]
    values = sorted({float(r[value_key]) for r in rows})
    fig, ax = plt.subplots(figsize=(6, 3.2))
    means = []
    for value in values:
        sub = [r for r in rows if float(r[value_key]) == value]
        if rotation:
            means.append(float(np.mean([float(r["rot_mean_deg"]) for r in sub])))
        else:
            means.append(float(np.mean([float(r["pos_mean_mm"]) for r in sub])))
    ax.plot(values, means, marker="o", color="tab:blue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fixed-test orientation error (deg)" if rotation else "Fixed-test position error (mm)")
    ax.set_title(f"final checkpoint (iteration {last}), mean across seeds/targets", fontsize=8)
    save(fig, name)


metric_vs("dz", "fig08_error_by_height", "TCP Z offset (m)")
metric_vs("pitch_deg", "fig09_error_by_pitch", "Commanded pitch (deg)")
metric_vs("pitch_deg", "fig09b_orientation_by_pitch", "Commanded pitch (deg)", rotation=True)

# 10. performance ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True)
fps = np.array([num(r, "Perf_total_fps") for r in train])
if len(fps):
    axes[0].plot(it, fps, color="tab:blue", alpha=0.3, linewidth=0.6)
    axes[0].plot(it, rolling(fps, W), color="tab:blue", linewidth=1.4)
axes[0].set_ylabel("FPS")
cum = np.array([num(r, "elapsed_s_cumulative") for r in train]) / 3600.0
if len(cum):
    axes[1].plot(it, cum, color="tab:green", linewidth=1.2)
axes[1].set_ylabel("Cumulative time (h)")
axes[1].set_xlabel("PPO iteration")
save(fig, "fig10_training_efficiency")

# Save the plotted (raw) series alongside the figures.
if train:
    keys = ["iteration", "env_steps", "Train_mean_reward", "Metrics_ee_pose_position_error",
            "Metrics_ee_pose_orientation_error", "value_loss", "kl_mean", "learning_rate",
            "Metrics_ee_pose_collision_sensor", "Metrics_ee_pose_min_clearance",
            "Perf_total_fps", "elapsed_s_cumulative"]
    with (DATA / "training_curves_raw.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(train)

print(f"figures written to {FIG}")
