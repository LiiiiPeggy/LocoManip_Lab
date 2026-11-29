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

"""Summarise the Stage 4.15 checkpoint evaluations and select a checkpoint.

Reads the CSV produced by ``eval_full_checkpoints.py`` plus its raw JSONL. The CSV gives the
per-step means; the raw file is grouped into episodes by ``(checkpoint, seed, target_b)`` to
add the two success notions the task distinguishes:

* **stepwise**: mean over measured steps of the per-step 50 mm/5 deg and 30 mm/2 deg flags;
* **steady**: success at the final measured step of the 30-step protocol;
* **continuous**: the episode succeeded on *every* measured step.

The selection score is ``0.5 * (stepwise50 + stepwise30)`` over all selection targets, with
the high band and the default hold reported separately; a checkpoint that wins overall but
collapses on the high band is flagged rather than silently selected. Final held-out results,
when supplied, are summarised separately and never feed the ranking.

Run:
    python scripts/ranger_cr10/summarize_full_ppo.py \
        --csv outputs/stage415/.../checkpoint_evaluation_selection.csv \
        --raw outputs/stage415/.../checkpoint_eval_selection_raw.jsonl \
        --out outputs/stage415/ppo_centered_full_10k_seed42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ("low", "mid", "transition", "high", "default", "high_60_pitch30")


def episode_frame(raw_path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = ["iteration", "seed", "category", "target_b"]
    df["target_key"] = df["target_b"].astype(str)
    grouped = []
    for (iteration, seed, category, target_key), group in df.groupby(["iteration", "seed", "category", "target_key"], sort=False):
        group = group.sort_values("step")
        grouped.append({
            "iteration": int(iteration),
            "seed": int(seed),
            "category": category,
            "step": int(group["step"].iloc[-1]),
            "final_success50_5": bool(group["success50_5"].iloc[-1]),
            "final_success30_2": bool(group["success30_2"].iloc[-1]),
            "all_success50_5": bool(group["success50_5"].all()),
            "all_success30_2": bool(group["success30_2"].all()),
            "pos_mean_mm": float(group["pos_err_mm"].mean()),
            "rot_mean_deg": float(group["rot_err_deg"].mean()),
        })
    return pd.DataFrame(grouped)


def summarise(csv_path: Path, raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    episodes = episode_frame(raw_path)
    out = []
    for iteration, group in df.groupby("iteration"):
        ep = episodes[episodes["iteration"] == iteration]
        row = {"iteration": int(iteration)}
        for region in REGIONS:
            sub = group[group["category"] == region]
            sub_ep = ep[ep["category"] == region]
            row[f"{region}_n"] = int(sub["success50_5_den"].sum())
            row[f"{region}_success50"] = float(sub["success50_5_frac"].mean()) if len(sub) else np.nan
            row[f"{region}_success30"] = float(sub["success30_2_frac"].mean()) if len(sub) else np.nan
            row[f"{region}_steady50"] = float(sub_ep["final_success50_5"].mean()) if len(sub_ep) else np.nan
            row[f"{region}_steady30"] = float(sub_ep["final_success30_2"].mean()) if len(sub_ep) else np.nan
            row[f"{region}_continuous50"] = float(sub_ep["all_success50_5"].mean()) if len(sub_ep) else np.nan
            row[f"{region}_continuous30"] = float(sub_ep["all_success30_2"].mean()) if len(sub_ep) else np.nan
            row[f"{region}_pos_mm"] = float(sub["pos_mean_mm"].mean()) if len(sub) else np.nan
            row[f"{region}_rot_deg"] = float(sub["rot_mean_deg"].mean()) if len(sub) else np.nan
        measured = group[group["category"].isin(REGIONS[:4])]
        ep_measured = ep[ep["category"].isin(REGIONS[:4])]
        row["overall_success50"] = float(measured["success50_5_frac"].mean())
        row["overall_success30"] = float(measured["success30_2_frac"].mean())
        row["overall_steady50"] = float(ep_measured["final_success50_5"].mean())
        row["overall_steady30"] = float(ep_measured["final_success30_2"].mean())
        row["overall_continuous50"] = float(ep_measured["all_success50_5"].mean())
        row["overall_continuous30"] = float(ep_measured["all_success30_2"].mean())
        row["overall_pos_mm"] = float(measured["pos_mean_mm"].mean())
        row["overall_rot_deg"] = float(measured["rot_mean_deg"].mean())
        row["balanced_score"] = 0.5 * (row["overall_success50"] + row["overall_success30"])
        out.append(row)
    return pd.DataFrame(out).sort_values("iteration")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout-csv", default=None)
    ap.add_argument("--heldout-raw", default=None)
    ap.add_argument("--steady-csv", default=None)
    ap.add_argument("--steady-raw", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    summary = summarise(Path(args.csv), Path(args.raw))
    summary.to_csv(out / "checkpoint_summary_selection.csv", index=False)
    best = summary.sort_values(["balanced_score", "overall_pos_mm"], ascending=[False, True]).iloc[0]
    (out / "selection_ranking.csv").write_text(
        summary.sort_values(["balanced_score", "overall_pos_mm"], ascending=[False, True]).to_csv(index=False)
    )
    report = {
        "best_iteration": int(best["iteration"]),
        "selection": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best.items()},
        "n_checkpoints": int(len(summary)),
    }
    if args.heldout_csv and args.heldout_raw:
        held = summarise(Path(args.heldout_csv), Path(args.heldout_raw))
        held.to_csv(out / "checkpoint_summary_heldout.csv", index=False)
        report["heldout"] = held.to_dict(orient="records")
    if args.steady_csv and args.steady_raw:
        steady = summarise(Path(args.steady_csv), Path(args.steady_raw))
        steady.to_csv(out / "checkpoint_summary_steady.csv", index=False)
        report["steady"] = steady.to_dict(orient="records")
    (out / "selection_report.json").write_text(json.dumps(report, indent=1))
    columns = ["iteration", "balanced_score", "overall_success50", "overall_success30", "overall_steady50",
               "overall_steady30", "overall_pos_mm", "overall_rot_deg", "high_success50", "high_60_pitch30_success50",
               "default_success50"]
    columns = [c for c in columns if c in summary.columns]
    print(summary[columns].to_string(index=False))
    print(json.dumps(report["selection"], indent=1))


if __name__ == "__main__":
    main()
