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

"""Detached monitor for the 10k high-task PPO run.

Every ``--interval`` seconds it records:

* whether the training PID is alive, plus its RSS and (if available) the GPU memory;
* the run directory, iteration count from the metrics JSONL, latest LR/KL/losses;
* finiteness of the PPO record fields and a small set of severe-failure rules;
* new checkpoints with iteration and SHA-256;
* GPU memory, disk free space and the training log tail.

Severe failures (non-finite parameters/losses/action std, or a KL mean above 50 for three
consecutive iterations after the first) send SIGTERM to the training process after writing a
``STOP_ISSUED`` marker; a single finite value-loss or KL spike does not. The monitor itself
never touches the run's files except its own status files.

Run detached:
    setsid nohup python scripts/ranger_cr10/monitor_high_training.py ... &
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pid", type=int, required=True)
ap.add_argument("--run-root", default="logs/rsl_rl/ranger_cr10_teleop_high")
ap.add_argument("--run-name", default="high060_ft_10k_seed42")
ap.add_argument("--metrics", default="outputs/stage414_high/ppo_high060_10k_seed42/training_metrics.jsonl")
ap.add_argument("--out", default="outputs/stage414_high/ppo_high060_10k_seed42")
ap.add_argument("--interval", type=float, default=60.0)
ap.add_argument("--max-hours", type=float, default=24.0)
args = ap.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
STATUS = OUT / "status.json"
MANIFEST = OUT / "checkpoint_manifest.json"
LOG = OUT / "monitor.log"
STOP = OUT / "STOP_ISSUED"
METRICS = Path(args.metrics)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def gpu() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:  # pragma: no cover - diagnostic
        return f"unavailable: {exc}"


def find_run() -> Path | None:
    root = Path(args.run_root)
    if not root.is_dir():
        return None
    candidates = sorted([p for p in root.iterdir() if p.is_dir() and args.run_name in p.name])
    return candidates[-1] if candidates else None


def read_metrics() -> list[dict]:
    if not METRICS.is_file():
        return []
    rows = []
    with METRICS.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def severe(rows: list[dict]) -> tuple[bool, str]:
    if not rows:
        return False, ""
    last = rows[-1]
    checks = {
        "params_finite": last.get("params_finite") is not False,
        "value_loss": finite(last.get("value_loss")),
        "surrogate_loss": finite(last.get("surrogate_loss")),
        "entropy": finite(last.get("entropy")),
        "learning_rate": finite(last.get("learning_rate")) and (last.get("learning_rate") or 0) > 0,
        "kl_mean": finite(last.get("kl_mean")),
        "action_std": all(finite(v) for v in (last.get("action_std") or [])),
    }
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        return True, f"non-finite/invalid fields: {bad}"
    if len(rows) >= 4:
        tail = rows[-3:]
        if all(finite(r.get("kl_mean")) and r["kl_mean"] > 50.0 for r in tail):
            return True, "KL mean above 50 for three consecutive iterations"
    return False, ""


def scan_checkpoints(run: Path | None, manifest: dict) -> dict:
    if run is None or not run.is_dir():
        return manifest
    known = {entry["file"] for entry in manifest.get("checkpoints", [])}
    for path in sorted(run.glob("model_*.pt"), key=lambda p: p.stat().st_mtime):
        if path.name in known:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            iteration = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            iteration = None
        manifest.setdefault("checkpoints", []).append(
            {
                "file": path.name,
                "iteration": iteration,
                "path": str(path),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        )
    return manifest


def write_atomic(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def main() -> None:
    started = time.time()
    manifest = {"checkpoints": []}
    if MANIFEST.is_file():
        try:
            manifest = json.loads(MANIFEST.read_text())
        except json.JSONDecodeError:
            pass
    with LOG.open("a") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] monitor start pid={args.pid}\n")
    while True:
        now = time.time()
        running = alive(args.pid)
        run = find_run()
        rows = read_metrics()
        stop, reason = severe(rows)
        manifest = scan_checkpoints(run, manifest)
        write_atomic(MANIFEST, manifest)
        status = {
            "pid": args.pid,
            "running": running,
            "elapsed_hours": (now - started) / 3600.0,
            "run_dir": None if run is None else str(run),
            "metrics_records": len(rows),
            "last_iteration": None if not rows else rows[-1].get("index"),
            "last_learning_rate": None if not rows else rows[-1].get("learning_rate"),
            "last_kl_mean": None if not rows else rows[-1].get("kl_mean"),
            "last_value_loss": None if not rows else rows[-1].get("value_loss"),
            "checkpoints": len(manifest.get("checkpoints", [])),
            "gpu": gpu(),
            "disk_free_gb": round(shutil.disk_usage("/").free / 1e9, 2),
            "severe": stop,
            "severe_reason": reason,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        write_atomic(STATUS, status)
        with LOG.open("a") as handle:
            handle.write(json.dumps(status) + "\n")
        if stop and not STOP.exists() and running:
            STOP.write_text(reason + "\n")
            try:
                os.kill(args.pid, signal.SIGTERM)
            except OSError:
                pass
            with LOG.open("a") as handle:
                handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] SIGTERM pid={args.pid}: {reason}\n")
        if not running or (now - started) / 3600.0 >= args.max_hours:
            with LOG.open("a") as handle:
                handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] monitor stop running={running}\n")
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
