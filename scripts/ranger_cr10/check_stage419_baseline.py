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

"""Fixed-input regression baseline for the Stage 4.19 precision task.

Runs one environment of ``RANGER-CR10-TELEOP-PRECISION`` with the deterministic actor
mean of a checkpoint and records, for every measured step, the observation, action,
reward and reward terms, TCP pose, joint positions and the clearance metrics. Two fixed
targets are exercised around the same seed:

* ``default``: the authored default TCP pose;
* ``selection0``: the first target of the Stage 4.16 selection plan.

The environment, reward weights and checkpoint are not modified. The recorded JSON is
the reference for refactor comparisons: run once before a change, then again after it
with ``--reference <baseline.json>``. The comparator checks the quantities that must be
invariant (observation, action, reward, TCP, joints, ``min_clearance``, ``collision``)
and reports the component clearance metrics separately, because their Stage 4.19 zeros
are a known logging bug and are expected to become real measurements once fixed.

Safety rules of the comparator:

* ``--out`` is required and every run must use a new filename; existing artifacts under
  ``logs/`` or ``outputs/`` are never overwritten (even with ``--overwrite``);
* ``--out`` and ``--reference`` may not resolve to the same file;
* the reference is read and validated before any output is written or the simulator starts;
* reference and current reports are validated for policy SHA-256, protocol fields,
  117-D observation, 8-D action, reward term names/weights, every array shape, NaN/Inf,
  missing fields and empty arrays before any comparison is attempted;
* shapes are compared explicitly, so NumPy broadcasting cannot turn a malformed array into
  a spurious pass.

Baseline capture (new filename each time):
    python scripts/ranger_cr10/check_stage419_baseline.py \
        --out outputs/stage419_regression/fixed_input_baseline_<tag>.json

Comparison against an existing baseline:
    python scripts/ranger_cr10/check_stage419_baseline.py \
        --out /tmp/after_<tag>.json \
        --reference outputs/stage419_regression/fixed_input_baseline_run1.json

Negative self-test of the comparator and path guards (no simulator, writes nothing):
    python scripts/ranger_cr10/check_stage419_baseline.py \
        --self-test --reference outputs/stage419_regression/fixed_input_baseline_run1.json
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--policy", default="models/ranger_cr10/stage419/model_19000.pt")
ap.add_argument("--out", default=None, help="new output JSON path (required unless --self-test)")
ap.add_argument("--reference", default=None, help="baseline JSON to compare against")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--settle-steps", type=int, default=10)
ap.add_argument("--measured-steps", type=int, default=30)
ap.add_argument("--plan", default="outputs/stage416/eval_sets/selection_targets_stage416.json")
ap.add_argument("--selection-index", type=int, default=0, help="plan index for selection0; -1 skips the phase")
ap.add_argument(
    "--overwrite",
    action="store_true",
    help="allow overwriting a non-protected existing file (logs/ and outputs/ are never overwritten)",
)
ap.add_argument("--self-test", action="store_true", help="run negative comparator/guard tests without Isaac Sim")
ap.add_argument("--atol-obs", type=float, default=1e-5)
ap.add_argument("--atol-action", type=float, default=1e-5)
ap.add_argument("--atol-reward", type=float, default=1e-5)
ap.add_argument("--atol-tcp-mm", type=float, default=1e-3)
ap.add_argument("--atol-clearance-m", type=float, default=1e-5)
args = ap.parse_args()

if args.self_test and not args.reference:
    ap.error("--self-test requires --reference")
if not args.self_test and not args.out:
    ap.error("--out is required: every regression run must use a new output filename")

ROOT = Path(__file__).resolve().parents[2]

EXPECTED_OBS_DIM = 117
EXPECTED_ACTION_DIM = 8
PROTECTED_DIRS = (ROOT / "logs", ROOT / "outputs")

# Clearance metrics registered by UniformTCPBodyPoseCommand; recorded separately because the
# Stage 4.19 component series are aliased zeros (docs/plans/ARCHITECTURE_AUDIT_2026-12-20.md).
COMPONENT_METRICS = (
    "clearance_self",
    "clearance_sensor",
    "clearance_Link3_Link5",
    "clearance_Link4_Link6",
    "clearance_Link3_Link6",
    "clearance_sensor_base_link",
    "clearance_sensor_lidar_link0",
    "clearance_sensor_d435_link",
    "collision_self",
    "collision_sensor",
)
INVARIANT_METRICS = ("min_clearance", "collision")
METRIC_KEYS = INVARIANT_METRICS + COMPONENT_METRICS
PHASE_FIELDS = (
    "steps",
    "term_names",
    "term_weights",
    "target_pos",
    "target_quat",
    "obs",
    "action",
    "reward",
    "reward_terms",
    "tcp",
    "q",
    "metrics",
)

INVARIANT_TOL = {
    "obs": args.atol_obs,
    "action": args.atol_action,
    "reward": args.atol_reward,
    "reward_terms": args.atol_reward,
    "tcp": args.atol_tcp_mm / 1000.0,
    "q": args.atol_action,
    "min_clearance": args.atol_clearance_m,
    "collision": 0.0,
}


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return (ROOT / path if not path.is_absolute() else path).resolve()


def _is_protected(path: Path) -> bool:
    resolved = path.resolve()
    for base in PROTECTED_DIRS:
        try:
            resolved.relative_to(base.resolve())
            return True
        except ValueError:
            continue
    return False


def check_output_paths(out: Path, reference: Path | None, overwrite: bool) -> None:
    """Raise ``ValueError`` if the output path is unsafe to write."""
    if reference is not None:
        same = out == reference.resolve()
        if out.exists() and reference.exists():
            with contextlib.suppress(OSError):
                same = same or os.path.samefile(out, reference)
        if same:
            raise ValueError(f"--out and --reference point to the same file: {out}")
    if out.exists():
        if _is_protected(out):
            raise ValueError(f"refusing to overwrite an existing protected artifact: {out}")
        if not overwrite:
            raise ValueError(f"{out} already exists; use a new --out or --overwrite outside logs/ and outputs/")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")


def _numeric_array(value, name: str, problems: list[str]):
    """Convert to a finite non-empty float array or record why it is invalid."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        problems.append(f"{name}: not a numeric array ({exc})")
        return None
    if arr.size == 0:
        problems.append(f"{name}: empty array")
        return None
    if not np.all(np.isfinite(arr)):
        problems.append(f"{name}: contains NaN/Inf")
        return None
    return arr


def _validate_terms(report, name: str, problems: list[str]) -> tuple[list, list]:
    terms = report.get("terms")
    if not isinstance(terms, dict):
        problems.append(f"{name}: terms is not an object")
        return [], []
    term_names = terms.get("names") if isinstance(terms.get("names"), list) else []
    term_weights = terms.get("weights") if isinstance(terms.get("weights"), list) else []
    if not term_names:
        problems.append(f"{name}: terms.names is missing or empty")
    if len(term_weights) != len(term_names):
        problems.append(f"{name}: terms.weights length {len(term_weights)} != terms.names {len(term_names)}")
    elif term_weights:
        try:
            weights = np.asarray(term_weights, dtype=float)
            if not np.all(np.isfinite(weights)):
                problems.append(f"{name}: terms.weights contains NaN/Inf")
        except (TypeError, ValueError) as exc:
            problems.append(f"{name}: terms.weights is not numeric ({exc})")
    return term_names, term_weights


def _validate_protocol(report, name: str, expected: dict, problems: list[str]) -> None:
    protocol = report.get("protocol")
    if not isinstance(protocol, dict):
        problems.append(f"{name}: protocol is not an object")
        return
    for key in ("seed", "settle_steps", "measured_steps"):
        if key not in protocol:
            problems.append(f"{name}: missing protocol.{key}")
        elif expected.get(key) is not None and protocol[key] != expected[key]:
            problems.append(f"{name}: protocol.{key}={protocol[key]!r} expected {expected[key]!r}")


def _validate_phase_arrays(phase, prefix: str, term_names: list, steps_ok: bool, expected: dict, problems):
    obs_dim = int(expected.get("obs_dim", EXPECTED_OBS_DIM))
    action_dim = int(expected.get("action_dim", EXPECTED_ACTION_DIM))
    n_terms = len(term_names)
    steps = phase.get("steps")
    specs = {
        "obs": ((steps, obs_dim) if steps_ok else None, obs_dim),
        "action": ((steps, action_dim) if steps_ok else None, action_dim),
        "reward": ((steps,) if steps_ok else None, None),
        "reward_terms": ((steps, n_terms) if steps_ok else None, n_terms),
        "tcp": ((steps, 7) if steps_ok else None, 7),
        "q": ((steps, 6) if steps_ok else None, 6),
    }
    for key, (shape, width) in specs.items():
        if key not in phase:
            continue
        arr = _numeric_array(phase[key], f"{prefix}.{key}", problems)
        if arr is None:
            continue
        if width is not None and (arr.ndim == 0 or arr.shape[-1] != width):
            problems.append(f"{prefix}.{key}: last dimension {arr.shape} does not match {width}")
        elif shape is not None and arr.shape != shape:
            problems.append(f"{prefix}.{key}: shape {arr.shape} expected {shape}")


def _validate_metrics(phase, prefix: str, steps_ok: bool, problems: list[str]) -> None:
    if "metrics" not in phase:
        return
    metrics = phase.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        problems.append(f"{prefix}.metrics: missing or empty list")
        return
    steps = phase.get("steps")
    if steps_ok and len(metrics) != steps:
        problems.append(f"{prefix}.metrics: {len(metrics)} rows expected {steps}")
    for index, row in enumerate(metrics):
        if not isinstance(row, dict):
            problems.append(f"{prefix}.metrics[{index}]: not an object")
            continue
        for mkey in METRIC_KEYS:
            if mkey not in row:
                problems.append(f"{prefix}.metrics[{index}]: missing '{mkey}'")
                continue
            value = row[mkey]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{prefix}.metrics[{index}].{mkey}: not numeric ({value!r})")
            elif not math.isfinite(float(value)):
                problems.append(f"{prefix}.metrics[{index}].{mkey}: NaN/Inf")


def _validate_phase(
    label: str, phase, name: str, term_names: list, term_weights: list, expected: dict, problems: list[str]
) -> None:
    prefix = f"{name}/{label}"
    if not isinstance(phase, dict):
        problems.append(f"{prefix}: phase is not an object")
        return
    for key in PHASE_FIELDS:
        if key not in phase:
            problems.append(f"{prefix}: missing field '{key}'")
    steps = phase.get("steps")
    steps_ok = isinstance(steps, int) and not isinstance(steps, bool) and steps > 0
    if not steps_ok:
        problems.append(f"{prefix}: steps={steps!r} is not a positive integer")
    if expected.get("measured_steps") is not None and steps_ok and steps != expected["measured_steps"]:
        problems.append(f"{prefix}: steps={steps} expected {expected['measured_steps']}")
    if "term_names" in phase and list(phase.get("term_names") or []) != term_names:
        problems.append(f"{prefix}: term_names do not match report.terms.names")
    if "term_weights" in phase:
        weights = _numeric_array(phase.get("term_weights"), f"{prefix}.term_weights", problems)
        if weights is not None and term_weights:
            ref_weights = np.asarray(term_weights, dtype=float)
            if weights.shape != ref_weights.shape or float(np.max(np.abs(weights - ref_weights))) > 1e-12:
                problems.append(f"{prefix}: term_weights do not match report.terms.weights")
    for key, width in (("target_pos", 3), ("target_quat", 4)):
        if key in phase:
            arr = _numeric_array(phase.get(key), f"{prefix}.{key}", problems)
            if arr is not None and arr.shape != (width,):
                problems.append(f"{prefix}.{key}: shape {arr.shape} expected ({width},)")
    _validate_phase_arrays(phase, prefix, term_names, steps_ok, expected, problems)
    _validate_metrics(phase, prefix, steps_ok, problems)


def validate_report(report, name: str, expected: dict | None = None) -> list[str]:
    """Return a list of structural/numerical problems; empty means the report is valid.

    ``expected`` may carry ``policy_sha256``, ``seed``, ``settle_steps``, ``measured_steps``,
    ``obs_dim`` and ``action_dim``.
    """
    problems: list[str] = []
    expected = expected or {}
    if not isinstance(report, dict):
        return [f"{name}: report is not a JSON object"]
    for key in ("policy_sha256", "task", "terms", "protocol", "phases"):
        if key not in report:
            problems.append(f"{name}: missing top-level field '{key}'")
    sha = report.get("policy_sha256")
    if not (isinstance(sha, str) and len(sha) == 64):
        problems.append(f"{name}: policy_sha256 must be a 64-character string")
    elif expected.get("policy_sha256") is not None and sha != expected["policy_sha256"]:
        problems.append(f"{name}: policy_sha256 {sha} != expected {expected['policy_sha256']}")
    term_names, term_weights = _validate_terms(report, name, problems)
    _validate_protocol(report, name, expected, problems)
    phases = report.get("phases")
    if not isinstance(phases, dict) or not phases:
        problems.append(f"{name}: phases is missing or empty")
        return problems
    for label, phase in phases.items():
        _validate_phase(label, phase, name, term_names, term_weights, expected, problems)
    return problems


def compare_reports(current, reference, current_meta: dict) -> tuple[bool, list[str]]:
    """Strictly compare ``current`` with ``reference``; return (passed, printed lines)."""
    lines: list[str] = []
    expected = {
        "seed": current_meta.get("seed"),
        "settle_steps": current_meta.get("settle_steps"),
        "measured_steps": current_meta.get("measured_steps"),
        "obs_dim": EXPECTED_OBS_DIM,
        "action_dim": EXPECTED_ACTION_DIM,
        "policy_sha256": current.get("policy_sha256") if isinstance(current, dict) else None,
    }
    ref_problems = validate_report(reference, "reference")
    cur_problems = validate_report(current, "current", expected)
    for problem in ref_problems:
        lines.append(f"  INVALID reference: {problem}")
    for problem in cur_problems:
        lines.append(f"  INVALID current:   {problem}")
    if ref_problems or cur_problems:
        return False, lines

    ok = True

    def check_array(label: str, a, b, tol: float) -> None:
        nonlocal ok
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if a.shape != b.shape:
            lines.append(f"  {label:26s} shape {a.shape} vs {b.shape} -> FAIL")
            ok = False
            return
        diff = float(np.max(np.abs(a - b)))
        good = math.isfinite(diff) and diff <= tol
        lines.append(f"  {label:26s} max_abs_diff {diff:.3e} tol {tol:.1e} {'PASS' if good else 'FAIL'}")
        ok = ok and good

    def check_scalar(label: str, a, b) -> None:
        nonlocal ok
        good = a == b
        lines.append(f"  {label:26s} {a!r} vs {b!r} {'PASS' if good else 'FAIL'}")
        ok = ok and good

    check_scalar("policy_sha256", current["policy_sha256"], reference["policy_sha256"])
    check_scalar("task", current["task"], reference["task"])
    check_scalar("terms.names", current["terms"]["names"], reference["terms"]["names"])
    check_array(
        "terms.weights",
        current["terms"]["weights"],
        reference["terms"]["weights"],
        1e-12,
    )
    for key in ("seed", "settle_steps", "measured_steps"):
        check_scalar(f"protocol.{key}", current["protocol"][key], reference["protocol"][key])

    cur_phases, ref_phases = current["phases"], reference["phases"]
    for label in sorted(set(cur_phases) | set(ref_phases)):
        if label not in cur_phases or label not in ref_phases:
            side = "current" if label not in cur_phases else "reference"
            lines.append(f"  phase {label}: missing in {side} -> FAIL")
            ok = False
            continue
        cur_phase, ref_phase = cur_phases[label], ref_phases[label]
        check_scalar(f"{label}.steps", cur_phase["steps"], ref_phase["steps"])
        check_array(f"{label}.target_pos", cur_phase["target_pos"], ref_phase["target_pos"], 1e-9)
        check_array(f"{label}.target_quat", cur_phase["target_quat"], ref_phase["target_quat"], 1e-9)
        check_scalar(f"{label}.term_names", cur_phase["term_names"], ref_phase["term_names"])
        for key, tol in INVARIANT_TOL.items():
            if key in ("min_clearance", "collision"):
                va = [m[key] for m in ref_phase["metrics"]]
                vb = [m[key] for m in cur_phase["metrics"]]
            else:
                va, vb = ref_phase[key], cur_phase[key]
            check_array(f"{label}.{key}", vb, va, tol)
    return ok, lines


def _self_test(reference_path: Path) -> int:
    """Positive and negative tests of the comparator and output path guards."""
    ref = json.loads(reference_path.read_text())
    results: list[tuple[str, bool]] = []

    def run_case(label: str, mutate, expect_ok: bool) -> None:
        current = copy.deepcopy(ref)
        if mutate is not None:
            mutate(current)
        ok, _lines = compare_reports(
            current, ref, {"seed": args.seed, "settle_steps": args.settle_steps, "measured_steps": args.measured_steps}
        )
        results.append((label, ok is expect_ok))

    run_case("positive_control", None, True)

    def first_phase(current):
        return current["phases"][next(iter(current["phases"]))]

    def set_obs_shape(current, rows=None, cols=None):
        ph = first_phase(current)
        obs = ph["obs"]
        if rows is not None:
            obs = obs[:rows]
        if cols is not None:
            obs = [row[:cols] for row in obs]
        ph["obs"] = obs

    def set_metric(current, key, value=None, delete=False):
        for row in first_phase(current)["metrics"]:
            if delete:
                row.pop(key, None)
            else:
                row[key] = value

    negative_cases = {
        "obs_dim_116": lambda c: set_obs_shape(c, cols=116),
        "obs_row_missing": lambda c: set_obs_shape(c, rows=-1),
        "action_dim_7": lambda c: first_phase(c).__setitem__("action", [row[:7] for row in first_phase(c)["action"]]),
        "reward_terms_cols_2": lambda c: first_phase(c).__setitem__(
            "reward_terms", [row[:2] for row in first_phase(c)["reward_terms"]]
        ),
        "missing_reward_field": lambda c: first_phase(c).pop("reward"),
        "empty_obs": lambda c: first_phase(c).__setitem__("obs", []),
        "nan_obs": lambda c: first_phase(c)["obs"][0].__setitem__(0, float("nan")),
        "inf_tcp": lambda c: first_phase(c)["tcp"][0].__setitem__(0, float("inf")),
        "nan_reward": lambda c: first_phase(c)["reward"].__setitem__(0, float("nan")),
        "policy_sha_mismatch": lambda c: c.__setitem__("policy_sha256", "0" * 64),
        "task_mismatch": lambda c: c.__setitem__("task", "OTHER-TASK"),
        "seed_mismatch": lambda c: c["protocol"].__setitem__("seed", args.seed + 1),
        "term_name_mismatch": lambda c: (
            c["terms"]["names"].__setitem__(0, "renamed_term"),
            [p["term_names"].__setitem__(0, "renamed_term") for p in c["phases"].values()],
        ),
        "term_weight_mismatch": lambda c: (
            c["terms"]["weights"].__setitem__(0, c["terms"]["weights"][0] + 0.1),
            [p["term_weights"].__setitem__(0, p["term_weights"][0] + 0.1) for p in c["phases"].values()],
        ),
        "reward_value_changed": lambda c: first_phase(c)["reward"].__setitem__(0, first_phase(c)["reward"][0] + 1e-3),
        "min_clearance_missing": lambda c: set_metric(c, "min_clearance", delete=True),
        "min_clearance_changed": lambda c: set_metric(c, "min_clearance", 0.0),
        "phase_missing": lambda c: c["phases"].pop(next(iter(c["phases"]))),
        "obs_short_row": lambda c: first_phase(c)["obs"][1].pop(),
    }
    for label, mutate in negative_cases.items():
        run_case(f"negative_{label}", mutate, False)

    def guard_raises(label: str, fn) -> None:
        try:
            fn()
        except ValueError:
            results.append((f"guard_{label}", True))
        else:
            results.append((f"guard_{label}", False))

    guard_raises("out_equals_reference", lambda: check_output_paths(reference_path, reference_path, True))
    guard_raises("overwrite_protected_output", lambda: check_output_paths(reference_path, None, True))
    guard_raises("overwrite_existing_without_flag", lambda: check_output_paths(Path(__file__).resolve(), None, False))
    try:
        check_output_paths(Path("/tmp/__stage419_selftest_nonexistent__.json"), None, False)
    except ValueError:
        results.append(("guard_new_output_allowed", False))
    else:
        results.append(("guard_new_output_allowed", True))

    failed = [label for label, passed in results if not passed]
    for label, passed in results:
        print(f"  {label:34s} {'PASS' if passed else 'FAIL'}")
    print(f"self-test: {len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if args.self_test:
    raise SystemExit(_self_test(_resolve(args.reference)))

OUT = _resolve(args.out)
REFERENCE = _resolve(args.reference) if args.reference else None
try:
    check_output_paths(OUT, REFERENCE, args.overwrite)
except ValueError as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    raise SystemExit(2)

reference_report = None
if REFERENCE is not None:
    try:
        reference_report = json.loads(REFERENCE.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read reference {REFERENCE}: {exc}", file=sys.stderr)
        raise SystemExit(2)
    reference_problems = validate_report(reference_report, "reference")
    if reference_problems:
        print(f"ERROR: reference {REFERENCE} failed validation:", file=sys.stderr)
        for problem in reference_problems:
            print(f"  {problem}", file=sys.stderr)
        raise SystemExit(2)

app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import LeggedManip_Lab.tasks  # noqa: F401,E402
import torch  # noqa: E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_precision_env_cfg import (  # noqa: E402
    RangerCr10TeleopPrecisionEnvCfg,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.safety import clearance_summary  # noqa: E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.tcp import (  # noqa: E402
    TCP_ANCHOR_BODY,
    tcp_pose_b,
)

sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco"))
sys.path.insert(0, str(ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"))

import eval_common  # noqa: E402
import teleop_kinematics as tk  # noqa: E402
import workspace_limits as ws  # noqa: E402
from deploy_mujoco.ranger_cr10 import ranger_policy as rp  # noqa: E402

POLICY = _resolve(args.policy)

DEFAULT_POS = np.asarray(ws.STAGE415_DEFAULT_TCP_POS, dtype=np.float64)
DEFAULT_QUAT = np.asarray(rp.TCP_DEFAULT_QUAT_B, dtype=np.float64)


def selection_target(index: int):
    plan = eval_common.load_plan(ROOT / args.plan, ROOT)
    category, dx, dy, dz, roll, pitch, yaw = plan[index]
    R0 = tk.fk(np.asarray(ws.STAGE415_DEFAULT_Q))[:3, :3]
    R = tk.euler_R((math.radians(roll), math.radians(pitch), math.radians(yaw))) @ R0
    pos = DEFAULT_POS + np.array([dx, dy, dz], dtype=np.float64)
    return category, pos, R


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

torch.manual_seed(args.seed)
np.random.seed(args.seed)
env = gym.make("RANGER-CR10-TELEOP-PRECISION", cfg=cfg)
u = env.unwrapped
robot = u.scene["robot"]
anchor_id = robot.find_bodies(TCP_ANCHOR_BODY)[0][0]
base_id = robot.find_bodies("base_link")[0][0]
arm_ids, _ = robot.find_joints([f"cr10_joint{i}" for i in range(1, 7)], preserve_order=True)
cmd_term = u.command_manager.get_term("ee_pose")
rm = u.reward_manager
term_names = list(rm._term_names)
term_weights = [float(c.weight) for c in rm._term_cfgs]

actor, actor_kind = rp.load_actor(str(POLICY), "cpu")


def policy_obs(obs) -> np.ndarray:
    return obs["policy"][0].detach().cpu().numpy() if isinstance(obs, dict) else obs[0].detach().cpu().numpy()


def metrics_snapshot() -> dict:
    out = {}
    for name in METRIC_KEYS:
        tensor = cmd_term.metrics.get(name)
        if tensor is not None:
            out[name] = float(tensor[0].detach().cpu().item())
    return out


def run_phase(label: str, target_pos, target_quat) -> dict:
    obs, _ = env.reset()
    pos_t = torch.tensor(target_pos, dtype=torch.float32, device=u.device)
    quat_t = torch.tensor(target_quat, dtype=torch.float32, device=u.device)

    def set_target():
        cmd_term.pose_command_b[0, :3] = pos_t
        cmd_term.pose_command_b[0, 3:] = quat_t

    zero = torch.zeros(1, 8, device=u.device)
    for _ in range(args.settle_steps):
        set_target()
        obs, _rew, _term, _trunc, _info = env.step(zero)

    rows = {k: [] for k in ("obs", "action", "reward", "reward_terms", "tcp", "q", "metrics")}
    for _ in range(args.measured_steps):
        set_target()
        action = rp.act(actor, policy_obs(obs), "cpu")
        action_t = torch.as_tensor(action, dtype=torch.float32, device=u.device).unsqueeze(0)
        obs, reward, terminated, truncated, _info = env.step(action_t)
        tcp_b, quat_b = tcp_pose_b(robot, anchor_id, base_id)
        rows["obs"].append(policy_obs(obs).astype(float).tolist())
        rows["action"].append([float(v) for v in action])
        rows["reward"].append(float(reward[0].item()))
        rows["reward_terms"].append([float(v) for v in rm._step_reward[0].detach().cpu().numpy()])
        rows["tcp"].append(
            [float(v) for v in tcp_b[0].detach().cpu().numpy()] + [float(v) for v in quat_b[0].detach().cpu().numpy()]
        )
        rows["q"].append([float(v) for v in robot.data.joint_pos[0, arm_ids].detach().cpu().numpy()])
        rows["metrics"].append(metrics_snapshot())

    # Record what the command term returns when it resets: the metrics are cleared in place by
    # the parent CommandTerm.reset, which is the observable symptom of the alias bug.
    aliased = {}
    ids = {name: id(cmd_term.metrics[name]) for name in METRIC_KEYS if name in cmd_term.metrics}
    for name, ident in ids.items():
        aliased[name] = sum(1 for other in ids.values() if other == ident) > 1
    reset_extras = cmd_term.reset(torch.tensor([0], device=u.device))
    reset_extras = {k: float(v) for k, v in reset_extras.items() if isinstance(v, (int, float, torch.Tensor))}

    summary = clearance_summary(u, robot)
    summary_keys = sorted(summary.keys())
    summary_same = len({id(v) for v in summary.values()}) == 1
    tcp_rows = np.asarray(rows["tcp"])
    pos_err = np.linalg.norm(tcp_rows[:, :3] - np.asarray(target_pos), axis=1) * 1000.0
    rot_err = []
    R_t = tk.quat_to_R(np.asarray(target_quat, dtype=np.float64))
    for row in tcp_rows:
        R_a = tk.quat_to_R(row[3:7])
        rot_err.append(math.degrees(np.linalg.norm(tk.log_R(R_t.T @ R_a))))
    rewards = np.asarray(rows["reward"])
    return {
        "label": label,
        "target_pos": [float(v) for v in target_pos],
        "target_quat": [float(v) for v in target_quat],
        "steps": args.measured_steps,
        "term_names": term_names,
        "term_weights": term_weights,
        "obs": rows["obs"],
        "action": rows["action"],
        "reward": rows["reward"],
        "reward_terms": rows["reward_terms"],
        "tcp": rows["tcp"],
        "q": rows["q"],
        "metrics": rows["metrics"],
        "position_error_mm": [float(v) for v in pos_err],
        "orientation_error_deg": [float(v) for v in rot_err],
        "summary": {
            "reward_mean": float(rewards.mean()),
            "reward_sum": float(rewards.sum()),
            "position_error_mm_mean": float(pos_err.mean()),
            "orientation_error_deg_mean": float(np.mean(rot_err)),
            "metric_aliases_share_storage": aliased,
            "clearance_summary_keys": summary_keys,
            "clearance_summary_same_object": bool(summary_same),
            "reset_extras": reset_extras,
        },
    }


phases = {}
phases["default"] = run_phase("default", DEFAULT_POS, DEFAULT_QUAT)
if args.selection_index >= 0:
    category, pos, R = selection_target(args.selection_index)
    phases[f"selection{args.selection_index}"] = run_phase(
        f"selection{args.selection_index}", pos, np.asarray(tk.R_to_quat(R))
    )

cfg_dump = u.cfg
report = {
    "policy": str(POLICY),
    "policy_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
    "actor_kind": actor_kind,
    "task": "RANGER-CR10-TELEOP-PRECISION",
    "protocol": {
        "seed": args.seed,
        "settle_steps": args.settle_steps,
        "measured_steps": args.measured_steps,
        "action": "deterministic actor mean (policy_obs -> act)",
        "targets": "default TCP and selection plan target 0 (same fixed base pose)",
        "plan": str(args.plan),
    },
    "env": {
        "num_envs": int(cfg_dump.scene.num_envs),
        "env_spacing": float(cfg_dump.scene.env_spacing),
        "obs_corruption": bool(cfg_dump.observations.policy.enable_corruption),
        "ee_resample": [float(v) for v in cfg_dump.commands.ee_pose.resampling_time_range],
        "vel_resample": [float(v) for v in cfg_dump.commands.base_velocity.resampling_time_range],
        "default_ratio": float(getattr(cfg_dump.commands.ee_pose, "default_ratio", 0.0)),
        "target_pool_path": str(cfg_dump.commands.ee_pose.target_pool_path),
        "soft_joint_pos_limit_factor": float(cfg_dump.scene.robot.soft_joint_pos_limit_factor),
        "step_dt": float(u.step_dt),
    },
    "terms": {"names": term_names, "weights": term_weights},
    "phases": phases,
}

meta = {
    "seed": args.seed,
    "settle_steps": args.settle_steps,
    "measured_steps": args.measured_steps,
}
current_problems = validate_report(report, "current", meta)
comparison_ok = True
comparison_lines: list[str] = []
if REFERENCE is not None and reference_report is not None:
    comparison_ok, comparison_lines = compare_reports(report, reference_report, meta)
    if not comparison_ok and not comparison_lines:
        comparison_lines = ["  comparison failed"]

# Write only after the reference was read and validated, and never overwrite a protected file.
OUT.parent.mkdir(parents=True, exist_ok=True)
payload = json.dumps(report, indent=1)
if OUT.exists():
    if not args.overwrite or _is_protected(OUT):
        raise SystemExit(f"ERROR: refusing to overwrite {OUT}")
    OUT.write_text(payload)
else:
    with OUT.open("x", encoding="utf-8") as handle:
        handle.write(payload)
print(f"wrote {OUT}")
for label, ph in phases.items():
    s = ph["summary"]
    print(
        f"{label:11s} pos {s['position_error_mm_mean']:.3f} mm rot {s['orientation_error_deg_mean']:.3f} deg "
        f"reward_mean {s['reward_mean']:.6f} aliases={s['metric_aliases_share_storage']} "
        f"summary_same_object={s['clearance_summary_same_object']}"
    )
    print(f"  reset_extras: {s['reset_extras']}")
print(f"policy sha256 {report['policy_sha256']}")

if current_problems:
    print("CURRENT REPORT INVALID:")
    for problem in current_problems:
        print(f"  {problem}")
    comparison_ok = False

if REFERENCE is not None:
    print(f"\ncomparison against {REFERENCE}:")
    for line in comparison_lines:
        print(line)
    print("COMPARISON", "PASS" if comparison_ok else "FAIL")

env.close()
if not comparison_ok:
    raise SystemExit(1)
