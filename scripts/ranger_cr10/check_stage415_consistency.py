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

"""Consistency check for the Stage 4.15 defaults duplicated across the stack.

`workspace_limits.STAGE415_DEFAULT_Q` / `STAGE415_DEFAULT_TCP_POS` are the source of truth.
The MuJoCo YAMLs, the archived model manifest and the run's dumped `env.yaml` must agree with
them; this script fails loudly instead of letting a preview silently be one pose behind.
It also verifies the archived checkpoint hashes against the manifest. No training env is
created, so it runs in seconds.

Run:
    python scripts/ranger_cr10/check_stage415_consistency.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ranger_cr10"))
import workspace_limits as ws  # noqa: E402

ARCHIVE = ROOT / "models" / "ranger_cr10" / "stage415"
CONFIGS = ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"
EXPECTED_QUAT = (0.499873, 0.500027, 0.500173, 0.499927)


def walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)


def find_dicts(root, keys):
    return [node for node in walk(root) if isinstance(node, dict) and all(key in node for key in keys)]


def close(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def main() -> int:
    failures = []
    q = ws.STAGE415_DEFAULT_Q
    tcp = ws.STAGE415_DEFAULT_TCP_POS
    q414 = ws.NEW_DEFAULT_Q
    tcp414 = ws.NEW_DEFAULT_TCP_POS

    for name, expected_q, expected_tcp in (
        ("config_full_best.yaml", q, tcp),
        ("config_full.yaml", q, tcp),
    ):
        cfg = yaml.safe_load((CONFIGS / name).read_text())
        defaults = cfg.get("defaults", {})
        if not close(defaults.get("arm_default_q", []), expected_q):
            failures.append(f"{name}: arm_default_q != STAGE415_DEFAULT_Q")
        if not close(defaults.get("tcp_default_pos", []), expected_tcp):
            failures.append(f"{name}: tcp_default_pos != STAGE415_DEFAULT_TCP_POS")
        if not close(defaults.get("tcp_default_quat", []), EXPECTED_QUAT):
            failures.append(f"{name}: tcp_default_quat != published quaternion")

    cfg414 = yaml.safe_load((CONFIGS / "config_high060.yaml").read_text())
    d414 = cfg414.get("defaults", {})
    if not close(d414.get("arm_default_q", []), q414):
        failures.append("config_high060.yaml: arm_default_q != NEW_DEFAULT_Q")
    if not close(d414.get("tcp_default_pos", []), tcp414):
        failures.append("config_high060.yaml: tcp_default_pos != NEW_DEFAULT_TCP_POS")

    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    if not close(manifest["defaults"]["joint_q"], q) or not close(manifest["defaults"]["tcp_pos_b"], tcp):
        failures.append("manifest.json: defaults disagree with workspace_limits")
    for entry in manifest["files"]:
        path = ARCHIVE / entry["file"]
        if not path.is_file():
            failures.append(f"missing archive file {path}")
            continue
        if path.stat().st_size != entry["size_bytes"]:
            failures.append(f"{path.name}: size {path.stat().st_size} != manifest {entry['size_bytes']}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            failures.append(f"{path.name}: sha256 {digest} != manifest {entry['sha256']}")

    env_yaml = yaml.unsafe_load((ARCHIVE / "params" / "env.yaml").read_text())
    default_pos = next((node.get("default_pos_b") for node in walk(env_yaml) if isinstance(node, dict) and "default_pos_b" in node), None)
    default_quat = next((node.get("default_quat_b") for node in walk(env_yaml) if isinstance(node, dict) and "default_quat_b" in node), None)
    if default_pos is None or not close(default_pos, tcp):
        failures.append("params/env.yaml: default_pos_b != STAGE415_DEFAULT_TCP_POS")
    if default_quat is None or not close(default_quat, EXPECTED_QUAT):
        failures.append("params/env.yaml: default_quat_b != published quaternion")
    joint_dicts = find_dicts(env_yaml, [f"cr10_joint{i}" for i in range(1, 7)])
    expected = {f"cr10_joint{i}": q[i - 1] for i in range(1, 7)}
    init_match = any(close([node[f"cr10_joint{i}"] for i in range(1, 7)], q) for node in joint_dicts)
    if not init_match:
        failures.append(f"params/env.yaml: no joint_pos block matches STAGE415_DEFAULT_Q {expected}")

    print(f"Stage 4.15 defaults: q={q} tcp={tcp}")
    print(f"checked: 2 full configs, 1 high config, archive manifest + {len(manifest['files'])} checkpoints, env.yaml")
    if failures:
        print("FAIL")
        for failure in failures:
            print(" -", failure)
        return 1
    print("PASS: all Stage 4.15 default/weight copies agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
