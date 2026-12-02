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

"""Compatibility shim for the old high-policy preview entry.

The MuJoCo deploy now owns the argument parser, YAML defaults and scripted timelines, so
this file no longer parses flags, rebuilds ``sys.argv`` or monkeypatches ``build_script``.
It forwards every argument to ``ranger_cr10_deploy.py`` and maps the old ``--demo high`` to
``--script high``. Without ``--config`` it keeps the old default ``config_high060.yaml``.
Use the deploy directly for new commands:

    python mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py \
        --config config_full_best.yaml

Interactive preview (unchanged):
    python scripts/ranger_cr10/preview_high_mujoco.py --config config_full_best.yaml
    python scripts/ranger_cr10/preview_high_mujoco.py --demo high
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[2] / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10" / "ranger_cr10_deploy.py"


def _forward(argv: list[str]) -> list[str]:
    """Translate the legacy ``--demo high`` and keep every other deploy flag as-is."""
    out: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--demo":
            value = argv[index + 1] if index + 1 < len(argv) else ""
            if value == "high":
                out += ["--script", "high"]
            else:
                out += [argv[index], value]
            index += 2
        else:
            out.append(argv[index])
            index += 1
    if not any(arg == "--config" for arg in out):
        out = ["--config", "config_high060.yaml"] + out
    return out


if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(DEPLOY), *_forward(sys.argv[1:])])
