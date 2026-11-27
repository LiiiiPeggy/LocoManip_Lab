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

"""Preview a high-task policy in MuJoCo with the defaults from one config block.

The deploy entry now reads the authored posture, TCP defaults and all observation/action
offsets from ``defaults`` in its YAML (see ``config_high060.yaml``). This wrapper only
forwards the preview flags and adds a scripted high-target timeline; it does **not** import
``ranger_policy`` under a second module name or monkeypatch module globals.

Run interactively (needs a display; keep the terminal focused):
    /home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
        scripts/ranger_cr10/preview_high_mujoco.py
    ... preview_high_mujoco.py --demo high
    ... preview_high_mujoco.py --policy <...>/model_8000.pt
    ... preview_high_mujoco.py --headless --demo high --duration 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "mujoco" / "deploy" / "deploy_mujoco" / "ranger_cr10"
sys.path.insert(0, str(DEPLOY))

import ranger_cr10_deploy as dep  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--policy", default=None, help="override the config's checkpoint")
ap.add_argument("--config", default="config_high060.yaml")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--no-filter", action="store_true")
ap.add_argument("--duration", type=float, default=0.0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--demo", choices=("high",), default=None,
                help="scripted high-target timeline: Z -> +0.40..+0.60, X -> +0.20, Pitch -> +30 deg")
args, extra = ap.parse_known_args()

argv = sys.argv[:1] + ["--config", args.config, "--device", args.device]
if args.policy:
    argv += ["--policy", args.policy]
if args.headless:
    argv += ["--headless"]
if args.no_filter:
    argv += ["--no-filter"]
if args.duration:
    argv += ["--duration", str(args.duration)]
argv += extra
if args.demo and "--script" not in argv:
    argv += ["--script", args.demo]

_orig_build_script = dep.build_script


def _build_script(name):
    if name == "high":
        events = [
            # Z at 0.10 m/s: 6.5 s reaches +0.60 from the default.
            (0.0, "press", "u"), (6.5, "release", "u"),
            (6.6, "press", "i"), (8.6, "release", "i"),
            # "l" is Y-, toward the high region's absolute Y -0.20..-0.40.
            (8.8, "press", "l"), (11.3, "release", "l"),
        ]
        for k in range(6):
            t = 11.5 + k * 0.4
            events += [(t, "press", "4"), (t + 0.2, "release", "4")]
        return events
    return _orig_build_script(name)


dep.build_script = _build_script

cfg = yaml.safe_load((DEPLOY / args.config).read_text())
defaults = cfg.get("defaults", {})
print(f"config {args.config}: arm_default={defaults.get('arm_default_q')}")
print(f"                    tcp_default={defaults.get('tcp_default_pos')}")
sys.argv = argv
dep.main()
