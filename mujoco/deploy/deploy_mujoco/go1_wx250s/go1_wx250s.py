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

"""MuJoCo deployment entry point for GO1-WX250S.

Wraps the shared implementation in :mod:`deploy_mujoco.locomotion_deploy`; the YAML
config path is still resolved relative to this directory and the command line is
unchanged: ``python <path>/go1_wx250s.py config.yaml`` (or ``config_wbc.yaml``).
"""

from __future__ import annotations

import sys
from pathlib import Path

DEPLOY_MUJOCO_PATH = Path(__file__).resolve().parent.parent.parent
if str(DEPLOY_MUJOCO_PATH) not in sys.path:
    sys.path.append(str(DEPLOY_MUJOCO_PATH))

from deploy_mujoco.locomotion_deploy import run_deploy  # noqa: E402

if __name__ == "__main__":
    run_deploy(Path(__file__).parent, sleep_scale=1.0)
