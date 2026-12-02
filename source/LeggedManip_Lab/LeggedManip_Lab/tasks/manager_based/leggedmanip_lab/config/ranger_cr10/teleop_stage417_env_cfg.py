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

"""Stage 4.17 short single-variable ablations.

All four envs share the Stage 4.16 precision env, pool, interface, reward set except the one
variable below. None changes the observation/action dimensions, action scale, default pose or
workspace.

* Control: no change.
* A: sampling only -- 20 % of TCP resamples are forced to the exact default and 50 % of base
  command resamples are standing (zero velocity), versus 25 % standing and 0 % forced default
  in Stage 4.16. The joint default + zero-base event becomes 0.2 * 0.5 = 10 % of resamples.
* B: orientation reward weight -4.0 -> -6.0 (same error function).
* C: fine position reward weight 0.5 -> 1.5 (same exp/std).
"""

from __future__ import annotations

from isaaclab.utils import configclass

from .teleop_precision_env_cfg import RangerCr10TeleopPrecisionEnvCfg


@configclass
class Stage417ControlEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()


@configclass
class Stage417ADefaultEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.ee_pose.default_ratio = 0.20
        self.commands.base_velocity.rel_standing_envs = 0.50


@configclass
class Stage417BOrientationEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.end_effector_orientation_tracking.weight = -6.0


@configclass
class Stage417CFineEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.end_effector_position_tracking_fine.weight = 1.5
