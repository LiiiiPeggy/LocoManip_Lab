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

"""Stage 4.15: full low / mid / transition / high workspace around the centered default.

Independent experiment config, not a replacement for the 4.10 deployment or the Stage 4.14
high task. Differences from :class:`RangerCr10TeleopEnvCfg`:

* the arm starts at ``STAGE415_DEFAULT_Q`` -- the closest-to-center safe posture
  (TCP 0.6998, -0.065, 0.4727 m; Y = 0 is kinematically infeasible because q1 hits its 0.94
  upper limit). The articulation config is deep-copied, so no other env is affected;
* the command default TCP is ``STAGE415_DEFAULT_TCP_POS``; the default quaternion is
  unchanged (same tool attitude);
* targets are drawn as a four-region mixture (``FULL_REGION_RATIOS`` 20/30/20/30) inside
  ``workspace_limits.FULL_REGIONS``: low Z -0.40..-0.20, mid -0.20..+0.20, transition
  +0.20..+0.40, high +0.40..+0.60. The low/mid regions keep the original 4.10 *absolute*
  targets re-expressed about this default (X 0.05..0.60, plus the 0.00..0.05 slice that
  contains the default), and the high region keeps the Stage 4.14 absolute high targets
  (Y -0.40..-0.20 in the old frame). The boxes are measured, not an outer rectangle; the
  shared ``ranges``/``limit_ranges`` are only a logging bounding box;
* no 70/30 high/replay split and no 4.8 reach table;
* the reset joint scale is fixed at 1.0, so a reset cannot leave the authored posture;
* 8-D action, 117-D observation, reward weights, action scale and PPO network unchanged.
"""

from __future__ import annotations

import copy
from pathlib import Path

from isaaclab.utils import configclass

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab import mdp

from .teleop_env_cfg import RangerCr10TeleopEnvCfg, ws


@configclass
class RangerCr10TeleopFullEnvCfg(RangerCr10TeleopEnvCfg):
    """Body-relative teleoperation over the full low/mid/high workspace."""

    def __post_init__(self) -> None:
        super().__post_init__()

        robot_cfg = copy.deepcopy(self.scene.robot)
        for name, value in zip([f"cr10_joint{i}" for i in range(1, 7)], ws.STAGE415_DEFAULT_Q):
            robot_cfg.init_state.joint_pos[name] = float(value)
        self.scene.robot = robot_cfg

        cmd = self.commands.ee_pose
        cmd.default_pos_b = tuple(ws.STAGE415_DEFAULT_TCP_POS)
        cmd.ranges = mdp.command_cfg.UniformTCPBodyPoseCommandCfg.Ranges(**ws.as_ranges_kwargs(ws.FULL_BOUNDS))
        cmd.limit_ranges = mdp.command_cfg.UniformTCPBodyPoseCommandCfg.Ranges(
            **ws.as_ranges_kwargs(ws.FULL_BOUNDS)
        )
        cmd.region_boxes = [ws.as_ranges_kwargs(box) for box in ws.FULL_REGIONS]
        cmd.region_ratios = list(ws.FULL_REGION_RATIOS)
        # Pre-validated pool: every row reached the authored posture by continuous IK (and
        # clears a 0.05 rad joint slack), so the 75-92% reach of the raw boxes cannot put
        # unreachable targets into the training distribution. Regenerate with
        # `build_full_target_pool.py` if the default or the regions change.
        pool_path = Path(ws.__file__).with_name("full_target_pool.npz")
        if not pool_path.is_file():
            raise FileNotFoundError(
                f"{pool_path} is required by the Stage 4.15 env; run scripts/ranger_cr10/build_full_target_pool.py"
            )
        cmd.target_pool_path = str(pool_path)
        cmd.replay_ranges = None
        cmd.replay_ratio = 0.0
        cmd.stage_boxes = [ws.as_ranges_kwargs(box) for box in ws.FULL_STAGE_BOXES]
        cmd.stage_names = list(ws.FULL_STAGE_NAMES)
        cmd.start_stage = ws.START_STAGE_FULL
        cmd.curriculum_enabled = False
        cmd.reach_table = None
        cmd.reach_filter = False

        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
