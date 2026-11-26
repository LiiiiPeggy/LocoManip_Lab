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

"""Stage 4.14d: the body-relative teleoperation task with the selected new initial pose.

Independent experiment configuration, not a replacement for ``RANGER-CR10-TELEOP-WBC``. The
stage 4.10 deployment (``model_9999``) and every historical run stay untouched.

Differences from :class:`RangerCr10TeleopEnvCfg`:

* the arm starts at ``workspace_limits.NEW_DEFAULT_Q`` (TCP 0.6998, -0.0999, 0.4727 m), a
  0.20 m pull-back and 0.10 m lift from the 4.10 pose, with the tool attitude unchanged. The
  joint positions are applied to a deep copy of the articulation config, so the global
  ``RANGER_CR10_CFG`` and every other env keep the 4.10 posture; the action term's default
  offset follows automatically from the articulation default;
* the command term's default TCP position is ``NEW_DEFAULT_TCP_POS``; its default quaternion
  is unchanged because the attitude is the same;
* the sampled box is ``workspace_limits.HIGH_BOX_060`` (Z +0.40 .. +0.60 m, X 0.00 .. 0.20,
  Y -0.30 .. -0.10, Roll +-30 deg, Pitch -30 .. +30 deg, Yaw -5 .. +15 deg). Every finite
  target in the sampled grid and the representative path midpoints keeps >=15 mm on the fine
  triangle mesh; Pitch +30 deg gives the D455 a ~30 deg downward view;
* 30% of every resample still comes from the original 4.10 workspace, re-expressed as
  *absolute* positions about the new default (``REPLAY_BOX_060``), so the lower workspace is
  not forgotten. The orientation range is narrowed to the measured reachable subset of the
  old orientations: continuous reach from the new pose is 96.7% over the full old position
  box with roll +-30, pitch -20..+30, yaw +-30, against 77.5% with the full old rpy; the
  remaining ~3% are extreme corner combinations and are not claimed reachable;
* the reset joint scaling is fixed at 1.0: the inherited ``reset_joints_by_scale (0.5, 1.5)``
  would randomise around the folded pose and can leave the safe branch;
* the 4.8 reachability table is not used (it was measured for the 4.10 pose/box).

Everything else -- 8-D action ``[vx, wz, cr10_joint1..6]``, the 117-D observation, reward
weights, action scaling and the PPO network -- is inherited unchanged.
"""

from __future__ import annotations

import copy

from isaaclab.utils import configclass

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab import mdp

from .teleop_env_cfg import RangerCr10TeleopEnvCfg, ws


@configclass
class RangerCr10TeleopHighEnvCfg(RangerCr10TeleopEnvCfg):
    """Body-relative teleoperation from the new default pose, high band up to +0.60 m."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # -- the new authored posture, confined to this env config ----------------------
        robot_cfg = copy.deepcopy(self.scene.robot)
        for name, value in zip([f"cr10_joint{i}" for i in range(1, 7)], ws.NEW_DEFAULT_Q):
            robot_cfg.init_state.joint_pos[name] = float(value)
        self.scene.robot = robot_cfg

        # -- command term ---------------------------------------------------------------
        cmd = self.commands.ee_pose
        cmd.default_pos_b = tuple(ws.NEW_DEFAULT_TCP_POS)
        cmd.ranges = mdp.command_cfg.UniformTCPBodyPoseCommandCfg.Ranges(**ws.as_ranges_kwargs(ws.HIGH_BOX_060))
        cmd.limit_ranges = mdp.command_cfg.UniformTCPBodyPoseCommandCfg.Ranges(
            **ws.as_ranges_kwargs(ws.HIGH_BOX_060)
        )
        cmd.stage_boxes = [ws.as_ranges_kwargs(box) for box in ws.HIGH_BOX_060_STAGE_BOXES]
        cmd.stage_names = list(ws.HIGH_BOX_060_STAGE_NAMES)
        cmd.start_stage = ws.START_STAGE_060
        cmd.curriculum_enabled = False

        # Original workspace, mapped to absolute targets about the new default.
        cmd.replay_ranges = mdp.command_cfg.UniformTCPBodyPoseCommandCfg.Ranges(
            **ws.as_ranges_kwargs(ws.REPLAY_BOX_060)
        )
        cmd.replay_ratio = ws.REPLAY_RATIO_060

        cmd.reach_table = None
        cmd.reach_filter = False

        # -- reset: authored posture exactly, no scale lottery --------------------------
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
