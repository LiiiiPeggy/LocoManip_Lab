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

from isaaclab.envs.mdp.commands import (
    UniformPoseCommandCfg as UniformPoseCommandBaseCfg,
)
from isaaclab.envs.mdp.commands import (
    UniformVelocityCommandCfg as UniformVelocityCommandBaseCfg,
)
from isaaclab.utils import configclass

from ..pose_command_b import UniformBodyPoseCommand
from ..pose_command_teleop import (
    TCP_DEFAULT_POS_B,
    TCP_DEFAULT_QUAT_B,
    UniformTCPBodyPoseCommand,
)
from ..pose_command_wbc import UniformPoseWBCCommand
from ..pose_command_world import UniformPoseWorldCommand


# -- pose
@configclass
class UniformPoseCommandCfg(UniformPoseCommandBaseCfg):
    class_type: type = UniformBodyPoseCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False
    root_name: str = "link0"


@configclass
class UniformTCPBodyPoseCommandCfg(UniformPoseCommandCfg):
    """Chassis-relative end-effector pose command, tracked at the virtual TCP.

    ``root_name`` is what makes it chassis-relative; set it to ``base_link`` here rather
    than the default ``link0``, which is the GO2-PIPER trunk and does not exist on this
    robot. ``ranges`` are **offsets from the default TCP pose**, in the chassis frame, not
    absolute poses -- see ``pose_command_teleop.py`` for why that is not a stylistic
    choice. The reported error and the success metric are measured at the fingertip centre
    instead of the flange.
    """

    class_type: type = UniformTCPBodyPoseCommand

    default_pos_b: tuple[float, float, float] = TCP_DEFAULT_POS_B
    """TCP position relative to ``root_name`` at the arm's authored default pose, metres."""

    default_quat_b: tuple[float, float, float, float] = TCP_DEFAULT_QUAT_B
    """TCP attitude relative to ``root_name`` at the arm's authored default pose, ``(w, x, y, z)``."""

    replay_ranges: object = None
    """Optional second box; a resample draws from it with probability ``replay_ratio``.

    Used by the stage 4.7 workspace curriculum to keep a fraction of the original box in the
    distribution, so the accuracy the earlier stages paid for does not decay as the box grows.
    """

    replay_ratio: float = 0.0

    region_boxes: object = None
    """Optional list of ``Ranges``-style dicts sampled as a mixture instead of ``ranges``.

    Used by the Stage 4.15 full workspace: low / mid / transition / high regions have
    different feasible X/Y and attitude ranges, so merging them into one outer rectangle
    would sample unreachable or unsafe targets. Each draw first picks a region with the
    probability in ``region_ratios`` and then samples the six axes inside that region; the
    axes stay independent within the chosen region.
    """

    region_ratios: object = None
    """Mixture weights for ``region_boxes`` (same length; normalised on use)."""

    default_ratio: float = 0.0
    """fraction of resamples forced to the exact authored default (Stage 4.17 ablation A).

    Zero by default, so historical envs are unchanged. The default q/TCP and quaternion are
    already the command's default; this only overrides the sampled offset/euler for the chosen
    envs. It is a sampling change, not a reward change.
    """

    target_pool_path: str | None = None
    """Path to an ``.npz`` with a ``targets`` array (``N x 6``: x, y, z, roll, pitch, yaw).

    Preferred over ``target_pool`` because a path is YAML-safe when the runner dumps the env
    config; the term loads and caches the array on first use.
    """

    target_pool: object = None
    """Optional ``N x 6`` array of pre-validated targets: ``x, y, z, roll, pitch, yaw``.

    When set, every resample draws a row from this pool instead of sampling the boxes. The
    pool is built offline with continuous IK from the authored posture, so it cannot contain
    a target the arm cannot reach; its region composition encodes the sampling ratios.
    """

    stage_boxes: object = None
    """``list[dict]`` of the curriculum stages, in order; see ``scripts/ranger_cr10/workspace_limits.py``."""

    stage_names: object = None
    """Labels for the stages, used in the curriculum's log line."""

    start_stage: int = 0
    """Stage to begin at. Non-zero only when resuming a run whose curriculum already advanced
    (the 4.7 run restarted at stage 1 after the promotion gate was made stable)."""

    reach_table: object = None
    """Kinematic reachability oracle, as written by ``check_workspace_reach.py --reach-table``.

    A dict of ``roll``/``pitch``/``yaw`` bin centres plus, for every bin, the per-axis
    position range the arm can hold at that attitude *while staying connected to the default
    posture* (stage 4.8). A sampled target outside its bin's range is counted as unreachable:
    the policy is not blamed for it in the curriculum statistic, while the unfiltered success
    rate keeps being logged so the exclusion is visible.
    """

    reach_filter: bool = False
    """Whether the curriculum statistic is restricted to targets the arm can physically reach."""

    success_threshold: float = 0.10
    """Position error below which a command counts as reached. Tighter than the world
    task's 0.15 m because a chassis-relative target is always inside the arm's own
    workspace, so nothing here depends on how well the chassis drove."""


@configclass
class UniformPoseWBCCommandCfg(UniformPoseCommandBaseCfg):
    class_type: type = UniformPoseWBCCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    link_name: str = "link0"
    """The name of the root body, which serves as the reference frame for the command."""
    curriculum_enabled: bool = False


@configclass
class UniformPoseWorldCommandCfg(UniformPoseCommandBaseCfg):
    """Pose command whose target is frozen in the world; the policy sees it chassis-relative.

    Used by ranger_cr10, where the policy drives the base as well as the arm -- see
    docs/plans/plan.md section 4.2. The existing WBC command keeps its body-frame XY.
    """

    class_type: type = UniformPoseWorldCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """Sampling range of the target offset, expressed in the chassis frame at resample time."""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """Range limit for the curriculum."""
    link_name: str = "base_link"
    """Body the command is expressed relative to, and against which the target is frozen."""
    curriculum_enabled: bool = False
    success_threshold: float = 0.15
    """Position error below which a command counts as reached, for the success metric and
    for the curriculum's promotion test."""


# -- velocity
@configclass
class UniformVelocityCommandCfg(UniformVelocityCommandBaseCfg):
    """Configuration for the uniform velocity command generator."""

    ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""

    limit_ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False
