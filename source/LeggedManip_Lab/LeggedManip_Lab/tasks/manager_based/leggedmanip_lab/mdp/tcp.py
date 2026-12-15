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

"""End-effector TCP for the RangerBox-CR10, expressed as a virtual frame.

The gripper's fingertip centre is the point that matters, but it cannot be referenced
directly as a body. Adding a frame to the USD does not work either: ``Articulation``
only knows the bodies PhysX reports, and ``find_bodies`` matches against
``root_physx_view.shared_metatype.link_names``. An extra Xform is not one of them, and
``merge_fixed_joints`` would not keep it anyway. Worse, a missing body makes
``end_effector_link0_relative_pose`` silently return zeros.

So the TCP is computed instead: take a real rigid body and apply a constant offset.

    cr10_Link6                          real articulation body, the CR10 flange
        + TCP_OFFSET_POS in its frame   midpoint of the two fingertips
        = virtual fingertip-centre TCP

``TCP_OFFSET_POS`` was measured rather than derived by hand: the USD was loaded as an
articulation, allowed to settle, and the midpoint of ``gripper_finger1_finger_tip_link``
and ``gripper_finger2_finger_tip_link`` was read back relative to ``cr10_Link6``.

``gripper_base_link`` does not exist as a body in this USD -- ``merge_fixed_joints``
folded it into ``cr10_Link6`` -- which is why the anchor is the flange.

The offset is constant only while the gripper does not move. That holds here because
the gripper is not in the action space; if it ever is, this becomes a function of the
finger joint angle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.utils.io_descriptors import generic_io_descriptor, record_dtype, record_shape
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# -- measured from the converted USD, see the module docstring ------------------
TCP_ANCHOR_BODY = "cr10_Link6"
TCP_OFFSET_POS = (0.0, 0.00003, 0.14389)
TCP_OFFSET_QUAT = (1.0, 0.0, 0.0, 0.0)


def _offset_tensors(asset: Articulation, offset_pos, offset_quat):
    pos = torch.tensor(offset_pos, device=asset.device, dtype=torch.float32).unsqueeze(0)
    quat = torch.tensor(offset_quat, device=asset.device, dtype=torch.float32).unsqueeze(0)
    return pos.expand(asset.num_instances, 3), quat.expand(asset.num_instances, 4)


def tcp_pose_w(
    asset: Articulation,
    anchor_body_id: int,
    offset_pos: tuple[float, float, float] = TCP_OFFSET_POS,
    offset_quat: tuple[float, float, float, float] = TCP_OFFSET_QUAT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World position and orientation of the virtual TCP, given its anchor body."""
    anchor_pos_w = asset.data.body_pos_w[:, anchor_body_id]
    anchor_quat_w = asset.data.body_quat_w[:, anchor_body_id]
    off_pos, off_quat = _offset_tensors(asset, offset_pos, offset_quat)
    return anchor_pos_w + quat_apply(anchor_quat_w, off_pos), quat_mul(anchor_quat_w, off_quat)


def tcp_pose_b(
    asset: Articulation,
    anchor_body_id: int,
    base_body_id: int,
    offset_pos: tuple[float, float, float] = TCP_OFFSET_POS,
    offset_quat: tuple[float, float, float, float] = TCP_OFFSET_QUAT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TCP pose expressed in the frame of ``base_body_id``."""
    tcp_pos_w, tcp_quat_w = tcp_pose_w(asset, anchor_body_id, offset_pos, offset_quat)
    base_pos_w = asset.data.body_pos_w[:, base_body_id]
    base_quat_w = asset.data.body_quat_w[:, base_body_id]

    pos_b = quat_apply(quat_conjugate(base_quat_w), tcp_pos_w - base_pos_w)
    quat_b = quat_mul(quat_conjugate(base_quat_w), tcp_quat_w)
    return pos_b, quat_b


@generic_io_descriptor(dtype=torch.float32, observation_type="EndEffectorPose", on_inspect=[record_dtype, record_shape])
def end_effector_tcp_pose(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, base_body_name: str = "base_link") -> torch.Tensor:
    """Policy-facing observation: TCP pose relative to the chassis, 7-D.

    Stands in for the repo's ``end_effector_link0_relative_pose``, which looks up a body
    literally named ``end_effector`` and silently returns zeros when it is absent.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base_ids, _ = asset.find_bodies(base_body_name)
    pos_b, quat_b = tcp_pose_b(asset, asset_cfg.body_ids[0], base_ids[0])
    return torch.cat([pos_b, quat_b], dim=-1)


def tcp_position_command_b_error_exp(
    env: ManagerBasedEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """Reward TCP position tracking against a *chassis-relative* target.

    The body-relative counterpart of :func:`position_command_world_error_exp`, used by the
    teleoperation task. The comparison is done entirely in the chassis frame -- both the
    command and the TCP pose are already expressed there -- so no world transform is
    needed and the reward is invariant to the robot's heading. That invariance is the
    whole point of a body-relative command: the same operator input means "the tool 40 cm
    ahead of the chassis" whatever direction the chassis happens to be facing.

    Uses the virtual TCP, not the flange, for the same reason the observation does: the
    fingertip centre is the point the operator steers (see the module docstring). The
    repo's ``position_command_b_error_exp`` cannot be reused -- it hardcodes ``link0`` as
    the reference body, which does not exist here, and it compares the flange.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    base_ids, _ = asset.find_bodies(base_body_name)
    tcp_pos_b, _ = tcp_pose_b(asset, asset_cfg.body_ids[0], base_ids[0])
    # the command's quaternion block is not used here, so only the position is compared
    return torch.exp(-torch.sum(torch.square(tcp_pos_b - command[:, :3]) / (std**2), dim=1))


def tcp_orientation_command_b_error(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """TCP orientation error against a chassis-relative target, as a quaternion distance."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    base_ids, _ = asset.find_bodies(base_body_name)
    _, tcp_quat_b = tcp_pose_b(asset, asset_cfg.body_ids[0], base_ids[0])
    # quat_error_magnitude takes |dot(q1, q2)|, so no sign normalisation is needed
    return quat_error_magnitude(tcp_quat_b, command[:, 3:7])


def position_command_world_error_exp(
    env: ManagerBasedEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """Reward TCP position tracking against a target that is fixed in the world.

    The command the policy observes is base-relative, so the world target is
    reconstructed from it using the current base pose. That reconstruction is exact:
    the command generator derives its base-relative value from the same frozen world
    target, so reward and task can never disagree about where the target is.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    base_ids, _ = asset.find_bodies(base_body_name)
    base_pos_w = asset.data.body_pos_w[:, base_ids[0]]
    base_quat_w = asset.data.body_quat_w[:, base_ids[0]]
    target_pos_w = base_pos_w + quat_apply(base_quat_w, command[:, :3])

    tcp_pos_w, _ = tcp_pose_w(asset, asset_cfg.body_ids[0])
    return torch.exp(-torch.sum(torch.square(tcp_pos_w - target_pos_w), dim=1) / (std**2))


def position_command_world_distance(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """Raw distance from the TCP to the world-fixed target, for use with a negative weight.

    :func:`position_command_world_error_exp` is the task reward, but on its own it cannot
    teach the chassis to drive. Its kernel is ``exp(-d^2 / 0.1)``, i.e. a 0.316 m standard
    deviation, which is numerically zero beyond roughly 0.75 m: at 1.0 m it is 4.5e-5 and
    at 1.5 m it is 7e-10. A far target therefore pays the policy the same (nothing) whether
    it drives towards it or away from it, and there is no gradient to learn from. Measured
    on the 2026-09-23 baseline, the mean distance to target settled at 1.06 m -- inside
    that blind region -- while the curriculum is built to sample targets up to 3 m away.

    A linear term has a constant gradient at every distance, so it reaches where the
    exponential cannot. Near the target it is deliberately negligible next to the kernel's
    own slope (0.5 per metre against about 8.6 per metre at d = 0.1 m), so it extends the
    reward's range without costing the final accuracy the frozen-base test measures.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    base_ids, _ = asset.find_bodies(base_body_name)
    base_pos_w = asset.data.body_pos_w[:, base_ids[0]]
    base_quat_w = asset.data.body_quat_w[:, base_ids[0]]
    target_pos_w = base_pos_w + quat_apply(base_quat_w, command[:, :3])

    tcp_pos_w, _ = tcp_pose_w(asset, asset_cfg.body_ids[0])
    return torch.norm(tcp_pos_w - target_pos_w, dim=-1)


def orientation_command_world_error(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """TCP orientation error against the world-fixed target, as a quaternion distance."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    base_ids, _ = asset.find_bodies(base_body_name)
    base_quat_w = asset.data.body_quat_w[:, base_ids[0]]
    target_quat_w = quat_mul(base_quat_w, command[:, 3:7])

    _, tcp_quat_w = tcp_pose_w(asset, asset_cfg.body_ids[0])
    return quat_error_magnitude(tcp_quat_w, target_quat_w)


# ---------------------------------------------------------------------------------------
# Stage 4.18 precision mechanisms (reward terms; no observation/action change)
# ---------------------------------------------------------------------------------------
def _default_target_gate(env, command_name, default_pos_b, sigma_target):
    command = env.command_manager.get_command(command_name)
    default = torch.tensor(default_pos_b, device=env.device, dtype=command.dtype)
    distance = torch.norm(command[:, :3] - default, dim=1)
    return torch.exp(-torch.square(distance / sigma_target))


def tcp_default_near_action_l2(
    env: ManagerBasedEnv,
    command_name: str,
    default_pos_b: tuple[float, float, float],
    sigma_target: float = 0.05,
    arm_action_start: int = 2,
    arm_action_dim: int = 6,
) -> torch.Tensor:
    """Arm action magnitude, gated to targets close to the default TCP (M1_Default).

    At the exact default this is ``||a_arm||^2``; the gate falls off with the target's
    distance from the default, so far-workspace targets are unaffected. Reward weight is
    negative (penalty). It is intentionally a soft action regulariser, not a hard clamp.
    """
    gate = _default_target_gate(env, command_name, default_pos_b, sigma_target)
    action = env.action_manager.action[:, arm_action_start : arm_action_start + arm_action_dim]
    return gate * torch.sum(torch.square(action), dim=1)


def tcp_default_near_position_exp(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    default_pos_b: tuple[float, float, float],
    sigma_target: float = 0.05,
    sigma_pos: float = 0.03,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """Narrow position kernel, active only for targets near the default (M1_Default)."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    base_ids, _ = asset.find_bodies(base_body_name)
    tcp_pos_b, _ = tcp_pose_b(asset, asset_cfg.body_ids[0], base_ids[0])
    gate = _default_target_gate(env, command_name, default_pos_b, sigma_target)
    error = torch.norm(tcp_pos_b - command[:, :3], dim=1)
    return gate * torch.exp(-torch.square(error / sigma_pos))


def tcp_pose_sync_exp(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sigma_pos: float = 0.045,
    sigma_rot: float = 0.09,
    base_body_name: str = "base_link",
) -> torch.Tensor:
    """Joint position-orientation gate: reward only when both are inside their kernels.

    ``exp(-(d/sigma_pos)^2) * exp(-(theta/sigma_rot)^2)`` -- unlike separate linear terms,
    a good position cannot compensate for a bad orientation (or the reverse). The default
    sigmas are 45 mm and 0.09 rad (~5.2 deg); weight is positive and modest.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    base_ids, _ = asset.find_bodies(base_body_name)
    tcp_pos_b, tcp_quat_b = tcp_pose_b(asset, asset_cfg.body_ids[0], base_ids[0])
    pos_error = torch.norm(tcp_pos_b - command[:, :3], dim=1)
    rot_error = quat_error_magnitude(tcp_quat_b, command[:, 3:7])
    return torch.exp(-torch.square(pos_error / sigma_pos)) * torch.exp(-torch.square(rot_error / sigma_rot))
