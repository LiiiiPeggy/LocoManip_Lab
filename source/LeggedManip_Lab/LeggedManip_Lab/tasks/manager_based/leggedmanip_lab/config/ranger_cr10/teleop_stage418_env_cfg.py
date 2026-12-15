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

"""Stage 4.18 Gate 1 mechanisms: M1 default, M2 pose-sync, M3 combined.

All subclass the Stage 4.16 precision env, so observation/action dimensions, action scale,
default pose, workspace, base PPO terms and safety terms are unchanged. Only reward terms and
(default-sampling for M1/M3) are added. The existing coarse position 4.5*exp(-(d/0.3162)^2),
linear orientation -4.0*angle and fine 0.5*exp(-(d/0.10)^2) remain in the sum.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab import mdp

from .teleop_env_cfg import ws
from .teleop_precision_env_cfg import RangerCr10TeleopPrecisionEnvCfg

_DEFAULT_POS = tuple(ws.STAGE415_DEFAULT_TCP_POS)
_EE_CFG = None


def _ee_cfg():
    global _EE_CFG
    if _EE_CFG is None:
        _EE_CFG = SceneEntityCfg("robot", body_names=mdp.TCP_ANCHOR_BODY)
    return _EE_CFG


def _add_default_terms(cfg) -> None:
    cfg.commands.ee_pose.default_ratio = 0.20
    cfg.commands.base_velocity.rel_standing_envs = 0.50
    cfg.rewards.default_action_zero = RewTerm(  # type: ignore[attr-defined]
        func=mdp.tcp_default_near_action_l2,
        weight=-0.02,
        params={"command_name": "ee_pose", "default_pos_b": _DEFAULT_POS, "sigma_target": 0.05,
                "arm_action_start": 2, "arm_action_dim": 6},
    )
    cfg.rewards.default_near_position = RewTerm(  # type: ignore[attr-defined]
        func=mdp.tcp_default_near_position_exp,
        weight=0.5,
        params={"command_name": "ee_pose", "asset_cfg": _ee_cfg(), "default_pos_b": _DEFAULT_POS,
                "sigma_target": 0.05, "sigma_pos": 0.03},
    )


def _add_sync_term(cfg) -> None:
    cfg.rewards.pose_sync = RewTerm(  # type: ignore[attr-defined]
        func=mdp.tcp_pose_sync_exp,
        weight=0.5,
        params={"command_name": "ee_pose", "asset_cfg": _ee_cfg(), "sigma_pos": 0.045, "sigma_rot": 0.09},
    )


@configclass
class Stage418M1DefaultEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _add_default_terms(self)


@configclass
class Stage418M2PoseSyncEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _add_sync_term(self)


@configclass
class Stage418M3ComboEnvCfg(RangerCr10TeleopPrecisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _add_default_terms(self)
        _add_sync_term(self)
