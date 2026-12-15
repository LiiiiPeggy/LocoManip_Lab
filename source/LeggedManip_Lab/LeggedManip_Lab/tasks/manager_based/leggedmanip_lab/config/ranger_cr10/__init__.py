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

import gymnasium as gym
from . import agents

# World WBC -- the policy drives the Ranger chassis and the CR10 arm together towards
# an end-effector target that is frozen in the world. Branch `rangercr10-world`; the
# body-relative teleoperation task lives on branch `rangercr10-teleop` and registers
# its own ids, so the two branches never share a task name, experiment name or log dir.
gym.register(
    id="RANGER-CR10-WORLD-WBC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:RangerCr10WBCEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10WBCPPORunnerCfg",
    },
)

gym.register(
    id="RANGER-CR10-WORLD-WBC-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:RangerCr10WBCEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10WBCPPORunnerCfg",
    },
)

# Teleop -- body-relative end-effector target + a human velocity command, one 8-D policy.
# Branch `rangercr10-teleop`. Distinct task ids, experiment names and log directories
# from `RANGER-CR10-WORLD-WBC` on branch `rangercr10-world`, so the two can never be
# confused in a log listing or an exported policy file.
gym.register(
    id="RANGER-CR10-TELEOP-WBC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_env_cfg:RangerCr10TeleopEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopPPORunnerCfg",
        # stage 4.5e variant C, selected with `--agent ik_aux_cfg_entry_point`; the default
        # key above is untouched, so existing runs behave exactly as before
        "ik_aux_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopIKAuxPPORunnerCfg",
    },
)

# Independent SIMPLECOLL candidate: frozen v2 asset, self-collisions ON, B-distance safety reward.
# Do not use as the default deployment; it is the independent training/validation candidate.
gym.register(
    id="RANGER-CR10-TELEOP-SIMPLECOLL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.simple_collision_env_cfg:RangerCr10TeleopSimpleCollisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopPPORunnerCfg",
    },
)

# Stage 4.14: the same task with the end-effector box raised to pos_z +0.80 m. Independent
# experiment id; the stage 4.10 deployment and all historical runs are unchanged.
gym.register(
    id="RANGER-CR10-TELEOP-HIGH",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_high_env_cfg:RangerCr10TeleopHighEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopHighPPORunnerCfg",
    },
)

# Stage 4.15: full low/mid/transition/high workspace around the centered default pose.
gym.register(
    id="RANGER-CR10-TELEOP-FULL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_full_env_cfg:RangerCr10TeleopFullEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopFullPPORunnerCfg",
    },
)

# Stage 4.16: precision run on the Stage 4.15 workspace with the screened default-heavy pool.
gym.register(
    id="RANGER-CR10-TELEOP-PRECISION",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_precision_env_cfg:RangerCr10TeleopPrecisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopPrecisionPPORunnerCfg",
    },
)

# Stage 4.17 short ablations: control, default sampling, orientation reward, fine reward.
for _suffix, _cls in (
    ("CONTROL", "Stage417ControlEnvCfg"),
    ("A-DEFAULT", "Stage417ADefaultEnvCfg"),
    ("B-ORIENTATION", "Stage417BOrientationEnvCfg"),
    ("C-FINE", "Stage417CFineEnvCfg"),
):
    gym.register(
        id=f"RANGER-CR10-TELEOP-S417-{_suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.teleop_stage417_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopStage417PPORunnerCfg",
        },
    )

# Stage 4.18 Gate 0: stable weights-only resume, no reward change.
gym.register(
    id="RANGER-CR10-TELEOP-S418-GATE0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_precision_env_cfg:RangerCr10TeleopPrecisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10Stage418Gate0PPORunnerCfg",
    },
)

# Stage 4.19: formal 20k run, same precision env and Hybrid safety proxy.
gym.register(
    id="RANGER-CR10-TELEOP-S419",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_precision_env_cfg:RangerCr10TeleopPrecisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10Stage419PPORunnerCfg",
    },
)

# Stage 4.18 Gate 1: M1 default, M2 pose-sync, M3 combo (same runner).
for _suffix, _cls in (
    ("M1", "Stage418M1DefaultEnvCfg"),
    ("M2", "Stage418M2PoseSyncEnvCfg"),
    ("M3", "Stage418M3ComboEnvCfg"),
):
    gym.register(
        id=f"RANGER-CR10-TELEOP-S418-{_suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.teleop_stage418_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10Stage418PPORunnerCfg",
        },
    )

gym.register(
    id="RANGER-CR10-TELEOP-WBC-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teleop_env_cfg:RangerCr10TeleopEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10TeleopPPORunnerCfg",
    },
)

# Flat -- fixed-base baseline, the chassis is braked
gym.register(
    id="RANGER-CR10-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:RangerCr10FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10FlatPPORunnerCfg",
    },
)

gym.register(
    id="RANGER-CR10-Flat-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:RangerCr10FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RangerCr10FlatPPORunnerCfg",
    },
)
