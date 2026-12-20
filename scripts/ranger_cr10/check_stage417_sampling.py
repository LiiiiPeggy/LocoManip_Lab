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

"""Verify the Stage 4.17 A sampling weights and the control's unchanged weights."""

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.ranger_cr10.teleop_stage417_env_cfg import (
    Stage417ADefaultEnvCfg,
    Stage417ControlEnvCfg,
)

for label, cfgcls, task in (
    ("control", Stage417ControlEnvCfg, "RANGER-CR10-TELEOP-S417-CONTROL"),
    ("A", Stage417ADefaultEnvCfg, "RANGER-CR10-TELEOP-S417-A-DEFAULT"),
):
    cfg = cfgcls()
    cfg.scene.num_envs = 16
    env = gym.make(task, cfg=cfg)
    u = env.unwrapped
    env.reset()
    tcp = u.command_manager.get_term("ee_pose")
    base = u.command_manager.get_term("base_velocity")
    default = torch.tensor(tcp.cfg.default_pos_b, device=u.device, dtype=torch.float32)
    exact = 0
    zero = 0
    joint = 0
    n = 0
    for _ in range(60):
        ids = torch.arange(16, device=u.device)
        tcp._resample_command(ids)
        base._resample_command(ids)
        e = torch.linalg.norm(tcp.pose_command_b[:, :3] - default, dim=1) < 1e-6
        z = torch.linalg.norm(base.command[:, :2], dim=1) < 1e-6
        exact += int(e.sum())
        zero += int(z.sum())
        joint += int((e & z).sum())
        n += 16
    print(
        label,
        {
            "exact_default": exact / n,
            "zero_base": zero / n,
            "joint": joint / n,
            "default_ratio": tcp.cfg.default_ratio,
            "standing": base.cfg.rel_standing_envs,
        },
    )
    env.close()
