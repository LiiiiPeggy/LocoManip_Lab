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

"""Optional per-iteration PPO instrumentation, enabled by ``PPO_METRIC_JSONL``.

Importing this module monkeypatches the installed RSL-RL classes (nothing is changed on disk):

* ``MLPModel.get_kl_divergence`` records the KL mean and max of every mini-batch;
* ``torch.nn.utils.clip_grad_norm_`` records the returned gradient norm, separated into the
  actor and the critic by parameter identity;
* ``PPO.update`` records the returned losses, the learning rate, the actor's per-dimension
  action std, the rollout value/return statistics and a finiteness check of the parameters and
  the optimizer state, then appends one JSON line.

The iteration index is the number of completed ``PPO.update`` calls, i.e. 0 for the first
update of a ``--load_weights_only`` run; it matches the runner's saved ``model_<index>`` names.
This file is imported by ``train.py`` only when the environment variable is set, so a normal
training run is byte-for-byte the same as before.
"""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.utils as torch_nn_utils

from rsl_rl.algorithms import PPO
from rsl_rl.models.mlp_model import MLPModel

_PATH = os.environ["PPO_METRIC_JSONL"]
os.makedirs(os.path.dirname(_PATH) or ".", exist_ok=True)

_STATE = {
    "index": 0,
    "current": None,
    "kl": [],
    "actor_grad": [],
    "critic_grad": [],
}

_orig_kl = MLPModel.get_kl_divergence


def _kl_wrapper(self, *args, **kwargs):
    value = _orig_kl(self, *args, **kwargs)
    try:
        _STATE["kl"].append((float(value.mean().item()), float(value.max().item())))
    except Exception:
        pass
    return value


MLPModel.get_kl_divergence = _kl_wrapper

_orig_clip = torch_nn_utils.clip_grad_norm_


def _clip_wrapper(parameters, max_norm, *args, **kwargs):
    # PPO passes generators; materialise once so the identity check does not consume them.
    params = list(parameters)
    total = _orig_clip(params, max_norm, *args, **kwargs)
    ppo = _STATE["current"]
    try:
        first = params[0]
        actor_ids = {id(p) for p in ppo.actor.parameters()} if ppo is not None else set()
        key = "actor_grad" if id(first) in actor_ids else "critic_grad"
        _STATE[key].append(float(total))
    except Exception:
        pass
    return total


torch_nn_utils.clip_grad_norm_ = _clip_wrapper
# PPO calls `nn.utils.clip_grad_norm_`, where `nn` is torch.nn; the attribute is shared.

_orig_update = PPO.update


def _mean(values):
    return sum(values) / len(values) if values else None


def _update_wrapper(self, *args, **kwargs):
    _STATE["current"] = self
    _STATE["kl"].clear()
    _STATE["actor_grad"].clear()
    _STATE["critic_grad"].clear()
    started = time.perf_counter()
    losses = _orig_update(self, *args, **kwargs)
    elapsed = time.perf_counter() - started

    std = None
    try:
        std_t = self.actor.output_std.detach().float().cpu()
        if std_t.ndim > 1:
            std_t = std_t.reshape(-1, std_t.shape[-1]).mean(dim=0)
        std = [float(v) for v in std_t.flatten()]
    except Exception:
        pass

    value_mean = value_std = return_mean = return_std = None
    try:
        values = self.storage.values.detach().cpu().flatten().float()
        returns = self.storage.returns.detach().cpu().flatten().float()
        value_mean, value_std = float(values.mean()), float(values.std())
        return_mean, return_std = float(returns.mean()), float(returns.std())
    except Exception:
        pass

    finite = None
    try:
        finite = True
        for model in (self.actor, self.critic):
            for p in model.parameters():
                if not bool(torch.isfinite(p).all()):
                    finite = False
        for state in self.optimizer.state.values():
            for v in state.values():
                if torch.is_tensor(v) and not bool(torch.isfinite(v).all()):
                    finite = False
    except Exception:
        finite = None

    record = {
        "index": _STATE["index"],
        "update_time_s": elapsed,
        "value_loss": losses.get("value"),
        "surrogate_loss": losses.get("surrogate"),
        "entropy": losses.get("entropy"),
        "learning_rate": getattr(self, "learning_rate", None),
        "kl_mean": _mean([k[0] for k in _STATE["kl"]]),
        "kl_max": max((k[1] for k in _STATE["kl"]), default=None),
        "actor_grad_norm_mean": _mean(_STATE["actor_grad"]),
        "actor_grad_norm_max": max(_STATE["actor_grad"], default=None),
        "critic_grad_norm_mean": _mean(_STATE["critic_grad"]),
        "critic_grad_norm_max": max(_STATE["critic_grad"], default=None),
        "action_std": std,
        "value_mean": value_mean,
        "value_std": value_std,
        "return_mean": return_mean,
        "return_std": return_std,
        "params_finite": finite,
    }
    with open(_PATH, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    _STATE["index"] += 1
    return losses


PPO.update = _update_wrapper
