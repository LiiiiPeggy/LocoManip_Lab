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

"""Stage 4.18 Hybrid clearance: the Gate A geometry in the form the reward consumes.

The Gate A validator and this module share one exported geometry file. Unlike the old box
table, the hulls contain the visual meshes (so the authored/default pose is not a false
contact), the hollow top box is 48 convex pieces, and the fixed flange pairs are exempt.

Two-level broad phase. Arm parts and physical entities are tested by AABB first; the 48 box
pieces are expanded only when the whole box is inside the margin. Warp GJK then runs once per
padded-size bucket, not once per physical pair. The reward uses one minimum over all physical
pairs, so box pieces cannot be counted twice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .warp_gjk import warp_gjk_torch

GEOMETRY = Path(__file__).with_name("hybrid_geometry.json")
MARGIN = 0.015
CAP = 0.15
ARM_BODIES = {"cr10_Link1", "cr10_Link2", "cr10_Link3", "cr10_Link4", "cr10_Link5", "cr10_Link6",
              "gripper_base_link", "d455_link"}


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*quat.shape[:-1], 3, 3)


def _aabb(points: torch.Tensor):
    return points.amin(-2), points.amax(-2)


def _gap(lo_a, hi_a, lo_b, hi_b):
    return torch.maximum(torch.maximum(lo_a - hi_b, lo_b - hi_a), torch.zeros_like(lo_a))


def _obb_gap(ca, Ra, ha, cb, Rb, hb):
    """Largest separating-axis gap between two oriented boxes (..., 15 axes)."""
    d = (cb - ca).unsqueeze(-2)
    Ra_e = Ra.unsqueeze(-2).expand(*Ra.shape, 3)
    Rb_e = Rb.unsqueeze(-3).expand(*Rb.shape[:-1], 3, 3)
    cross = torch.cross(Ra_e, Rb_e, dim=-1).reshape(*Ra.shape[:-2], 9, 3)
    axes = torch.cat([Ra, Rb, cross], -2)
    norm = torch.linalg.norm(axes, dim=-1, keepdim=True)
    valid = norm.squeeze(-1) > 1e-4
    unit = axes / norm.clamp(min=1e-9)
    gap = (d * unit).sum(-1).abs()
    gap = gap - (unit @ Ra).abs().mul(ha.unsqueeze(-2)).sum(-1)
    gap = gap - (unit @ Rb).abs().mul(hb.unsqueeze(-2)).sum(-1)
    return torch.where(valid, gap, torch.full_like(gap, -1e6)).amax(-1)


class HybridGeometry:
    def __init__(self, body_names: list[str], device: torch.device | str):
        payload = json.loads(GEOMETRY.read_text())
        self.device = torch.device(device)
        self.names = set(body_names)
        self.body_index = {name: i for i, name in enumerate(body_names)}
        self.parts = []
        for name, part in payload["parts"].items():
            if part["source_body"] in self.names:
                body = part["source_body"]
                points = np.asarray(part["points"], dtype=np.float32)
            elif part["body"] in self.names:
                body = part["body"]
                points = (np.asarray(part["points"]) @ np.asarray(part["rel_R"]).T
                          + np.asarray(part["rel_t"])).astype(np.float32)
            else:
                raise KeyError(f"Hybrid part {name}: neither {part['source_body']} nor {part['body']} in asset")
            pts = torch.tensor(points, dtype=torch.float32, device=self.device)
            lo, hi = pts.amin(0), pts.amax(0)
            box = torch.stack([torch.stack([x, y, z]) for x in (lo[0], hi[0])
                               for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            c = pts.mean(0)
            cov = (pts - c).T @ (pts - c)
            _, vec = torch.linalg.eigh(cov)
            local = (pts - c) @ vec
            half = local.abs().amax(0)
            self.parts.append({
                "name": name,
                "body": self.body_index[body],
                "points": pts,
                "box": box,
                "group": part.get("group", name),
                "arm": part["source_body"] in ARM_BODIES,
                "obb_c": c,
                "obb_R": vec,
                "obb_h": half,
            })
        self.arm = [i for i, p in enumerate(self.parts) if p["arm"]]
        self.groups: dict[str, list[int]] = {}
        for i, p in enumerate(self.parts):
            if not p["arm"]:
                self.groups.setdefault(p["group"], []).append(i)
        index = {p["name"]: i for i, p in enumerate(self.parts)}
        self.arm_arm = []
        for a, b, _ in payload["pairs"]:
            ia, ib = index[a], index[b]
            if self.parts[ia]["arm"] and self.parts[ib]["arm"]:
                self.arm_arm.append((ia, ib))
        pairs = []
        for a, b, _ in payload["pairs"]:
            ia, ib = index[a], index[b]
            if self.parts[ia]["arm"] and not self.parts[ib]["arm"]:
                pairs.append((ia, self.parts[ib]["group"]))
            elif self.parts[ib]["arm"] and not self.parts[ia]["arm"]:
                pairs.append((ib, self.parts[ia]["group"]))
        self.arm_group = list(dict.fromkeys(pairs))

    def _world(self, part, rot, pos, env=None):
        body = part["body"]
        if env is None:
            return part["points"][None] @ rot[:, body].transpose(-1, -2) + pos[:, body][:, None, :]
        return part["points"][None] @ rot[env, body].transpose(-1, -2) + pos[env, body][:, None, :]

    def _gjk(self, buckets, env, A, B, margin):
        size = max(A.shape[1], B.shape[1])
        bucket = 32 if size <= 32 else 1 << (size - 1).bit_length()
        buckets.setdefault(bucket, []).append((env, A, B))
        return len(env)

    def _flush(self, buckets, result, margin, cap):
        for bucket, items in buckets.items():
            total = sum(len(item[0]) for item in items)
            A_pad = torch.empty((total, bucket, 3), dtype=torch.float32, device=result.device)
            B_pad = torch.empty_like(A_pad)
            counts_a, counts_b = [], []
            cursor = 0
            for env, A, B in items:
                k = len(env)
                A_pad[cursor:cursor + k, :A.shape[1]] = A
                B_pad[cursor:cursor + k, :B.shape[1]] = B
                counts_a.extend([A.shape[1]] * k)
                counts_b.extend([B.shape[1]] * k)
                cursor += k
            dist, _, _ = warp_gjk_torch(
                A_pad, B_pad, counts_a, counts_b, margin=margin, tol=1e-4, max_iter=24,
            )
            near = dist.to(dtype=torch.float32).clamp(max=cap)
            cursor = 0
            for env, _, _ in items:
                result[env] = torch.minimum(result[env], near[cursor:cursor + len(env)])
                cursor += len(env)

    def min_clearance(self, asset, margin: float = MARGIN, cap: float = CAP,
                      env_idx: torch.Tensor | None = None) -> torch.Tensor:
        pos = asset.data.body_pos_w
        quat = asset.data.body_quat_w
        if env_idx is not None:
            pos = pos[env_idx]
            quat = quat[env_idx]
        n = pos.shape[0]
        rot = _quat_to_matrix(quat)
        result = torch.full((n,), cap, dtype=torch.float32, device=pos.device)
        buckets: dict[int, list] = {}

        pending = 0

        def flush_if_needed():
            nonlocal pending
            if pending > 20000:
                self._flush(buckets, result, margin, cap)
                buckets.clear()
                pending = 0

        # Pack every arm part and every physical entity part (48 box pieces + 12 others). Only
        # the 8 local AABB corners are transformed here; the full hull is built for survivors.
        arm_ids = list(self.arm)
        ent_ids = [i for ids in self.groups.values() for i in ids]
        arm_body = torch.tensor([self.parts[i]["body"] for i in arm_ids], device=pos.device)
        ent_body = torch.tensor([self.parts[i]["body"] for i in ent_ids], device=pos.device)
        arm_box = torch.stack([self.parts[i]["box"] for i in arm_ids])
        ent_box = torch.stack([self.parts[i]["box"] for i in ent_ids])
        A = torch.einsum("avj,naij->navi", arm_box, rot[:, arm_body]) + pos[:, arm_body].unsqueeze(2)
        E = torch.einsum("evj,neij->nevi", ent_box, rot[:, ent_body]) + pos[:, ent_body].unsqueeze(2)
        arm_lo, arm_hi = A.amin(-2), A.amax(-2)
        ent_lo, ent_hi = E.amin(-2), E.amax(-2)

        arm_pos = {i: k for k, i in enumerate(arm_ids)}
        ent_pos = {i: k for k, i in enumerate(ent_ids)}

        # Oriented-box second stage, evaluated only on the AABB survivors. OBBs contain the
        # hulls, so a gap > margin is a certified cull.
        Ra = rot[:, arm_body] @ torch.stack([self.parts[i]["obb_R"] for i in arm_ids]).unsqueeze(0)
        ca = pos[:, arm_body] + (rot[:, arm_body] @ torch.stack([self.parts[i]["obb_c"] for i in arm_ids]).unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        ha = torch.stack([self.parts[i]["obb_h"] for i in arm_ids]).unsqueeze(0).expand(n, -1, -1)
        Re = rot[:, ent_body] @ torch.stack([self.parts[i]["obb_R"] for i in ent_ids]).unsqueeze(0)
        cb = pos[:, ent_body] + (rot[:, ent_body] @ torch.stack([self.parts[i]["obb_c"] for i in ent_ids]).unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        hb = torch.stack([self.parts[i]["obb_h"] for i in ent_ids]).unsqueeze(0).expand(n, -1, -1)

        aa = torch.tensor([(arm_pos[a], arm_pos[b]) for a, b in self.arm_arm],
                          dtype=torch.long, device=pos.device)
        keep_aa = torch.linalg.norm(_gap(arm_lo[:, aa[:, 0]], arm_hi[:, aa[:, 0]],
                                         arm_lo[:, aa[:, 1]], arm_hi[:, aa[:, 1]]), dim=-1) <= margin
        rows = keep_aa.nonzero(as_tuple=False)
        envs, ps = rows[:, 0], rows[:, 1]
        ia = aa[ps, 0]
        ib = aa[ps, 1]
        ok = _obb_gap(ca[envs, ia], Ra[envs, ia], ha[envs, ia],
                      ca[envs, ib], Ra[envs, ib], ha[envs, ib]) <= margin
        by_pair: dict[int, list[int]] = {}
        for e, p in torch.stack([envs[ok], ps[ok]], dim=1).cpu().tolist():
            by_pair.setdefault(p, []).append(e)
        for p, envs in by_pair.items():
            ia, ib = self.arm_arm[p]
            env = torch.tensor(envs, device=pos.device)
            pending += self._gjk(buckets, env, self._world(self.parts[ia], rot, pos, env),
                                 self._world(self.parts[ib], rot, pos, env), margin)
            flush_if_needed()

        ae = []
        for ia, group in self.arm_group:
            for i in self.groups[group]:
                ae.append((arm_pos[ia], ent_pos[i]))
        ae = torch.tensor(ae, dtype=torch.long, device=pos.device)
        keep_ae = torch.linalg.norm(_gap(arm_lo[:, ae[:, 0]], arm_hi[:, ae[:, 0]],
                                         ent_lo[:, ae[:, 1]], ent_hi[:, ae[:, 1]]), dim=-1) <= margin
        rows = keep_ae.nonzero(as_tuple=False)
        envs, ps = rows[:, 0], rows[:, 1]
        ia = ae[ps, 0]
        ib = ae[ps, 1]
        ok = _obb_gap(ca[envs, ia], Ra[envs, ia], ha[envs, ia],
                      cb[envs, ib], Re[envs, ib], hb[envs, ib]) <= margin
        by_pair = {}
        for e, p in torch.stack([envs[ok], ps[ok]], dim=1).cpu().tolist():
            by_pair.setdefault(p, []).append(e)
        for p, envs in by_pair.items():
            ia = arm_ids[ae[p, 0].item()]
            ib = ent_ids[ae[p, 1].item()]
            env = torch.tensor(envs, device=pos.device)
            pending += self._gjk(buckets, env, self._world(self.parts[ia], rot, pos, env),
                                 self._world(self.parts[ib], rot, pos, env), margin)
            flush_if_needed()

        self._flush(buckets, result, margin, cap)
        return result


_CACHE: dict[tuple, HybridGeometry] = {}


def hybrid_penalty_clearance(asset, margin: float = MARGIN, cap: float = CAP,
                            env_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Per-environment minimum hybrid clearance over the non-exempt physical pairs (m)."""
    key = tuple(asset.body_names)
    geom = _CACHE.get(key)
    if geom is None:
        geom = HybridGeometry(list(asset.body_names), asset.data.body_pos_w.device)
        _CACHE[key] = geom
    return geom.min_clearance(asset, margin, cap, env_idx)
