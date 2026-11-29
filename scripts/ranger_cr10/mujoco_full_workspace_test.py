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

"""Open-loop keyboard test of the selected Stage 4.15 policy in MuJoCo.

Drives the real deploy stack (keyboard -> region-aware clamps -> filter -> policy -> arm /
chassis actuators) through the full workspace and records what the operator would see:

1. default hold, actual TCP lateral offset and tool-axis alignment;
2. X/Y/Z six directions from a mid-height pose;
3. Roll/Pitch/Yaw positive and negative steps;
4. low -> mid -> high, including Z+0.60 / Pitch+30;
5. R walk-back to the default;
6. chassis and arm commanded together.

Frames are rendered offscreen at every phase (side/top/oblique). This is not a safety proof;
fine-mesh collision of the actual trajectories is checked separately.

Run (headless, offscreen EGL):
    MUJOCO_GL=egl python scripts/ranger_cr10/mujoco_full_workspace_test.py \
        --config config_full_best.yaml --out outputs/stage415/mujoco_best
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "mujoco" / "deploy"
ARM = DEPLOY / "deploy_mujoco" / "ranger_cr10"
sys.path.insert(0, str(DEPLOY))
sys.path.insert(0, str(DEPLOY / "deploy_mujoco"))
sys.path.insert(0, str(ARM))

import mujoco  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from base_command_filter import BaseCommandFilter  # noqa: E402
from deploy_mujoco.ranger_cr10 import ranger_policy as rp  # noqa: E402
from deploy_mujoco.ranger_cr10.keyboard_teleop import KeyboardTeleopConfig, KeyboardTeleopController  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config_full_best.yaml")
ap.add_argument("--out", default="outputs/stage415/mujoco_best")
ap.add_argument("--device", default="cpu")
ap.add_argument("--render", action="store_true", default=True)
ap.add_argument("--no-render", dest="render", action="store_false")
args = ap.parse_args()

cfg_path = ARM / args.config
cfg = yaml.safe_load(cfg_path.read_text())
for key in ("policy_path", "scene_path"):
    cfg[key] = cfg[key].replace("{CURRENT_ROOT_DIR}", str(ROOT))
defaults = cfg.get("defaults", {})
arm_default = np.asarray(defaults.get("arm_default_q", rp.ARM_DEFAULT), dtype=np.float64)
tcp_pos = np.asarray(defaults.get("tcp_default_pos", rp.TCP_DEFAULT_POS_B), dtype=np.float64)
tcp_quat = np.asarray(defaults.get("tcp_default_quat", rp.TCP_DEFAULT_QUAT_B), dtype=np.float64)

model = mujoco.MjModel.from_xml_path(cfg["scene_path"])
model.opt.timestep = float(cfg["simulation_dt"])
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
for index, value in enumerate(arm_default, 1):
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{index}")
    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"cr10_joint{index}_pos")
    data.qpos[model.jnt_qposadr[joint]] = value
    if actuator >= 0:
        data.ctrl[actuator] = value
mujoco.mj_forward(model, data)

decimation = int(cfg["control_decimation"])
physics_dt = float(model.opt.timestep)
actor, kind = rp.load_actor(cfg["policy_path"], args.device)
obs_builder = rp.RangerPolicyObs(model, data, arm_default=arm_default)
ee = rp.EndEffector(model, data)
chassis = rp.ChassisAction()

def ctrl_id(name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

steer_ids = [ctrl_id(f"{n}_pos") for n in rp.STEERING_JOINT_NAMES]
wheel_ids = [ctrl_id(f"{n}_vel") for n in rp.WHEEL_JOINT_NAMES]
arm_ids = [ctrl_id(f"{n}_pos") for n in rp.ARM_JOINT_NAMES]

fcfg = cfg["filter"]
filt = BaseCommandFilter(
    vx_deadband=fcfg["vx_deadband"] if fcfg["enabled"] else 0.0,
    wz_deadband=fcfg["wz_deadband"] if fcfg["enabled"] else 0.0,
    lock_output=bool(fcfg["lock_output"]) and fcfg["enabled"],
    hysteresis=fcfg["hysteresis"],
)
kcfg = cfg["keyboard"]
kb = KeyboardTeleopController(
    default_pos=tcp_pos,
    default_quat=tcp_quat,
    cfg=KeyboardTeleopConfig(
        vx_max=kcfg["vx_max"],
        wz_max=kcfg["wz_max"],
        vel_rate=kcfg["vel_rate"],
        vel_return_rate=kcfg["vel_return_rate"],
        profile=kcfg.get("profile", "4.15_full"),
        use_z_table=bool(kcfg.get("use_z_table", False)),
        region_aware=bool(kcfg.get("region_aware", True)),
    ),
    start_listener=False,
)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
frames_dir = out / "frames"
frames_dir.mkdir(exist_ok=True)

renderer = None
if args.render:
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    renderer = mujoco.Renderer(model, height=720, width=1280)

rows = []
last_action = np.zeros(8)
vx_eff, wz_eff = 0.0, 0.0
obs = obs_builder.reset(last_action, (vx_eff, wz_eff), rp.ee_command_from_offset((0, 0, 0), (0, 0, 0), tcp_pos, tcp_quat))
sim_time = 0.0
phase = "initial"


def render_phase(name: str) -> None:
    if renderer is None:
        return
    base = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = base
    camera.distance = 3.2
    for view, azimuth, elevation in (("side", 135.0, -15.0), ("top", 90.0, -85.0), ("oblique", 45.0, -25.0)):
        camera.azimuth = azimuth
        camera.elevation = elevation
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        try:
            from PIL import Image

            Image.fromarray(image).save(frames_dir / f"{name}_{view}.png")
        except Exception as exc:  # pragma: no cover
            print(f"render save failed: {exc}")


def step_once() -> None:
    global last_action, vx_eff, wz_eff, obs, sim_time
    kb.update(decimation * physics_dt)
    raw_vx, raw_wz = kb.velocity_command
    vx_t = torch.tensor([raw_vx], dtype=torch.float32)
    wz_t = torch.tensor([raw_wz], dtype=torch.float32)
    vx_t, wz_t = filt.filter_command(vx_t, wz_t)
    vx_eff, wz_eff = float(vx_t[0]), float(wz_t[0])
    ee_cmd = np.asarray(kb.ee_pose_command_b, dtype=np.float64)
    obs = obs_builder.push(last_action, (vx_eff, wz_eff), ee_cmd)
    raw = rp.act(actor, obs, args.device)
    action_t = torch.as_tensor(raw, dtype=torch.float32).unsqueeze(0)
    action_t = filt.filter_action(action_t, vx_t, wz_t)
    raw = action_t[0].numpy().astype(np.float64)
    base = chassis.apply(raw[:2])
    data.ctrl[steer_ids] = base["steering_target"]
    data.ctrl[wheel_ids] = base["wheel_speed_target"]
    data.ctrl[arm_ids] = arm_default + rp.ACTION_SCALE * raw[2:]
    for _ in range(decimation):
        mujoco.mj_step(model, data)
    sim_time += decimation * physics_dt
    last_action = raw
    record()


def record() -> None:
    tcp_b, tcp_q = ee.tcp_pose_b()
    cmd = np.asarray(kb.ee_pose_command_b, dtype=np.float64)
    pos_err = float(np.linalg.norm(tcp_b - cmd[:3]) * 1000.0)
    rot_err = math.degrees(rp.orientation_error(tcp_q, cmd[3:]))
    R = rp.quat_to_matrix(tcp_q)
    tool_z = R[:, 2]
    base_R = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")].reshape(3, 3)
    tool_z_b = base_R.T @ tool_z
    q = [
        float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")]])
        for i in range(1, 7)
    ]
    base_v = obs_builder.base_velocity_local()
    rows.append({
        "phase": phase,
        "sim_time_s": round(sim_time, 3),
        "cmd_x": float(cmd[0]), "cmd_y": float(cmd[1]), "cmd_z": float(cmd[2]),
        "tcp_x": float(tcp_b[0]), "tcp_y": float(tcp_b[1]), "tcp_z": float(tcp_b[2]),
        "pos_err_mm": pos_err,
        "rot_err_deg": rot_err,
        "tool_z_dot_base_x": float(tool_z_b[0]),
        "base_vx": float(base_v[0][0]), "base_wz": float(base_v[1][2]),
        "q": json.dumps(q),
        "kb_pos": json.dumps([float(v) for v in kb.pose_offset[0]]),
        "kb_rpy": json.dumps([float(v) for v in kb.pose_offset[1]]),
    })


def hold(key: str, seconds: float) -> None:
    kb.press(key)
    for _ in range(max(1, int(round(seconds * 10)))):
        step_once()
    kb.release(key)
    for _ in range(2):
        step_once()


def hold_two(k1: str, k2: str, seconds: float) -> None:
    kb.press(k1)
    kb.press(k2)
    for _ in range(max(1, int(round(seconds * 10)))):
        step_once()
    kb.release(k1)
    kb.release(k2)


def tap(key: str, count: int = 1) -> None:
    for _ in range(count):
        kb.press(key)
        step_once()
        kb.release(key)
        step_once()


# 1 default hold
phase = "default_hold"
for _ in range(30):
    step_once()
render_phase("01_default")

# 2 six directions from a mid-high pose
phase = "move_to_six_center"
hold("u", 4.5)
hold("l", 2.0)
hold("i", 2.0)
for name, key, seconds in (("x_plus", "i", 1.0), ("x_minus", "k", 1.0), ("y_plus", "j", 1.0),
                           ("y_minus", "l", 1.0), ("z_plus", "u", 1.0), ("z_minus", "o", 1.0)):
    phase = name
    hold(key, seconds)
    render_phase(f"02_{name}")

# 3 rotations
phase = "rotations"
tap("2", 3)
tap("1", 3)
tap("4", 6)
render_phase("03_pitch_plus")
tap("3", 6)
tap("6", 3)
tap("5", 3)

# 4 low -> mid -> high
phase = "low"
hold("o", 12.0)
render_phase("04_low")
phase = "back_to_mid"
hold("u", 5.0)
phase = "high"
hold("u", 4.0)
render_phase("05_high")
phase = "high_pitch30"
tap("4", 6)
render_phase("06_high_pitch30")

# 5 R return
phase = "return_R"
kb.press("r")
for _ in range(120):
    step_once()
kb.release("r")
render_phase("07_return")

# 6 chassis + arm together
phase = "chassis_arm"
hold_two("w", "i", 3.0)
render_phase("08_chassis_arm")

with (out / "mujoco_full_test.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
default_rows = [r for r in rows if r["phase"] == "default_hold"]
default = default_rows[-1]
summary = {
    "policy": cfg["policy_path"],
    "config": str(cfg_path),
    "default_tcp": tcp_pos.tolist(),
    "default_q": arm_default.tolist(),
    "default_actual_tcp": [default["tcp_x"], default["tcp_y"], default["tcp_z"]],
    "default_tcp_y_from_centerline_mm": default["tcp_y"] * 1000.0,
    "default_lateral_offset_from_authored_mm": (default["tcp_y"] + 0.065) * 1000.0,
    "default_tool_z_dot_base_x": default["tool_z_dot_base_x"],
    "default_pos_err_mm": default["pos_err_mm"],
    "default_rot_err_deg": default["rot_err_deg"],
    "phases": len({r["phase"] for r in rows}),
    "rows": len(rows),
    "note": "Open-loop keyboard test; fine collision is checked separately. The two default offsets are: TCP y from the chassis centreline, and the change from the authored -0.065 m default.",
}
(out / "mujoco_full_test.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
print(f"wrote {out / 'mujoco_full_test.csv'}")
