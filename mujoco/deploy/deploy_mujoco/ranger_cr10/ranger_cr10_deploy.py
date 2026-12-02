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

"""Stage 4.6: drive the RangerBox-CR10 in MuJoCo with the trained 8-D teleoperation policy.

One policy, one actor, eight numbers out: ``[vx, wz, cr10_joint1..6]``. The chassis numbers
go through the same base-controller math Isaac Lab uses (``ChassisAction``), the arm numbers
through ``q_default + 0.25 * raw``. The observation is assembled by ``RangerPolicyObs`` from
the same eight terms, in the same order, with the same scales.

Everything that is an *interface* lives in ``ranger_policy.py`` and is checked against the
live Isaac Lab env by ``scripts/ranger_cr10/check_mujoco_interface.py``. This file only wires
it to the keyboard, the zero-velocity filter and the viewer.

Usage:
    python mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py
    python .../ranger_cr10_deploy.py --no-filter          # raw PPO, for comparison
    python .../ranger_cr10_deploy.py --headless --duration 20

The MuJoCo viewer (the C++ ``simulate`` UI) binds plain letters to rendering toggles and
``pynput`` only observes keys, so keep the **terminal** focused while teleoperating -- see
MEMORY.md, "The MuJoCo viewer steals the teleop keys".
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import mujoco

HERE = Path(__file__).resolve().parent
DEPLOY_MUJOCO = HERE.parent.parent  # mujoco/deploy
ROOT = DEPLOY_MUJOCO.parent.parent  # repository root
for p in (str(HERE), str(DEPLOY_MUJOCO), str(ROOT / "scripts" / "ranger_cr10")):
    if p not in sys.path:
        sys.path.append(p)

# the one implementation of the 4.5k filter; deliberately not copied
from base_command_filter import BaseCommandFilter  # noqa: E402
from deploy_mujoco.ranger_cr10.keyboard_teleop import (  # noqa: E402
    HELP_TEXT,
    KeyboardTeleopConfig,
    KeyboardTeleopController,
)
from deploy_mujoco.ranger_cr10.ranger_policy import (  # noqa: E402
    ACTION_SCALE,
    ARM_DEFAULT,
    ARM_JOINT_NAMES,
    STEERING_JOINT_NAMES,
    TCP_DEFAULT_POS_B,
    TCP_DEFAULT_QUAT_B,
    WHEEL_JOINT_NAMES,
    ChassisAction,
    EndEffector,
    RangerPolicyObs,
    act,
    ee_command_from_offset,
    load_actor,
)


class ViewerKeyPin:
    """Stop the MuJoCo viewer's own shortcuts from reacting to the teleop keys.

    The viewer (the C++ ``simulate`` UI) binds all 26 letters to rendering toggles and 0-8 to
    geom-group visibility. ``pynput`` only *observes* keys, so a focused viewer window sees
    every teleop key as well: pressing W turned the meshes into wireframe and 1-6 (the
    attitude keys) hid whole geom groups.

    ``launch_passive`` accepts a ``key_callback``, but it is delivered as an *observation* --
    there is no way to consume the event. So the three pieces of viewer state those keys write
    are pinned instead: ``opt.flags`` (``mjVIS_*``), ``opt.geomgroup`` and ``user_scn.flags``
    (``mjRND_*`` -- wireframe, shadow and reflection live there, which is why pinning only the
    option was not enough). They are snapshotted when the viewer opens and restored after every
    frame, and again in the key callback so not even one wireframe frame is drawn. Camera
    control (mouse, arrows) does not go through these and keeps working.

    ``scripts/ranger_cr10/check_viewer_key_pinning.py`` proves it end to end by typing a real
    ``w`` into the focused window and reading the flag back.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._handle = None
        self._flags = None
        self._geomgroup = None
        self._render_flags = None

    def attach(self, handle) -> None:
        self._handle = handle
        self._flags = handle.opt.flags.copy()
        self._geomgroup = handle.opt.geomgroup.copy()
        self._render_flags = None if handle.user_scn is None else handle.user_scn.flags.copy()

    def set_geomgroup(self, groups) -> None:
        """Change the pinned geom-group mask (used by ``--collision-view``).

        The pin restores whatever it snapshotted at ``attach``, so the pinned copy has to be
        updated too -- otherwise the next key press would put the view back.
        """
        if self._geomgroup is None or self._handle is None:
            return
        self._geomgroup[:] = groups
        if self.enabled:
            self._handle.opt.geomgroup[:] = self._geomgroup

    def restore(self) -> None:
        if not (self.enabled and self._handle is not None):
            return
        self._handle.opt.flags[:] = self._flags
        self._handle.opt.geomgroup[:] = self._geomgroup
        if self._render_flags is not None:
            self._handle.user_scn.flags[:] = self._render_flags

    def key_callback(self, _code: int) -> None:
        """Runs in the viewer thread immediately after a key, before the next draw."""
        self.restore()


class ViewerFocusGuard:
    """Keep the X keyboard focus off the viewer window, so it never sees teleop keys.

    `ViewerKeyPin` can undo the option flags the viewer's shortcuts write, but not the ones
    that live in the viewer's private render scene (wireframe / shadow / reflection: pressing
    W changed 37% of the window's pixels even with a key callback installed -- the callback
    is delivered as an observation and cannot consume the event).

    The viewer only reacts to keys while its window has focus, so the simpler fix is to not
    leave the focus there: the window that had it before `launch_passive` was called gets it
    back, and it is taken back again if the operator clicks the viewer. The mouse still works
    on the viewer without focus, and `pynput` observes keys globally, so teleoperation is
    unaffected. Measured: after the hand-back, pressing W changed 0% of the window's pixels.

    Entirely optional -- if python-xlib or DISPLAY is missing the guard disables itself and
    the deployment behaves as before.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._d = None
        self._prev = None
        self._viewer = None
        self._last_poll = 0.0
        if not enabled:
            return
        try:
            from Xlib import display as xdisplay

            self._d = xdisplay.Display()
            self._prev = self._d.get_input_focus().focus
        except Exception as exc:  # no DISPLAY, no xlib, no focus -- not fatal
            print(f"[focus] guard disabled ({exc})")
            self.enabled = False

    def on_viewer_open(self) -> None:
        if not self.enabled:
            return
        self._d.sync()
        focus = self._d.get_input_focus().focus
        if self._prev is not None and getattr(focus, "id", None) != getattr(self._prev, "id", None):
            self._viewer = focus  # the window the viewer just took the focus with
            self._hand_back()

    def _hand_back(self) -> None:
        from Xlib import X

        try:
            self._d.set_input_focus(self._prev, X.RevertToParent, X.CurrentTime)
            self._d.sync()
        except Exception:
            self.enabled = False

    def poll(self, period: float = 0.2) -> None:
        if not self.enabled or self._viewer is None:
            return
        now = time.time()
        if now - self._last_poll < period:
            return
        self._last_poll = now
        try:
            focus = self._d.get_input_focus().focus
        except Exception:
            self.enabled = False
            return
        if getattr(focus, "id", None) == getattr(self._viewer, "id", None):
            self._hand_back()


def build_script(name: str) -> list[tuple[float, str, str]]:
    """A canned key timeline, so the whole teleop path can be exercised headless.

    ``demo`` is the acceptance sequence (drive forward, move the tool, tilt, turn, reset,
    lower). ``high`` is the Stage 4.15 full-workspace sequence: raise Z, extend X, move Y
    toward the high region, then six Pitch+ presses. Both are run by
    ``--headless --script <name>`` and show each command in the status line.
    """
    if name == "high":
        events = [
            # Move Y into the high region first: the region-aware clamp stops a Z move at
            # the transition/high boundary while Y is still outside -0.335..-0.135. This
            # ordering is what lets the demo actually reach Z+0.60.
            (0.0, "press", "l"), (2.5, "release", "l"),
            (2.6, "press", "u"), (9.1, "release", "u"),
            (9.2, "press", "i"), (11.2, "release", "i"),
        ]
        for k in range(6):
            events += [(11.4 + k * 0.4, "press", "4"), (11.6 + k * 0.4, "release", "4")]
        return events
    if name != "demo":
        raise SystemExit(f"unknown script '{name}' (only 'demo' or 'high')")
    return [
        (1.0, "press", "w"),
        (3.0, "release", "w"),
        (4.0, "press", "i"),
        (6.0, "release", "i"),
        (6.5, "press", "2"),  # roll +5 deg (discrete key)
        (6.6, "release", "2"),
        (7.5, "press", "q"),
        (9.5, "release", "q"),
        (10.0, "press", "r"),  # reset: velocity to zero, target walks home
        (10.5, "release", "r"),
        # stage 4.10: go down with the safe-Z table doing the clamping -- at the default
        # (x, y) the table stops well above the old -0.05, which is the point of the table
        (12.0, "press", "o"),
        (15.0, "release", "o"),
    ]


def load_config(path: Path) -> dict:
    with path.open() as f:
        cfg = yaml.safe_load(f)
    for key in ("policy_path", "scene_path"):
        cfg[key] = cfg[key].replace("{CURRENT_ROOT_DIR}", str(ROOT))
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml", help="YAML in the same directory as this script")
    ap.add_argument("--policy", default=None, help="override policy_path from the config")
    ap.add_argument("--filter", dest="filter", action="store_true", default=None, help="force the filter on")
    ap.add_argument("--no-filter", dest="filter", action="store_false", help="force the filter off")
    ap.add_argument("--headless", action="store_true", help="no viewer window (for timing / CI)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds of sim time; 0 = run until closed")
    ap.add_argument("--script", default=None, help="canned key timeline: 'demo' or 'high'")
    ap.add_argument(
        "--viewer-keys",
        action="store_true",
        help="let the MuJoCo viewer's own letter/digit shortcuts keep working (they collide "
        "with the teleop keys: W = wireframe, 1-6 = geom groups)",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--collision-view",
        action="store_true",
        help="draw the collision geometry instead of the visual meshes (stage 4.9: what the "
        "simulator actually collides with, including the lidar, both cameras and the gripper)",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(HERE / args.config)
    policy_path = args.policy or cfg["policy_path"]

    # One source for the authored posture: the physical reset, the observation's joint
    # offset, the action target offset, the keyboard TCP default and the initial command all
    # read these values. A config without a `defaults` block keeps the 4.10 deployment pose.
    defaults = cfg.get("defaults", {})
    arm_default = np.asarray(defaults.get("arm_default_q", ARM_DEFAULT), dtype=np.float64)
    tcp_default_pos = np.asarray(defaults.get("tcp_default_pos", TCP_DEFAULT_POS_B), dtype=np.float64)
    tcp_default_quat = np.asarray(defaults.get("tcp_default_quat", TCP_DEFAULT_QUAT_B), dtype=np.float64)

    model = mujoco.MjModel.from_xml_path(cfg["scene_path"])
    model.opt.timestep = float(cfg["simulation_dt"])
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for i, value in enumerate(arm_default, 1):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cr10_joint{i}")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"cr10_joint{i}_pos")
        data.qpos[model.jnt_qposadr[jid]] = value
        if aid >= 0:
            data.ctrl[aid] = value
    mujoco.mj_forward(model, data)

    decimation = int(cfg["control_decimation"])
    actor, kind = load_actor(policy_path, args.device)

    obs_builder = RangerPolicyObs(model, data, arm_default=arm_default)
    ee = EndEffector(model, data)
    chassis = ChassisAction()

    def ctrl_id(name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    steer_ids = [ctrl_id(f"{n}_pos") for n in STEERING_JOINT_NAMES]
    wheel_ids = [ctrl_id(f"{n}_vel") for n in WHEEL_JOINT_NAMES]
    arm_ids = [ctrl_id(f"{n}_pos") for n in ARM_JOINT_NAMES]

    fcfg = cfg["filter"]
    use_filter = fcfg["enabled"] if args.filter is None else args.filter
    filt = BaseCommandFilter(
        vx_deadband=fcfg["vx_deadband"] if use_filter else 0.0,
        wz_deadband=fcfg["wz_deadband"] if use_filter else 0.0,
        lock_output=bool(fcfg["lock_output"]) and use_filter,
        hysteresis=fcfg["hysteresis"],
    )

    kcfg = cfg["keyboard"]
    kb = KeyboardTeleopController(
        default_pos=tcp_default_pos,
        default_quat=tcp_default_quat,
        cfg=KeyboardTeleopConfig(
            vx_max=kcfg["vx_max"],
            wz_max=kcfg["wz_max"],
            vel_rate=kcfg["vel_rate"],
            vel_return_rate=kcfg["vel_return_rate"],
            profile=kcfg.get("profile", "4.9"),
            use_z_table=bool(kcfg.get("use_z_table", True)),
            region_aware=bool(kcfg.get("region_aware", False)),
        ),
    )

    print(HELP_TEXT)
    print(f"policy  {policy_path}  ({kind})")
    print(
        f"filter  {'on' if filt.enabled else 'off'}  vx_deadband={filt.vx_deadband} wz_deadband={filt.wz_deadband} "
        f"lock={filt.lock_output}"
    )
    print(
        f"workspace profile {kb.cfg.profile}: "
        f"X {kb.cfg.pos_limits[0][0]:+.2f}..{kb.cfg.pos_limits[0][1]:+.2f}  "
        f"Y {kb.cfg.pos_limits[1][0]:+.2f}..{kb.cfg.pos_limits[1][1]:+.2f}  "
        f"Z {kb.cfg.pos_limits[2][0]:+.2f}..{kb.cfg.pos_limits[2][1]:+.2f} m | "
        f"roll {kb.cfg.ori_limits_deg[0][0]:+.0f}..{kb.cfg.ori_limits_deg[0][1]:+.0f}  "
        f"pitch {kb.cfg.ori_limits_deg[1][0]:+.0f}..{kb.cfg.ori_limits_deg[1][1]:+.0f}  "
        f"yaw {kb.cfg.ori_limits_deg[2][0]:+.0f}..{kb.cfg.ori_limits_deg[2][1]:+.0f} deg"
    )
    print("keep this terminal focused: the MuJoCo viewer also listens to letters\n")

    import torch

    last_action = np.zeros(8)
    vx_eff, wz_eff = 0.0, 0.0
    obs = obs_builder.reset(
        last_action,
        (vx_eff, wz_eff),
        ee_command_from_offset((0, 0, 0), (0, 0, 0), tcp_default_pos, tcp_default_quat),
    )

    physics_dt = float(model.opt.timestep)
    tick = 0
    sim_time = 0.0
    status_period = 1.0 / float(cfg.get("status_fps", 5.0))
    next_status = 0.0

    def step_once() -> None:
        nonlocal last_action, vx_eff, wz_eff, obs, tick, sim_time
        kb.update(decimation * physics_dt)
        raw_vx, raw_wz = kb.velocity_command

        vx_t = torch.tensor([raw_vx], dtype=torch.float32)
        wz_t = torch.tensor([raw_wz], dtype=torch.float32)
        vx_t, wz_t = filt.filter_command(vx_t, wz_t)
        vx_eff, wz_eff = float(vx_t[0]), float(wz_t[0])

        ee_cmd = np.asarray(kb.ee_pose_command_b, dtype=np.float64)
        obs = obs_builder.push(last_action, (vx_eff, wz_eff), ee_cmd)
        raw = act(actor, obs, args.device)

        a_t = torch.as_tensor(raw, dtype=torch.float32).unsqueeze(0)
        a_t = filt.filter_action(a_t, vx_t, wz_t)
        raw = a_t[0].numpy().astype(np.float64)

        base = chassis.apply(raw[:2])
        data.ctrl[steer_ids] = base["steering_target"]
        data.ctrl[wheel_ids] = base["wheel_speed_target"]
        data.ctrl[arm_ids] = arm_default + ACTION_SCALE * raw[2:]

        for _ in range(decimation):
            mujoco.mj_step(model, data)
        sim_time += decimation * physics_dt
        last_action = raw
        tick += 1

    # -- clearance readout (stage 4.9) -------------------------------------------------
    # The same question the training reward asks, answered with the real collision geometry
    # instead of the reward's sphere proxy. Bodies here are the ones in PROTECTED and the arm
    # chain; the arm mount is left out because MuJoCo excludes it against the chassis.
    _PROTECTED_BODIES = ("lidar_link0", "d435_link", "base_link")
    _ARM_BODIES = (
        "cr10_Link1",
        "cr10_Link2",
        "cr10_Link3",
        "cr10_Link4",
        "cr10_Link5",
        "cr10_Link6",
        "gripper_base_link",
        "d455_link",
    )

    def _collision_geoms(names):
        ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
        return [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids and model.geom_contype[g] != 0]

    _arm_geoms = _collision_geoms(_ARM_BODIES)
    _prot_geoms = _collision_geoms(_PROTECTED_BODIES)

    def clear(cap: float = 0.10) -> float:
        best = cap
        for g1 in _arm_geoms:
            for g2 in _prot_geoms:
                d = mujoco.mj_geomDistance(model, data, g1, g2, best, None)
                if d < best:
                    best = d
        return best

    def status() -> None:
        vx, wz = kb.velocity_command
        pos_off, rpy_off = kb.pose_offset
        ee_cmd = np.asarray(kb.ee_pose_command_b, dtype=np.float64)
        pos_err, ori_err = ee.errors(ee_cmd)
        lin, ang = obs_builder.base_velocity_local()
        # which axis is pinned at its clamp -- the operator sees "U does nothing" otherwise
        limits = []
        z_floor, z_reason = kb.z_floor()
        for name, val, lim in (
            ("X", pos_off[0], kb.cfg.pos_limits[0]),
            ("Y", pos_off[1], kb.cfg.pos_limits[1]),
            ("Z", pos_off[2], (z_floor, kb.cfg.pos_limits[2][1])),
            ("roll", rpy_off[0], tuple(math.radians(v) for v in kb.cfg.ori_limits_deg[0])),
            ("pitch", rpy_off[1], tuple(math.radians(v) for v in kb.cfg.ori_limits_deg[1])),
            ("yaw", rpy_off[2], tuple(math.radians(v) for v in kb.cfg.ori_limits_deg[2])),
        ):
            if abs(val - lim[1]) < 1e-3:
                limits.append(f"{name}+")
            elif abs(val - lim[0]) < 1e-3:
                # stage 4.10: say *why* Z stopped, because the bound moves with X/Y
                limits.append(f"{name}-({z_reason})" if name == "Z" else f"{name}-")
        at_limit = f" | ** 已到限位: {' '.join(limits)} **" if limits else ""
        # stage 4.9: how close the arm is to the lidar / chassis camera / chassis, so the
        # operator can see the safety margin rather than discover it by watching a mesh go
        # through another mesh
        gap = clear()
        near = f" | 间隙 {gap * 1000:4.0f}mm" if gap < 0.05 else ""
        line = (
            f"t={sim_time:6.1f}s | cmd vx {vx:+.3f} wz {wz:+.3f} -> {vx_eff:+.3f} {wz_eff:+.3f} | "
            f"base v {lin[0]:+.3f} w {ang[2]:+.3f} | "
            f"EE off {pos_off[0]:+.3f} {pos_off[1]:+.3f} {pos_off[2]:+.3f} m "
            f"rpy {np.degrees(rpy_off[0]):+5.1f} {np.degrees(rpy_off[1]):+5.1f} {np.degrees(rpy_off[2]):+5.1f} deg | "
            f"err {pos_err * 1000:5.1f} mm {np.degrees(ori_err):4.2f} deg | filter {'on' if filt.enabled else 'off'}"
            f"{near}{at_limit}"
        )
        if sys.stdout.isatty():
            sys.stdout.write("\r" + line)
        else:
            print(line)
        sys.stdout.flush()

    script = build_script(args.script) if args.script else []
    if script:
        print(f"scripted keyboard: {len(script)} events, ends at {script[-1][0]:.1f} s\n")

    def run_script_events() -> None:
        while script and sim_time >= script[0][0]:
            _, mode, key = script.pop(0)
            (kb.press if mode == "press" else kb.release)(key)
            print(f"  [t={sim_time:5.1f}s] {mode} '{key}'")

    start = time.time()
    if args.headless:
        while args.duration <= 0.0 or sim_time < args.duration:
            t0 = time.time()
            run_script_events()
            step_once()
            if sim_time >= next_status:
                status()
                next_status += status_period
            if args.duration <= 0.0 and kb.running is False:
                break
            throttle = t0 + decimation * physics_dt - time.time()
            if throttle > 0:
                time.sleep(throttle)
    else:
        from mujoco import viewer as mj_viewer

        # the teleop letters collide with the viewer's rendering toggles: keep the focus off
        # the viewer window, and pin the option flags it could still reach; see the two classes
        pin = ViewerKeyPin(enabled=not args.viewer_keys)
        focus_guard = ViewerFocusGuard(enabled=not args.viewer_keys)
        with mj_viewer.launch_passive(model, data, key_callback=pin.key_callback) as v:
            pin.attach(v)
            # stage 4.9: show the geometry that actually collides (group 3) and hide the
            # visual meshes (group 2). `attach` above snapshots the groups, so this has to
            # come after it or the pin would immediately restore the defaults.
            if args.collision_view:
                pin.set_geomgroup([0, 0, 0, 1, 0, 0])
            focus_guard.on_viewer_open()
            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = base_id
            v.cam.distance = 3.5
            v.cam.elevation = -18
            v.cam.azimuth = 120

            while v.is_running() and kb.running:
                t0 = time.time()
                run_script_events()
                step_once()
                v.sync()
                pin.restore()
                focus_guard.poll()
                if sim_time >= next_status:
                    status()
                    next_status += status_period
                throttle = t0 + decimation * physics_dt - time.time()
                if throttle > 0:
                    time.sleep(throttle)
                if args.duration > 0.0 and sim_time >= args.duration:
                    break

    print()
    print(f"stopped after {tick} policy steps, {sim_time:.1f} s of sim time (wall {time.time() - start:.1f} s)")
    kb.close()
    if not args.headless:
        # The passive viewer's GL teardown segfaults on this machine (reproduced with a bare
        # `launch_passive` loop and no policy at all, on both the default GL backend and EGL).
        # Nothing is left to do after the summary, so skip interpreter teardown rather than
        # exit 139 on every session.
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
