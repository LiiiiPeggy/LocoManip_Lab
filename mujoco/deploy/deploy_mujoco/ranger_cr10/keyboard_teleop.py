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

"""Keyboard teleoperation for the RangerBox-CR10: keys in, the two commands out.

Deliberately free of Isaac Sim, MuJoCo and numpy so the *same* object drives the policy in
both places -- the deployment acceptance criterion is "the MuJoCo keyboard behaves like the
Isaac Lab one", and one implementation is the only way to be sure of that. The only
optional dependency is ``pynput`` for the real listener; the state machine itself is driven
by ``press``/``release`` and can be exercised without a keyboard at all, which is what
``scripts/ranger_cr10/check_keyboard_teleop.py`` does.

What it produces, and why not the same thing GO2-PIPER's controller produces
--------------------------------------------------------------------------
``KeyboardController`` in the parent directory holds both ramps at their last value when
the keys are released. For an end-effector target that is right -- the task in
``docs/plans/teleop_plan.md`` says "releasing the arm keys leaves the target where it was".
For the chassis it is not: a velocity that stays at 0.4 m/s after the operator lets go is a
robot that keeps driving. Here the velocity **spring-returns to zero** and the pose target
holds, which is what the task brief asks for and is the one behavioural difference from the
reference implementation worth naming.

The other difference is the end-effector attitude. GO2-PIPER's controller computes pitch
and yaw compensation from the mount point so that the tool points at the target. That is a
property of its arm and its task; the trained policy here expects an attitude *offset about
the chassis axes from the tool's own default attitude*, which is what
``UniformTCPBodyPoseCommand`` samples. Reusing the mount-point heuristic would command
poses the policy never saw.

Reset semantics
---------------
``R`` zeroes the velocity **immediately** and walks the end-effector target back to neutral
at the ordinary key rate instead of snapping it. Snapping would be a step change in the
commanded pose, and "the reset must not cause a dangerous jump" is a requirement; ramping
costs a second or two and moves the arm no faster than the operator could have.

Key map
-------
    W / S      chassis forward / backward          I / K   tool X + / -
    Q / E      turn left / right                   J / L   tool Y + / -
    A / D      reserved (no vy on this chassis)    U / O   tool Z + / -
    1 / 2      roll  - / +                         3 / 4   pitch - / +
    5 / 6      yaw   - / +                         R       reset    ESC  quit
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _workspace_box():
    """The shared workspace definition, loaded by path.

    `scripts/ranger_cr10/workspace_limits.py` is the single source for the six limits: the
    Isaac task's curriculum reads the same file, so the keyboard cannot drift away from what
    the policy was trained on (stage 4.7). Falls back to ``None`` when the file is absent, and
    the dataclass defaults below then apply.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "scripts" / "ranger_cr10" / "workspace_limits.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("ranger_workspace_limits", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    return None


def _load_z_table():
    """The measured safe-Z table, if it is next to workspace_limits.py."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "scripts" / "ranger_cr10" / "safe_z_table.json"
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return None


_WS = _workspace_box()
_BOX_DEG = _WS.degrees(_WS.KEYBOARD_BOX) if _WS is not None else None

# ---------------------------------------------------------------------------
# key map
# ---------------------------------------------------------------------------

# (positive key, negative key, limit field) per chassis axis, in (vx, wz) order
VELOCITY_KEYS = (("w", "s", "vx_max"), ("q", "e", "wz_max"))
RESERVED_KEYS = {"a", "d"}

POSITION_KEYS = {
    "i": (+1, 0),
    "k": (-1, 0),  # x
    "j": (+1, 1),
    "l": (-1, 1),  # y
    "u": (+1, 2),
    "o": (-1, 2),  # z
}

# discrete attitude steps, applied once per press: char -> (axis, sign)
ORIENTATION_KEYS = {
    "1": (0, -1),
    "2": (0, +1),  # roll
    "3": (1, -1),
    "4": (1, +1),  # pitch
    "5": (2, -1),
    "6": (2, +1),  # yaw
}

HOME_KEY = "r"

HELP_TEXT = """
========================================
  RangerBox-CR10 keyboard teleoperation
========================================
  [Chassis]                      [Tool position]
    W / S   forward / backward     I / K   X + / -
    Q / E   turn left / right      J / L   Y + / -
    A / D   reserved (no vy)       U / O   Z + / -

  [Tool orientation]             [Other]
    1 / 2   roll  - / +            R       reset (velocity to zero,
    3 / 4   pitch - / +                    target walks back to neutral)
    5 / 6   yaw   - / +            ESC     quit

  Releasing the chassis keys returns the velocity to zero.
  Releasing the tool keys holds the target where it is.
========================================
"""


def quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """(w, x, y, z), matching ``isaaclab.utils.math.quat_from_euler_xyz``.

    Reimplemented rather than imported because this module must stay importable without
    Isaac Sim. ``check_keyboard_teleop.py`` compares it against the Isaac Lab version
    numerically, so the duplication cannot drift unnoticed.
    """
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def quat_mul(a, b):
    """Hamilton product, ``(w, x, y, z)``, matching ``isaaclab.utils.math.quat_mul``."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


@dataclass
class KeyboardTeleopConfig:
    """Rates and limits. Defaults match the trained policy's command ranges."""

    vx_max: float = 0.5
    wz_max: float = 0.5
    vel_rate: float = 0.5
    """units/s while a chassis key is held"""
    vel_return_rate: float = 1.0
    """units/s decay toward zero once no chassis key is held"""

    pos_rate: float = 0.10
    """m/s while a position key is held"""

    pos_limits: tuple = (
        tuple(_BOX_DEG[k] for k in ("pos_x", "pos_y", "pos_z"))
        if _BOX_DEG
        else ((-0.12, 0.12), (-0.15, 0.15), (-0.12, 0.10))
    )
    """per-axis offset limits, metres.

    These are the trained sampling box, not the model's limit ranges -- as of stage 4.7 they
    come from `scripts/ranger_cr10/workspace_limits.py`, the same file the Isaac task's
    curriculum reads. Driving the tool past what the policy was trained on makes the arm lag
    visibly rather than fail loudly (measured in stage 4.5: at a 0.30 m offset the
    end-effector error climbed to 0.28 m). The limits are enforced by clamping, so the
    operator simply stops at the edge of what works; the status line says which axis is at
    its edge.
    """

    profile: str = "4.10"
    """Which measured workspace the clamps come from (``4.7``, ``4.8``, ``4.8_explore``).

    ``4.7`` and ``4.8`` are boxes a policy has been measured to hold. ``4.8_explore`` is the
    unverified candidate box: it exists so the operator can feel where the policy gives up,
    and the status line says ``探索区`` while the target is outside the verified box.
    """

    ori_step_deg: float = 5.0
    """degrees per discrete attitude press"""

    ori_home_rate_deg: float = 30.0
    """degrees/s for the walk-back to neutral, which has no held key to pace it"""

    ori_limits_deg: tuple = (
        tuple(_BOX_DEG[k] for k in ("roll", "pitch", "yaw"))
        if _BOX_DEG
        else ((-22.9, 22.9), (-22.9, 22.9), (-28.6, 28.6))
    )
    """per-axis offset limits, degrees (low, high) -- the trained box, same reasoning as pos_limits.

    Signed pairs, not magnitudes. Written as ``((22.9, 22.9), ...)`` first, which read as a
    ``(low, high)`` box collapses to the single point +22.9 deg: every attitude key then jumped
    to the positive limit on the first press, and the minus keys did the same. The training box
    (``EE_OFFSET_RANGES``: roll/pitch +-0.40 rad = +-22.9 deg, yaw +-0.50 rad = +-28.6 deg) is
    symmetric, which is what these numbers are.
    """

    home_rate_scale: float = 1.0
    """the reset walk-back uses the ordinary rates times this"""

    region_aware: bool = False
    """clamp X/Y/rpy to the validated Stage 4.15 region that contains the current Z.

    The full profile's outer box is the union of four regions with different X/Y and
    attitude envelopes; sampling their union would let the operator command combinations no
    region validated. With this flag, X/Y/rpy are clamped to the current region and a Z move
    that would enter a region whose envelope does not contain the current X/Y/rpy is blocked
    at the boundary (never snapped), so transitions stay continuous and the operator is
    forced to move into the next envelope first. Requires ``workspace_limits.FULL_REGIONS``.
    """

    use_z_table: bool = True
    """apply the measured 4.10 safe-Z table (``safe_z_table.json``) on top of the profile.

    The table's ``default_tcp_b`` is the 4.10 TCP (0.8998, -0.0999, 0.3727) and its x/y
    columns are offsets from that pose. It is therefore only valid for the 4.10 deployment;
    a profile measured about a different default (Stage 4.14/4.15) must set this to False
    and rely on its profile's constant Z lower bound, which those workspaces were validated
    against with the fine mesh.
    """

    def __post_init__(self) -> None:
        """Take the clamps from the selected profile, so a profile switch is one config line."""
        self._z_table = _load_z_table() if self.use_z_table else None
        self._regions = tuple(_WS.FULL_REGIONS) if (self.region_aware and _WS is not None) else None
        if _WS is None:
            return
        box = _WS.degrees(_WS.keyboard_box(self.profile))
        self.pos_limits = tuple(tuple(box[k]) for k in ("pos_x", "pos_y", "pos_z"))
        self.ori_limits_deg = tuple(tuple(box[k]) for k in ("roll", "pitch", "yaw"))

    def z_floor(self, x: float, y: float) -> tuple[float, str]:
        """Lowest safe Z offset at this (x, y), from the measured table.

        Stage 4.10 replaced the single ``Z >= -0.05`` clamp with this: above the lidar the
        floor is high, out in front it is -0.20 or lower. Bilinear interpolation between
        columns, clamped to the table's own edge, so the limit moves smoothly with X/Y.
        """
        t = self._z_table
        if not t:
            return self.pos_limits[2][0], "恒定盒(无安全表)"
        xs, ys, z = t["x"], t["y"], t["z_min"]
        xi = min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2)
        yi = min(max(np.searchsorted(ys, y) - 1, 0), len(ys) - 2)
        tx = (x - xs[xi]) / (xs[xi + 1] - xs[xi]) if xs[xi + 1] != xs[xi] else 0.0
        ty = (y - ys[yi]) / (ys[yi + 1] - ys[yi]) if ys[yi + 1] != ys[yi] else 0.0
        tx, ty = min(max(tx, 0.0), 1.0), min(max(ty, 0.0), 1.0)
        a = z[yi][xi] * (1 - tx) + z[yi][xi + 1] * tx
        b = z[yi + 1][xi] * (1 - tx) + z[yi + 1][xi + 1] * tx
        floor = a * (1 - ty) + b * ty
        floor = max(floor, self.pos_limits[2][0])
        return float(floor), "安全表(x,y)"


class KeyboardTeleopController:
    """Turns key presses into ``(vx, wz)`` and a chassis-relative tool target.

    ``default_pos`` and ``default_quat`` are the tool's pose at the arm's default
    configuration, relative to ``base_link`` -- the neutral the offsets are measured from.
    They are arguments rather than constants here because the numbers themselves belong to
    the task definition (``pose_command_teleop.py``); a check script asserts that the ones
    the deployment passes in are the ones the policy was trained against.
    """

    def __init__(
        self,
        default_pos,
        default_quat,
        cfg: KeyboardTeleopConfig | None = None,
        start_listener: bool = True,
    ):
        self.cfg = cfg or KeyboardTeleopConfig()
        self.default_pos = tuple(float(v) for v in default_pos)
        self.default_quat = tuple(float(v) for v in default_quat)

        self._velocity = [0.0, 0.0]  # (vx, wz)
        self._pos_offset = [0.0, 0.0, 0.0]  # metres, chassis frame
        self._rpy_offset = [0.0, 0.0, 0.0]  # radians, chassis axes

        self._pressed: set[str] = set()
        self._consumed: set[str] = set()  # edge-trigger state for the discrete keys
        self._homing = False
        self._lock = threading.Lock()
        self.running = True
        self._warned_reserved = False

        self._listener = None
        self._display_thread = None
        self._last_time = time.time()
        if start_listener:
            self._start_listener()

    # -- public interface --------------------------------------------------

    def press(self, char: str) -> None:
        """Register a key as held. The real listener calls this; tests call it directly."""
        with self._lock:
            self._pressed.add(char)
            if char in RESERVED_KEYS and not self._warned_reserved:
                self._warned_reserved = True
                print(f"[keyboard] '{char}' is reserved on this chassis (no lateral motion); ignored")

    def release(self, char: str) -> None:
        with self._lock:
            self._pressed.discard(char)
            self._consumed.discard(char)

    def update(self, dt: float) -> None:
        """Advance the ramps by ``dt`` seconds. Call once per control step."""
        with self._lock:
            keys = frozenset(self._pressed)

        # the home trigger is handled first so that a tool key pressed on the same step
        # cancels the walk-back *before* it is applied -- otherwise that first press is
        # consumed with no effect and the operator has to press twice
        self._update_home_trigger(keys)
        self._update_velocity(keys, dt)
        self._update_position(keys, dt)
        self._update_orientation(keys)
        self._update_home_walk(dt)

    @property
    def velocity_command(self) -> tuple[float, float]:
        with self._lock:
            return (self._velocity[0], self._velocity[1])

    @property
    def pose_offset(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The commanded offset from neutral: (position in m, rpy offset in rad)."""
        with self._lock:
            return (tuple(self._pos_offset), tuple(self._rpy_offset))

    @property
    def ee_pose_command_b(self) -> tuple[float, ...]:
        """The 7-vector the policy observes: ``(x, y, z, qw, qx, qy, qz)`` relative to base_link."""
        with self._lock:
            pos = tuple(self.default_pos[i] + self._pos_offset[i] for i in range(3))
            offset_quat = quat_from_euler_xyz(*self._rpy_offset)
            quat = quat_mul(offset_quat, self.default_quat)
        return pos + quat

    def start_display(self, fps: float = 10.0) -> None:
        if self._display_thread is not None:
            return
        self._display_thread = threading.Thread(target=self._display_loop, args=(fps,), daemon=True)
        self._display_thread.start()

    def reset(self) -> None:
        """Return to neutral *immediately*, for programmatic use.

        The keyboard's ``R`` deliberately ramps the target back instead (no dangerous jump);
        this is the blunt version, for a caller that is setting up rather than operating.
        """
        with self._lock:
            self._velocity = [0.0, 0.0]
            self._pos_offset = [0.0, 0.0, 0.0]
            self._rpy_offset = [0.0, 0.0, 0.0]
            self._homing = False
            self._consumed.clear()

    def close(self) -> None:
        self.running = False
        if self._listener is not None and self._listener.is_alive():
            self._listener.stop()

    # -- implementation ----------------------------------------------------

    def _start_listener(self) -> None:
        try:
            from pynput import keyboard
        except ImportError:
            print(
                "[keyboard] pynput is not installed, so no real keys will be read. "
                "The controller still works through press()/release()."
            )
            return

        def on_press(key):
            ch = getattr(key, "char", None)
            if ch:
                self.press(ch.lower())
            return self.running

        def on_release(key):
            ch = getattr(key, "char", None)
            if ch:
                self.release(ch.lower())
            elif key == keyboard.Key.esc:
                self.running = False
                return False
            return self.running

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.daemon = True
        try:
            self._listener.start()
        except Exception as exc:  # a headless box has no display to grab
            print(f"[keyboard] listener could not start ({exc}); use press()/release()")
            self._listener = None

    def _update_velocity(self, keys: frozenset, dt: float) -> None:
        cfg = self.cfg
        for axis, (pos_ch, neg_ch, limit_name) in enumerate(VELOCITY_KEYS):
            limit = getattr(cfg, limit_name)
            pos_held = pos_ch in keys
            neg_held = neg_ch in keys
            with self._lock:
                val = self._velocity[axis]
            if self._homing:
                val = self._decay(val, cfg.vel_return_rate * dt)
            elif pos_held and not neg_held:
                val = min(limit, val + cfg.vel_rate * dt)
            elif neg_held and not pos_held:
                val = max(-limit, val - cfg.vel_rate * dt)
            else:
                # the spring return: this is the behavioural difference from the reference
                # controller, which would leave the velocity where the operator left it
                val = self._decay(val, cfg.vel_return_rate * dt)
            with self._lock:
                self._velocity[axis] = val

    def _region_at(self, z: float):
        """Index of the validated region containing ``z`` (nearest edge outside the range)."""
        if not self.cfg._regions:
            return None
        for index, box in enumerate(self.cfg._regions):
            lo, hi = box["pos_z"]
            if lo - 1e-9 <= z <= hi + 1e-9:
                return index
        return 0 if z < self.cfg._regions[0]["pos_z"][0] else len(self.cfg._regions) - 1

    def _inside_region(self, index, x, y, rpy) -> bool:
        box = self.cfg._regions[index]
        tol = 1e-9
        return (
            box["pos_x"][0] - tol <= x <= box["pos_x"][1] + tol
            and box["pos_y"][0] - tol <= y <= box["pos_y"][1] + tol
            and box["roll"][0] - tol <= rpy[0] <= box["roll"][1] + tol
            and box["pitch"][0] - tol <= rpy[1] <= box["pitch"][1] + tol
            and box["yaw"][0] - tol <= rpy[2] <= box["yaw"][1] + tol
        )

    def _update_position(self, keys: frozenset, dt: float) -> None:
        cfg = self.cfg
        self._region_blocked = False
        for ch, (sign, axis) in POSITION_KEYS.items():
            if ch not in keys or self._homing:
                continue
            with self._lock:
                val = self._pos_offset[axis]
                candidate = val + sign * cfg.pos_rate * dt
                if axis == 2 and self.cfg._regions:
                    current = self._region_at(val)
                    target = self._region_at(candidate)
                    x, y = self._pos_offset[0], self._pos_offset[1]
                    rpy = tuple(self._rpy_offset)
                    if target != current and not self._inside_region(target, x, y, rpy):
                        # Do not jump or snap: stop at the boundary until X/Y/rpy enter the
                        # next region's envelope, then the same key continues through it.
                        edge = self.cfg._regions[current]["pos_z"][1 if sign > 0 else 0]
                        candidate = edge
                        self._region_blocked = True
                    else:
                        lo, hi = self.cfg._regions[target]["pos_z"]
                        candidate = max(lo, min(hi, candidate))
                lo, hi = cfg.pos_limits[axis]
                self._pos_offset[axis] = max(lo, min(hi, candidate))
                if axis in (0, 1) and self.cfg._regions:
                    region = self._region_at(self._pos_offset[2])
                    lo_r, hi_r = self.cfg._regions[region][("pos_x", "pos_y")[axis]]
                    self._pos_offset[axis] = max(lo_r, min(hi_r, self._pos_offset[axis]))
        # stage 4.10: the lower Z bound depends on where the tool is (see `z_floor`), so it is
        # enforced here rather than by the constant box above. Raised at the key rate, not
        # instantly: moving X/Y can make the current Z unsafe, and snapping up would be a step
        # change in the commanded pose -- the same reason R ramps instead of jumping.
        floor, _ = self.z_floor()
        with self._lock:
            if self._pos_offset[2] < floor:
                self._pos_offset[2] = min(self._pos_offset[2] + cfg.pos_rate * dt, floor)

    def z_floor(self) -> tuple[float, str]:
        """Lowest allowed Z offset for the *current* X/Y, and why.

        The table is measured (`build_safe_z_table.py`): each column of the box is walked
        downwards with continuous IK against the real collision geometry, so it answers "what
        can the operator actually reach here", not "what could some far branch hold".
        """
        with self._lock:
            x, y = self._pos_offset[0], self._pos_offset[1]
        return self.cfg.z_floor(float(x), float(y))

    def _update_orientation(self, keys: frozenset) -> None:
        cfg = self.cfg
        step = math.radians(cfg.ori_step_deg)
        for ch, (axis, sign) in ORIENTATION_KEYS.items():
            with self._lock:
                if ch not in keys or ch in self._consumed:
                    continue
                self._consumed.add(ch)
                if self._homing:
                    continue
                lo, hi = (math.radians(v) for v in cfg.ori_limits_deg[axis])
                value = self._rpy_offset[axis] + sign * step
                if self.cfg._regions:
                    region = self._region_at(self._pos_offset[2])
                    lo_r, hi_r = self.cfg._regions[region][("roll", "pitch", "yaw")[axis]]
                    lo, hi = max(lo, lo_r), min(hi, hi_r)
                self._rpy_offset[axis] = max(lo, min(hi, value))

    def _update_home_trigger(self, keys: frozenset) -> None:
        """R starts a walk back to neutral and zeroes the velocity on the spot.

        The velocity goes immediately because a moving chassis is the part that has to stop
        now. The pose target is only *marked* for ramping: snapping it would be a step
        change in the commanded pose, and the requirement is that a reset causes no
        dangerous jump. Any tool key cancels the walk-back.
        """
        with self._lock:
            if HOME_KEY in keys and HOME_KEY not in self._consumed:
                self._consumed.add(HOME_KEY)
                self._homing = True
                self._velocity = [0.0, 0.0]
            if self._homing and (keys & (set(POSITION_KEYS) | set(ORIENTATION_KEYS))):
                self._homing = False

    def _update_home_walk(self, dt: float) -> None:
        """Advance the walk-back at the same rates the keys use, so it is never faster.

        The orientation gets its own rate because its keys are discrete, so there is no
        held-key rate to inherit.
        """
        if not self._homing:
            return
        cfg = self.cfg
        pos_step = cfg.pos_rate * cfg.home_rate_scale * dt
        ori_step = math.radians(cfg.ori_home_rate_deg) * cfg.home_rate_scale * dt
        with self._lock:
            for axis in range(3):
                self._pos_offset[axis] = self._decay(self._pos_offset[axis], pos_step)
                self._rpy_offset[axis] = self._decay(self._rpy_offset[axis], ori_step)

    @staticmethod
    def _decay(val: float, amount: float) -> float:
        """Move ``val`` toward zero by ``amount`` without overshooting."""
        if val > 0.0:
            return max(0.0, val - amount)
        if val < 0.0:
            return min(0.0, val + amount)
        return 0.0

    def _display_loop(self, fps: float) -> None:
        interval = 1.0 / max(fps, 1.0)
        while self.running:
            vx, wz = self.velocity_command
            pos, rpy = self.pose_offset
            lines = [
                "+----------- command -----------+",
                f"| vx  {vx:+.3f} m/s   wz {wz:+.3f} rad/s |",
                f"| pos {pos[0]:+.3f} {pos[1]:+.3f} {pos[2]:+.3f} m    |",
                f"| rpy {math.degrees(rpy[0]):+6.1f} {math.degrees(rpy[1]):+6.1f} {math.degrees(rpy[2]):+6.1f} deg |",
                "+------------------------------+",
            ]
            sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            time.sleep(interval)
