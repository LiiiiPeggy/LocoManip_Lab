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

"""One description of the end-effector workspace, shared by the Isaac task and MuJoCo.

Current Stage 4.15 uses ``STAGE415_DEFAULT_Q`` / ``STAGE415_DEFAULT_TCP_POS``, the
``FULL_BOX_*`` regions, ``FULL_REGION_RATIOS`` and the ``4.15_full`` keyboard profile. The
boxes before the "CURRENT Stage 4.15" section are frozen Stage 4.7-4.14 definitions kept for
archived configs, evaluations and their reproducibility; do not delete them when adding a
new stage, but do not treat them as the current workspace either.

The original Stage 4.7 note:


The Isaac Lab task and the MuJoCo deployment used to carry the six limits twice -- the training
box in ``teleop_env_cfg.py`` and the keyboard clamps in ``keyboard_teleop.py`` -- and the only
thing keeping them equal was a check script. With the box now staged (it grows during training)
that duplication would drift immediately, so both sides import *this* module:

* the env config reads ``STAGE_BOXES`` for the curriculum and ``TARGET_BOX`` as its limit;
* the keyboard controller takes its clamps from ``KEYBOARD_BOX``, which is the verified stage.

Pure Python on purpose: no numpy, no Isaac imports, so the MuJoCo process can use it too. The
import from inside the extension package is done by explicit path -- see ``teleop_env_cfg.py``.

Ranges are offsets from the default TCP pose in ``base_link``, exactly as the command term and
the keyboard already define them. Angles are radians here (the training side's unit) and are
converted where a degree API exists.

Where the asymmetric limits come from
-------------------------------------
``check_workspace_reach.py`` measures, from the default posture and moving 1 cm / 2 deg at a
time, how far the TCP actually goes while *staying continuous* -- which is what a policy that
starts at the default pose can use. Measured (``outputs/stage47/workspace_reach.json``):

    position, default attitude   X -0.05..+0.45+   Y -0.45+..+0.07   Z -0.26..+0.45+   (m)
    position, pitch +45 deg      X -0.24..+0.45+   Y -0.45+..+0.34   Z -0.45+..+0.45+
    attitude, default position   roll -18..+70     pitch -14..+70    yaw -70..+70      (deg)

Two things follow and are *not* smoothed over:

* the negative roll/pitch side is the tight one (about -15 deg at the default position, more
  when the position moves too), so ``TARGET_BOX`` keeps the brief's +-45 deg on the positive
  side and caps the negative side at -30 deg, which the multi-restart IK does reach through
  the arm's other branch;
* everything else reaches the brief's numbers, so the box is the brief's box outside that cap.

The box stays rectangular on purpose -- the operator drives single axes with the keyboard, and
a rectangular box is what lets the same key mean the same thing everywhere. The unreachable
*corners* are documented in section 17 and are what the success-based curriculum handles: the
policy is never asked to hold a corner until it has solved the box it already has.
"""

from __future__ import annotations

import math

POS_AXES = ("pos_x", "pos_y", "pos_z")
RPY_AXES = ("roll", "pitch", "yaw")


def _box(px, py, pz, roll, pitch, yaw):
    return {"pos_x": px, "pos_y": py, "pos_z": pz, "roll": roll, "pitch": pitch, "yaw": yaw}


# The box the policy was trained on up to stage 4.5j. Kept as stage 0 and as the replay
# distribution; do not edit, it is the accuracy reference every expansion is judged against.
OLD_BOX = _box((-0.12, 0.12), (-0.15, 0.15), (-0.12, 0.10), (-0.40, 0.40), (-0.40, 0.40), (-0.50, 0.50))


def _scaled(f):
    return _box(
        (-0.12 * f, 0.12 * f),
        (-0.15 * f, 0.15 * f),
        (-0.12 * f, 0.10 * f),
        (-0.40 * f, 0.40 * f),
        (-0.40 * f, 0.40 * f),
        (-0.50 * f, 0.50 * f),
    )


# The candidate box from the 4.7 brief, applied except where the reach study says otherwise:
# pitch is capped at -30 deg on the negative side (see the module docstring).
TARGET_BOX = _box(
    (-0.30, 0.30),
    (-0.35, 0.35),
    (-0.25, 0.30),
    (-math.radians(45), math.radians(45)),
    (-math.radians(30), math.radians(45)),
    (-math.radians(60), math.radians(60)),
)

STAGE_BOXES = (_scaled(1.0), _scaled(1.5), _scaled(2.0), TARGET_BOX)
STAGE_NAMES = ("stage0_old", "stage1_1.5x", "stage2_2x", "stage3_target")

# Probability that a resample draws from the *old* box instead of the current stage, so the
# accuracy the earlier stages paid for does not decay while the box grows.
REPLAY_RATIO = 0.30

# Fraction of *environments currently on target* (position error under the command term's
# 0.10 m threshold) that lets the curriculum promote. 0.85 rather than 0.75: the statistic is
# the instantaneous one, and demanding 85% of 2048 environments simultaneously on target
# already leaves the box corners unsolved. Minimum time in a stage is enforced separately
# (2000 policy steps), so a stage cannot be skipped by a lucky sample.
PROMOTE_AT = 0.85

# Stage a *new* run starts at. Zero for a fresh curriculum. The 4.7 run was resumed at 1: its
# first 2000 iterations ran at stage 1 with success pinned at 0.775 +- 0.04 against a strict
# instantaneous gate, so the gate was made an exponential moving average and the run restarted
# from its own checkpoint at stage 1 rather than replaying stage 0.
START_STAGE = 1

# What the keyboard may command: the *measured* usable range of the deployed policy, not the
# box it was trained on. `teleop_eval.py --suite workspace` pushes each axis in 0.05 m / 10 deg
# steps and holds 3 s; the numbers below are the furthest offset whose steady-state error stays
# within 50 mm and 5 deg (rounded to the grid, and never beyond the stage-3 box).
#
# Measured on the stage-4.7 policy (`stage47c_ppo/model_2999`, outputs/stage47/e1_new):
#
#     X   -0.10 .. +0.25      Y   -0.35 .. +0.10      Z   -0.20 .. +0.25
#     roll -30 .. +40 deg     pitch -20 .. +40 deg    yaw -60 .. +60 deg
#
# Two of these are *asymmetric on purpose*: the arm reaches 0.25 m forward and only 0.10 m
# back, and it rolls/pitches further one way than the other. The old box (uniform +-0.12 /
# +-0.15 / -0.12..0.10, +-22.9 deg) was symmetric because it was never measured.
KEYBOARD_BOX = {
    "pos_x": (-0.10, 0.25),
    "pos_y": (-0.35, 0.10),
    "pos_z": (-0.20, 0.25),
    "roll": (-math.radians(30), math.radians(40)),
    "pitch": (-math.radians(20), math.radians(40)),
    "yaw": (-math.radians(60), math.radians(60)),
}


# ---------------------------------------------------------------------------------------
# Stage 4.8: a second, larger step
# ---------------------------------------------------------------------------------------
# The 4.7 keyboard box above is the starting point, not the old rectangular box: it is what
# the 4.7 policy was *measured* to hold, so it is the one box in this file that is known to be
# solvable before training starts. Stage 4.8 interpolates from it towards the brief's new
# candidate box, one axis at a time, so a stage never asks for more than it can hold.
#
# The candidate box is *not* assumed reachable. ``check_workspace_reach.py --box 4.8``
# measures each direction and ``TARGET_BOX_48`` below is the capped version of the brief's
# numbers -- see the 4.8 notes in ``docs/plans/teleop_plan.md`` section 18 for the measurement
# each cap comes from.
TARGET48_BRIEF = _box(
    (-0.25, 0.40),
    (-0.50, 0.30),
    (-0.30, 0.40),
    (-math.radians(50), math.radians(60)),
    (-math.radians(35), math.radians(60)),
    (-math.radians(80), math.radians(80)),
)


def _blend_box(a, b, s):
    """Per-axis interpolation, so an axis that cannot grow does not hold the others back."""
    out = {}
    for k in a:
        lo, hi = a[k]
        lo2, hi2 = b[k]
        out[k] = (lo + s * (lo2 - lo), hi + s * (hi2 - hi))
    return out


# Final target: the brief's candidate box, capped where the reach study says the arm cannot
# hold it. Filled in after the measurement; until then it is the brief's box.
TARGET_BOX_48 = _blend_box(TARGET48_BRIEF, TARGET48_BRIEF, 0.0)

# Stage 0 is the verified 4.7 box, stages 1 and 2 are a third and two thirds of the way to the
# final target.
STAGE_BOXES_48 = (
    KEYBOARD_BOX,
    _blend_box(KEYBOARD_BOX, TARGET_BOX_48, 1 / 3),
    _blend_box(KEYBOARD_BOX, TARGET_BOX_48, 2 / 3),
    TARGET_BOX_48,
)
STAGE_NAMES_48 = ("stage0_4.7", "stage1_1/3", "stage2_2/3", "stage3_4.8")

# ---------------------------------------------------------------------------------------
# Stage 4.10: the default pose moves forward, so the command box around it moves with it
# ---------------------------------------------------------------------------------------
# The tool now points along base +X at 0.88 m, which the arm can only do extended: measured
# from the new default the TCP reaches X -0.10..+0.44, Y -0.44..+0.08, Z +-0.44 with the tool
# orientation held. The 4.8 box (X -0.25..+0.40, Y -0.50..+0.15) therefore had 15 cm of
# unreachable volume on the X- side and 7 cm on Y+; the box below is the same box trimmed to
# what the new posture can actually cover. Z keeps its range: with the tool out in front of the
# chassis the lidar is no longer underneath it, which is the point of the forward default.
TARGET_BOX_410 = _box(
    (-0.15, 0.40),
    (-0.40, 0.10),
    (-0.30, 0.40),
    (-math.radians(45), math.radians(45)),
    (-math.radians(30), math.radians(45)),
    (-math.radians(60), math.radians(60)),
)

PROMOTE_AT_48 = 0.80
PROMOTE_WINDOWS_48 = 3

# Stage the 4.8 run starts at: 1, because 4.7 already holds stage 0 (that box is exactly what
# the 4.7 policy was verified against) and replaying it would cost 2000 iterations to prove
# something already measured.
START_STAGE_48 = 3


# What the keyboard may command in 4.8, measured the same way as the 4.7 box above: each
# axis pushed to its steady-state 50 mm / 5 deg limit by `teleop_eval.py --suite workspace`
# on the deployed 4.8 policy (`stage48a_ppo/model_5999`, outputs/stage48/final). The sweep
# runs to the candidate box, not to the keyboard clamps, so a limit here is a measurement
# rather than a restatement of the previous box:
#
#     X   -0.05 .. +0.40      Y   -0.50 .. +0.10      Z   -0.25 .. +0.40
#     roll -30 .. +60 deg     pitch -20 .. +60 deg    yaw -80 .. +80 deg
#
# One axis is *smaller* than the 4.7 box: X- goes from -0.10 to -0.05, because at -0.10 the
# 4.8 policy holds 54 mm / 3.7 deg (+-50 mm is the criterion). The rest grew. That asymmetry
# is the measurement, not a mistake -- see the 4.8 notes in the plan's section 18.
KEYBOARD_BOX_48 = {
    "pos_x": (-0.05, 0.40),
    "pos_y": (-0.50, 0.10),
    "pos_z": (-0.25, 0.40),
    "roll": (-math.radians(30), math.radians(60)),
    "pitch": (-math.radians(20), math.radians(60)),
    "yaw": (-math.radians(80), math.radians(80)),
}

# The candidate box, exposed as an explicitly *unverified* profile: the operator may drive
# into it to see for themselves, and the status line marks the区域 beyond the measured box.
KEYBOARD_EXPLORE_BOX = dict(TARGET48_BRIEF)

# Stage 4.9: the same measurement with the collision model finally complete (`model_5000`,
# outputs/stage49/final). Everything is unchanged except the one direction the lidar occupies:
#
#     X   -0.10 .. +0.40      Y   -0.50 .. +0.15      Z   -0.05 .. +0.40
#     roll -30 .. +60 deg     pitch -20 .. +60 deg    yaw -80 .. +80 deg
#
# Z- fell from -0.25 to -0.05 because the old range was never reachable: at Z-0.20 the tool is
# inside the lidar's volume (measured: the tool mesh 27 mm in at Z-0.25, 44 mm at the box
# corners), and the 4.8 policy only got there by passing through it. This is not a policy
# regression hidden behind a clamp -- see the plan's section 19.
KEYBOARD_BOX_49 = {
    "pos_x": (-0.10, 0.40),
    "pos_y": (-0.50, 0.15),
    "pos_z": (-0.05, 0.40),
    "roll": (-math.radians(30), math.radians(60)),
    "pitch": (-math.radians(20), math.radians(60)),
    "yaw": (-math.radians(80), math.radians(80)),
}

# Stage 4.10: the tool now starts pointing forward at 0.88 m, out in front of the lidar. The
# Z floor is no longer one number -- `safe_z_table.json` gives the measured floor per (x, y)
# column (92% of columns can go below the old -0.05; the far columns reach -0.26 and beyond).
# The box below is therefore the *outer* envelope; the table does the safety clamping.
KEYBOARD_BOX_410 = {
    "pos_x": (-0.15, 0.40),
    "pos_y": (-0.40, 0.10),
    "pos_z": (-0.40, 0.40),
    "roll": (-math.radians(30), math.radians(60)),
    "pitch": (-math.radians(20), math.radians(60)),
    "yaw": (-math.radians(80), math.radians(80)),
}

KEYBOARD_PROFILES = {
    "4.7": KEYBOARD_BOX,
    "4.8": KEYBOARD_BOX_48,
    "4.8_explore": KEYBOARD_EXPLORE_BOX,
    "4.9": KEYBOARD_BOX_49,
    "4.10": KEYBOARD_BOX_410,
}
DEFAULT_KEYBOARD_PROFILE = "4.10"


# ---------------------------------------------------------------------------------------
# Stage 4.14: vertical extension to TCP +0.80 m
# ---------------------------------------------------------------------------------------
# `TARGET_BOX_410` stops at pos_z +0.40. `scripts/ranger_cr10/check_high_reach_080.py`
# measured (2026-11-23) that a continuous IK path from the default posture reaches
# pos_z +0.89 with the default X/Y and tool attitude, so +0.80 is inside the kinematic
# range. What binds is not reach but the arm's own fold and the attitude:
#
#   * at +0.80 with the default X/Y, |yaw| <= 15 deg and pitch <= 0 are the only attitude
#     range that is both continuously reachable and clear of `Link3 <-> Link5` contact;
#   * the outboard X/Y corners are out of reach (a +-0.15/+0.10 x -0.40/-0.10 rectangle
#     reaches 199/200 uniform targets, the one failure at x=+0.095, y=-0.399);
#   * every reachable target in the band keeps >= 7.3 mm of convex-hull clearance, and the
#     near pair's fine-mesh clearance is 20.9 mm at +0.80 (the hull is conservative there).
#
# The box below is therefore the *measured* high band, not the full 4.10 X/Y footprint.
# It starts at the old ceiling +0.40 so the new distribution is exactly the extension; the
# original 4.10 box stays in the mixture through `replay_ranges` at the unchanged 0.30
# share, which is what keeps the lower workspace from being forgotten.
HIGH_BOX_410 = _box(
    (-0.15, 0.10),
    (-0.40, -0.10),
    (0.40, 0.80),
    (-math.radians(45), math.radians(45)),
    (-math.radians(30), 0.0),
    (-math.radians(15), math.radians(15)),
)
# One stage: the high run is a mixture (high band + 0.30 replay of the 4.10 box), not a
# curriculum, because the two boxes are neighbours rather than nested.
HIGH_BOX_410_STAGE_BOXES = (HIGH_BOX_410,)
HIGH_BOX_410_STAGE_NAMES = ("stage0_high",)
START_STAGE_HIGH = 0
REPLAY_RATIO_HIGH = REPLAY_RATIO


# ---------------------------------------------------------------------------------------
# Stage 4.14b: the operator-selected new initial pose
# ---------------------------------------------------------------------------------------
# Measured in `outputs/stage414_high/initial_pose_xminus020_zplus100_preview/`: the TCP moves
# 0.20 m back in base X and 0.10 m up, Y and the tool attitude unchanged. The same q and TCP
# are used by the high experiment only; the 4.10 baseline, `model_9999` and the deployment
# defaults keep their original pose.
NEW_DEFAULT_Q = (0.554909, 0.814325, -2.553816, -1.402567, -1.016091, 0.000153)
NEW_DEFAULT_TCP_POS = (0.6998, -0.0999, 0.4727)

# The original 4.10 workspace expressed as *absolute* targets then re-expressed as offsets
# from the new default, so the replay draw keeps the same points in space:
#   x: 0.8998 + (-0.15, 0.40) - 0.6998 = ( 0.05, 0.60)
#   y: -0.0999 + (-0.40, 0.10) + 0.0999 = (-0.40, 0.10)
#   z: 0.3727 + (-0.30, 0.40) - 0.4727 = (-0.40, 0.30)
# Angles are relative to the same default orientation, which did not change.
REPLAY_BOX_NEW = _box(
    (0.05, 0.60),
    (-0.40, 0.10),
    (-0.40, 0.30),
    (-math.radians(45), math.radians(45)),
    (-math.radians(30), math.radians(45)),
    (-math.radians(60), math.radians(60)),
)


# ---------------------------------------------------------------------------------------
# Stage 4.14d: the +0.60 m high band with a measured Pitch range
# ---------------------------------------------------------------------------------------
# Height ceiling lowered from +0.80 m to +0.60 m after the +0.80 m continuous path was shown
# to fold Link3 into Link5. This box is the measured region of the candidate grid/representative
# checks (`outputs/stage414_high/high060_pitch30/`): all sampled targets and path midpoints keep
# >=15 mm on the fine mesh, with Pitch +30 deg available for the D455 downward view.
# The yaw lower bound is the measured limit at the Pitch +30 deg corner: -15 deg drops the path
# midpoint to 4.1 mm, so it is excluded until a dedicated path search covers it.
HIGH_BOX_060 = _box(
    (0.00, 0.20),
    (-0.30, -0.10),
    (0.40, 0.60),
    (-math.radians(30), math.radians(30)),
    (-math.radians(30), math.radians(30)),
    (-math.radians(5), math.radians(15)),
)
HIGH_BOX_060_STAGE_BOXES = (HIGH_BOX_060,)
HIGH_BOX_060_STAGE_NAMES = ("stage0_high060",)

# Keyboard clamps for the preview of the high policy: the same box the policy was trained
# on, so the operator cannot drive it beyond the measured region by accident.
KEYBOARD_PROFILES["4.14_high"] = HIGH_BOX_060
START_STAGE_060 = 0
REPLAY_RATIO_060 = REPLAY_RATIO

# The replay draw keeps the original 4.10 *absolute positions*: the position offsets below
# are TARGET_BOX_410 re-expressed about the new default. The orientation range is narrowed to
# the measured reachable subset of the old orientations: with the full 4.10 rpy the continuous
# reach from the new pose is 77.5% (120 samples), while roll +-30, pitch -20..+30 and
# yaw +-30 give 96.7% over the same full position box (narrowed positions do not improve it:
# 95%). The remaining ~3% are extreme corner combinations; the rule is recorded here rather
# than claiming the whole old box is reachable.
REPLAY_BOX_060 = _box(
    (0.05, 0.60),
    (-0.40, 0.10),
    (-0.40, 0.30),
    (-math.radians(30), math.radians(30)),
    (-math.radians(20), math.radians(30)),
    (-math.radians(30), math.radians(30)),
)


# ---------------------------------------------------------------------------------------
# CURRENT STAGE 4.15: the closest-to-center safe default and the full workspace.
# Everything above this header is historical (Stage 4.7-4.14), retained for archived
# configs and evaluation scripts.
# ---------------------------------------------------------------------------------------
# Y = 0 is kinematically infeasible with the required tool attitude: the continuous IK hits
# the q1 upper limit (0.94) and still misses by 0.20 m; even a global solve leaves 3.4 cm.
# The q1 limit is the binding constraint, not the arm's reach. -0.045 is the kinematic edge
# (continuous solution at 1.1 mm residual, 0.000 rad slack); -0.05 reaches with 0.013 rad
# slack. We take -0.065 (0.126 rad slack, 24.8 mm fine clearance at the pose and along the
# lateral move), 3.5 cm more centred than the Stage 4.14 -0.0999 pose.
STAGE415_DEFAULT_Q = (0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329)
STAGE415_DEFAULT_TCP_POS = (0.6998, -0.065, 0.4727)

# Full workspace, offsets from the Stage 4.15 default. The low/mid X/Y/Z ranges *contain*
# the original 4.10 *absolute* targets (old default + TARGET_BOX_410 re-expressed about the
# new default gives X 0.05..0.60); the extra X 0.00..0.05 slice is added so the default
# target (0,0,0) and its vicinity are inside the sampled region. The attitude subset is the
# measured reachable one (roll +-30, pitch -20..+30, yaw +-30). The high region keeps the Stage 4.14 absolute high targets (Y -0.40..-0.20 in
# the old frame -> -0.335..-0.135 about this default). The transition band fills the
# +0.20..+0.40 gap. The ratios are the requested 20/30/20/30; the boxes are validated by
# continuous IK + fine-mesh sampling, not merged into an outer rectangle.
FULL_BOX_LOW = _box(
    (0.00, 0.60), (-0.435, 0.065), (-0.40, -0.20),
    (-math.radians(30), math.radians(30)),
    (-math.radians(20), math.radians(30)),
    (-math.radians(30), math.radians(30)),
)
FULL_BOX_MID = _box(
    (0.00, 0.60), (-0.435, 0.065), (-0.20, 0.20),
    (-math.radians(30), math.radians(30)),
    (-math.radians(20), math.radians(30)),
    (-math.radians(30), math.radians(30)),
)
FULL_BOX_TRANSITION = _box(
    (0.00, 0.40), (-0.35, 0.00), (0.20, 0.40),
    (-math.radians(30), math.radians(30)),
    (-math.radians(30), math.radians(30)),
    (-math.radians(15), math.radians(15)),
)
FULL_BOX_HIGH = _box(
    (0.00, 0.20), (-0.335, -0.135), (0.40, 0.60),
    (-math.radians(30), math.radians(30)),
    (-math.radians(30), math.radians(30)),
    (-math.radians(5), math.radians(15)),
)
FULL_REGIONS = (FULL_BOX_LOW, FULL_BOX_MID, FULL_BOX_TRANSITION, FULL_BOX_HIGH)
FULL_REGION_NAMES = ("low", "mid", "transition", "high")
FULL_REGION_RATIOS = (0.20, 0.30, 0.20, 0.30)
# Bounding box for logging/keyboard only; the sampler uses the four regions, never this box.
FULL_BOUNDS = _box(
    (0.00, 0.60), (-0.435, 0.065), (-0.40, 0.60),
    (-math.radians(30), math.radians(30)),
    (-math.radians(30), math.radians(30)),
    (-math.radians(30), math.radians(30)),
)
FULL_STAGE_BOXES = (FULL_BOUNDS,)
FULL_STAGE_NAMES = ("stage0_full",)
START_STAGE_FULL = 0
KEYBOARD_PROFILES["4.15_full"] = FULL_BOUNDS


def keyboard_box(profile: str | None = None):
    """The clamp box for one keyboard profile, defaulting to the deployed one."""
    name = profile or DEFAULT_KEYBOARD_PROFILE
    if name not in KEYBOARD_PROFILES:
        raise KeyError(f"unknown keyboard profile {name!r}; choose from {sorted(KEYBOARD_PROFILES)}")
    return KEYBOARD_PROFILES[name]


def as_ranges_kwargs(box):
    """``**kwargs`` for a ``Ranges`` configclass."""
    return {k: tuple(v) for k, v in box.items()}


def degrees(box):
    """The same box with the three angles in degrees, for the keyboard controller."""
    out = dict(box)
    for axis in RPY_AXES:
        out[axis] = (math.degrees(box[axis][0]), math.degrees(box[axis][1]))
    return out
