# Frozen archive — PROGRESS.md before the 2026-11-29 cleanup

This is the verbatim pre-cleanup PROGRESS.md, kept as historical evidence. The current
state snapshot is [PROGRESS.md](../../PROGRESS.md); engineering history and rationale are in
[PROCESS.md](../../PROCESS.md) and [teleop_plan.md](teleop_plan.md).

---

# PROGRESS.md — Current Project State

A snapshot, not a log. Delete what is no longer true; do not append history here (that is
PROCESS.md). Do not record unverified conclusions.

**Last verified: 2026-11-08 for the independent SIMPLECOLL B reward, frozen-policy rollout and budgeted short PPO fine-tune; earlier claims retain the date of their own stage.**
Every claim below was produced by re-running the command on this machine, unless marked otherwise.

## Current objective

Two WBC policies on the wheeled **RangerBox-CR10** (AgileX Ranger 4WS/4WD + Dobot CR10 + AG95),
kept on separate branches so they never share a task id, experiment name or log directory:

- `rangercr10-world` — an end-effector target frozen in the *world*; the policy decides `(vx, wz)`
  itself. Stages 0-4 done and accepted (below); stages 5-6 (MuJoCo, real-robot alignment) not started.
- `rangercr10-teleop` — a *body-relative* end-effector target plus a human velocity command, the
  GO2-PIPER teleoperation shape. **Trained, accepted and now deployed in MuJoCo** (stages 4.1-4.6
  below); 4.6 (sim-to-sim) runs the 4.5j policy with the 4.5k filter, keyboard included.

GO2-PIPER remains the reference implementation and its policy is still staged for MuJoCo (below).

## Verified working

### Runtime environment

Confirmed by direct inspection on 2026-09-21, conda env `env_isaaclab5`:

| component | version | notes |
|---|---|---|
| `rsl-rl-lib` | 5.0.1 | README requires ≥ 5.0.1 |
| `isaaclab` | 0.54.4 | editable → `/home/ubuntu/locomani/IsaacLab5/source/isaaclab` |
| `isaaclab_rl` | 0.5.2 | editable → `/home/ubuntu/locomani/IsaacLab5/source/isaaclab_rl` |
| `isaacsim` | 5.1.0.0 | pip-installed |

- Isaac Sim starts headless and `import LeggedManip_Lab.tasks` executes cleanly → the extension is
  installed and registered.
- The conda env `isaaclab` has `rsl-rl-lib 2.3.1` → **incompatible**, do not use.

### Training runs end to end

`python scripts/rsl_rl/train.py --task GO2-PIPER-WBC --num_envs <N> --headless --max_iterations <M>`
completed on all six configurations. Each run wrote its final checkpoint (`model_{M-1}.pt`) beside
`model_0.pt`, plus 46 TensorBoard scalars — i.e. no run was silently swallowed (see AGENTS.md).

| num_envs | max_iterations | fps (last iter) | s / iteration |
|---------:|---------------:|----------------:|--------------:|
|       64 |              3 |           2 136 |          0.72 |
|    1 024 |             30 |          23 188 |          1.06 |
|    4 096 |             20 |          71 372 |          1.38 |
|    8 192 |             15 |         119 888 |          1.64 |
|   16 384 |             15 |         162 057 |          2.43 |
|   32 768 |             10 |         194 147 |          4.05 |

`s / iteration` = `num_envs × 24 / fps` (one iteration is 24 steps per env, collection + learning).
Hardware: 1× RTX A6000 (48 GB); peak training footprint ≈ 17.6 GB at 32 768 envs.

Evidence: `logs/rsl_rl/go2_piper_wbc/2026-09-21_*/` (tfevents, `model_*.pt`, `params/`, `git/`);
launcher dirs in `outputs/2026-09-21/*/.hydra/`. All six runs record the same seed (`42`) and
experiment name (`go2_piper_wbc`).

### `scripts/list_envs.py` filter fix — verified

The working-tree change replaces the `spec.entry_point` check with
`spec.kwargs["env_cfg_entry_point"]`. Measured over one live registry: old filter → **0** rows,
new filter → **28** rows at the time (7 platforms × Flat/WBC × normal/`-Play`); **32** now that
rangercr10 is registered (8 platforms).

**Status: committed on branch `rangercr10-world`.**

### First WBC policy trained, exported and staged for MuJoCo (2026-09-22)

`python scripts/rsl_rl/train.py --task GO2-PIPER-WBC --num_envs 8192 --headless --max_iterations 2500`
completed in **3 825.74 s (63.8 min)** = 8192 × 24 × 2500 = **4.92e8 env steps**, run directory
`logs/rsl_rl/go2_piper_wbc/2026-09-21_22-40-10/` (`model_{0,1000,2000,2499}.pt`, tfevents, `params/`).

| iteration | mean reward | episode length | ee position error | ee orientation error | base_contact |
|---|---|---|---|---|---|
| 0 | −1.39 | 22 | 0.477 | 0.830 | 0.031 |
| 250 | 80.81 | 996 | 0.485 | 0.128 | 0.017 |
| 1000 | 150.19 | 1000 | 0.101 | 0.136 | 0.005 |
| 2499 | 157.52 | 1000 | **0.065** | **0.095** | **0.0017** |

End-effector position error 0.477 → 0.065 m and orientation error 0.830 → 0.095: WBC tracking works
under the mixed-frame command. Episode length saturates at the 1000-step cap by iteration ~250 and
`base_contact` falls to 0.0017, so the robot is not falling. Learning flattens but does not stop —
`Mean action std` is still 0.45 at iteration 2 499, and the config default is 10 000 iterations, so
this run covers roughly a quarter of the schedule.

Artifacts (each verified by loading/playing it back, not by exit code):

- `logs/…/exported/policy.pt` and `policy.onnx`.
- `logs/…/videos/play/rl-video-step-0.mp4` — 50 envs, 500 steps, 1280×720 @50fps, 10 s
  (`play.py --task GO2-PIPER-WBC-Play --headless --video --video_length 500`).
- **`mujoco/deploy/policy/go2_piper/wbc/policy.pt` now holds this trained policy.** The shipped
  pretrained weights are kept next to it as `policy_pretrained.pt` (md5
  `63a9ca42e1aaf4d30d392f38c14a42e3`); roll back with
  `cp policy_pretrained.pt policy.pt`. Both files load with the same `(1, 210) → (1, 18)` signature,
  which is the observation the MuJoCo deploy script assembles.

## Open problems

1. The MuJoCo deployment path is still **untested end to end**. The policy file is in place and its
   I/O signature matches, but `go2_piper.py` has not yet been run against it.
2. `agx` (the real-robot ROS interface, a submodule) has an **uncommitted pointer move**
   (`28beddb` → `505ae3c`) in the working tree. Left alone deliberately: it is the user's own
   change, not this branch's. The training logs record the parent repo's diff, not the
   submodule's, so a run cannot be reproduced from its recorded git state alone.
3. `pre-commit` and `ruff` are not installed in `env_isaaclab5`, so the hooks in
   `.pre-commit-config.yaml` could not be run here; commits were checked by hand (trailing
   whitespace, final newline, the 5000 KB `check-added-large-files` limit) instead.

## Next steps

1. Run `python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper.py config_wbc.yaml` to close the loop
   on the trained policy.
2. Decide whether to continue to the config's 10 000 iterations
   (`--resume --load_run 2026-09-21_22-40-10`, ≈1.5 h more at 8192 envs): reward and tracking error
   were still improving slowly at iteration 2 500.
3. Compare the trained policy against `policy_pretrained.pt` under the same `config_wbc.yaml`.
4. Decide the fate of the six gitignored `*_base.usd` assets (see PROCESS.md §3).
5. **Continue `rangercr10-teleop`**: 4.6 MuJoCo deployment is done (below). The open items are
   the policy levers named in 4.5j -- reward-side (orientation weight / position kernel width),
   a wider `EE_OFFSET_RANGES` with retraining -- and the real-robot alignment stage after them.
6. **`rangercr10-teleop`**: the plan is `docs/plans/teleop_plan.md`. Stages 4.1 (environment +
   six-check acceptance), 4.2 (training, 2048 envs x 1000 iterations in 105 min), 4.3 (three-mode
   acceptance) and 4.4 (decoupled-baseline control group) are done; 4.5 keyboard teleoperation
   (`WASDQE` + `IJKLUO123456`) is done and verified (see the bug below). 4.6 MuJoCo deployment is
   done (entry below).
   Run `logs/rsl_rl/ranger_cr10_teleop/2026-10-12_20-14-23/`; EE position error 0.189 -> 0.081 m,
   orientation 0.649 -> 0.096 rad, linear velocity error 0.855 -> 0.074 m/s, no falls.
   Acceptance: chassis-only success 100% with the body-relative target unchanged to 0.0 while the
   chassis drove 0.6 m; arm-only leaves the chassis at 0.0038 m/s; both-together succeeds 78.9%.
   **The decoupled control group is a tie**, reported as such: with a body-relative target the
   chassis cannot help the arm's task, so there is nothing for the joint policy to trade -- see
   teleop_plan.md section 4.3.
   **Stage 4.5b (2026-10-14)**: the policy tracks commanded tool attitude almost not at all
   (a 0.2 rad yaw command produces 0.013 rad of motion and essentially no joint movement).
   IK on the URDF chain, with the simulator's joint limits and twelve restarts, shows every
   commanded attitude **is** reachable -- 34/34 single-axis targets, 6/8 box corners, most
   needing only 0.03-0.43 rad of joint travel -- and so is the tool-axis alternative, so the
   definition is not the problem. The observation carries the command bit-for-bit, commands
   resample at the configured 4-8 s, and reward and command share their frame transform.
   **Verdict: case B (reachable, verification correct) -- a learning problem, not geometry.**
   **Stage 4.5c (2026-10-16)**: the fault is the actor, and three of the four candidates are
   ruled out by measurement. An IK-oracle test shows the reward strictly prefers the IK
   solution (+0.19 to +0.79 per step), driving the IK solution through the ordinary action
   interface reaches 13/13 targets, and the policy *does* respond to attitude commands with
   the right joints -- but ~40 degrees off in direction and only 27-84% of the required
   magnitude. A 200-iteration resume improved the distribution-average error by 8.6% while
   moving the local response by <=2%, so "train longer" is not supported either. **No task
   configuration was changed** (`git diff --name-only` touches only docs/ and new scripts).
   See teleop_plan.md section 6. The earlier claim that the reward implied a 0.477 rad
   attitude error was my own cross-run mix-up -- the two error measures agree to 0.998.
   **Stage 4.5d (2026-10-22)** rebuilt the IK reference as a continuous local solve (FK
   residuals 1e-6, no branch jumps) and re-measured over six configurations: the actor's
   joint-space response has a **median 40.9 deg direction error with std 3.9 deg**, constant
   across command magnitude, axis and configuration, and a gain of 0.397 (0.80 for roll,
   0.38 for pitch/yaw). Task-space interventions settle that **aim, not gain, is the
   defect** -- scaling the response up makes the residual worse (12.6 -> 15.9 deg). Three
   explanations are rejected by measurement: arm_deviation (L1 and L2 optima differ by
   1.2 deg), the axis convention (actor is 40 deg from chassis-axis IK, 126 deg from
   tool-axis), and command distribution (test targets sit in the *easy* 5% tail). An offline
   supervised fit of the same map with the same inputs and architecture is **1.94x closer**
   than the PPO actor (0.129 vs 0.249 rad/joint), so the next change is **auxiliary supervised
   IK guidance**, not reward reweighting, not longer training, and not a wider network.
   **Stage 4.5e (2026-10-23)** ran that as three controlled 200-iteration runs. The IK teacher
   is excellent on held-out episodes (0.0046 rad joint MAE, 1.9 deg, 3 mm/0.31 deg task space)
   and its labels are continuous (0.0000 rad) and executable (6/6 through the action
   interface); supervised pre-training of the actor reaches 0.0054 rad / 0.5 deg offline. But
   **the improvement does not transfer to task space**: the residual in the FK intervention test
   is 12.9/9.3/9.1 deg for A, 12.9/10.6/9.1 for B and 14.2/10.5/8.7 for C, and the closed-loop
   attitude error under a 0.15 rad command is unchanged (0.1449/0.1428/0.1400). Joint-space gain
   moved 0.428 -> 0.773 (B) and direction 39.2 -> 30.4 deg, which is not enough because the
   residual is set by the direction. **B also regresses the chassis and position tasks** (mode A
   success 99.2% -> 61.3%, velocity error 3x) -- most likely because only the actor was
   pre-trained and the critic was left stale; **C does not regress** and lifts mode B success
   from 83% to 100%. Answer to the stage's question: IK supervision did **not** make the policy
   an accurate attitude tracker. Next: re-fit the critic with B, and move C's auxiliary term
   into task space. Two honest regressions are recorded there too: position accuracy
   was traded for orientation after iteration 300, and the arm-only success rate is the lowest of
   the three modes at 83%.
   **Keyboard + demo (2026-10-25)**: `KeyboardTeleopController` had a real bug -- its attitude
   limits were written as magnitudes `((22.9, 22.9), ...)` but read as `(low, high)`, so `lo == hi`
   and the *first* press of any attitude key snapped to +22.9 deg, minus keys included. The
   position limits were always signed, which is why the original 22/22 check passed: it tested the
   position clamp and never the attitude step size or the negative side. Fixed to signed pairs and
   covered by six new checks (33/33 now). Only the keyboard path was affected -- the evaluation
   and diagnostic scripts write command tensors directly, so stages 4.5b-4.5e are untouched, and
   MuJoCo (4.6) has never run. `scripts/ranger_cr10/demo_teleop.py` records a scripted demo
   through the real keyboard path with a following camera and a command/error HUD; on the main
   policy a 15 deg pitch command still leaves 11.2 deg of residual (roll 12.4, yaw 14.9 at 20 deg)
   while position and chassis tracking are fine, which is section 8's conclusion seen end to end.
   **Stage 4.5f (2026-10-25)** asked why an actor that fits the IK map to 0.0054 rad offline does
   not track attitude closed-loop, and answered it without any new training.
   **B0 -- the supervised actor that never saw a PPO gradient -- is not better than A, B1 or C**
   (6.3/6.4/6.3/6.5 deg steady state; 9-10 deg on +-0.2 rad commands), and the *distilled teacher
   itself* is just as bad (6.1 deg) while online local IK reaches 0.7 deg. Handing control over
   from a converged state (0.4 deg) makes B0 and the teacher walk to 10-12 deg within 0.5 s; IK
   stays. So the failure is neither PPO nor the executor: **the learned map's fixed point is not
   the commanded attitude**. Mechanism: the map's output moves only 16% as much as the observed
   joint state does (feedforward table, almost no feedback), so nothing pulls the loop back; the
   online states are *not* out of distribution (nearest-neighbour 5.60 vs 6.60 for held-out test
   samples), so "data drift" is ruled out. PPO's erosion is gradual (0.0054 -> 0.0057 after one
   iteration, 0.0282 after 200), and the old critic/Adam state carried into B is a measurable
   mismatch (first `Loss/value` 15.6 vs 2.85 for C) but not the cause. A task-space FK auxiliary
   loss has nothing to win: joint MSE already leaves 0.3 deg / 3 mm of task-space error. The
   supervision set's real gap is elsewhere: 35.8% of candidates fail the local IK walk, and they
   are systematically the large-attitude, near-limit targets (retention 98.4% at 0-5 deg vs 40.8%
   at 30-60 deg), half of which a global solver does find. Next stage (4.5g) is data, not PPO:
   recover that corner, add IK-driver (DAgger) rollouts that visit the states the loop actually
   settles in, and accept on the handover test rather than on offline MAE.
   **Stage 4.5g (2026-10-26)** went after the fix and found the evaluation was the reason the
   paradox had survived. The actor's *first* handed-over step is already wrong: at one state and
   one target, online IK commands a pose whose FK is 0.0 deg off while the actor's is 9.2-12.1,
   and `FK(q_des)` predicts the settled error to within 1.4 deg -- so it is neither execution nor
   smoothing, and there is no bug in the labels, the observation (bit-for-bit command match), the
   history (refreshing it changes nothing) or the IK branch.
   The offline numbers that contradicted this were measured on **the same commands as training**:
   every episode is started with `env.reset(seed=...)`, so the command stream repeats and the
   held-out commands sit 0.00 deg (median) from the training ones. Changing only the command at a
   real state leaves the actor's target attitude wrong by ~100% of the change (3.1/6.1/12.2 deg
   for 0.05/0.10/0.20 rad), i.e. the command channel has ~3% gain.
   Six interventions were run and **none moves the closed loop**: IK-driven near-target data
   (10.0 deg), DAgger on the actor's own states, decorrelated postures, 2766 samples at ~2700
   *new* commands (10.0), near-solution postures at new commands (10.1), and a residual
   parameterisation whose target is zero at the solution (9.3). All of them improved their own
   offline metric first. Root cause of *why* the command is ignored at the states that matter is
   **not established**; data-volume, state coverage, command coverage, parameterisation,
   initialisation, observation completeness, the executor and IK multi-solution are all excluded.
   Recommendation: fix the evaluation (split by command), and stop trying to learn the command
   map from data -- put an analytic IK layer behind the actor or change the formulation.
   **Stage 4.5h (2026-10-27)** found the mechanism. A command-disjoint split of the supervision
   (20% of the 312 command groups held out entirely) shows the actor is *not* merely memorising:
   on unseen commands it is as accurate as on seen ones at supervision states (0.2 deg). The
   failure is a shortcut: in every rollout the arm is already where its command put it, so the
   joint state alone predicts the label and the command channel is never used. Evidence: the same
   architecture trained from scratch on **112 samples** (16 commands x 8 *randomised* postures)
   reaches **1.0 deg** on new commands at exactly-on-target states, while the real actor is
   **18.0 deg** there -- 112 decorrelated samples beat 3142 correlated ones. Encodings are not
   the issue (canonical quaternion 1.3 deg, rotation vector 1.5 deg).
   Training on decorrelated samples does open the channel -- the first handover step improves from
   9.4-12.1 deg to 1.7-6.3 deg (from scratch) or 2.5-10.0 deg (from B0) -- but both variants lose
   real-state coverage and settle worse (28-47 deg, and 5.3-23.8 deg with the original test set
   degrading to 0.10 rad). 4.5g's blend diluted the decorrelated data too far to matter (6.4->5.8
   deg). The working ratio is between those two and has not been found yet; no closed-loop fix
   was delivered this stage, but the mechanism and the direction are now established.
   **Stage 4.5i (2026-10-29) fixed it, and the root cause was upstream of the policy.** The
   command sampler `UniformTCPBodyPoseCommand._resample_command` drew all three position offsets
   (and all three Euler angles) from one tensor through `Tensor.uniform_`, which fills in place
   and returns the same tensor: every command the task ever trained on satisfied
   `offset_x == offset_y == offset_z` and `roll == pitch == yaw` -- a 2-D line in the 6-D box
   (verified on all 3142 old commands, max deviation 1e-7). The keyboard emits exactly the
   off-line commands, which is why "I" moved the tool ~4 mm instead of 90 mm. Fixed with
   per-axis sampling; `check_teleop_env.py` section D2 now asserts independence (4096 commands,
   |corr| <= 0.019, 0% duplicates). Supervision was re-collected with the fixed sampler
   (`logs/ik_teacher_box`: 4105 samples, 414 commands, labels FK-verified to 0.81 mm / 0.011 deg),
   then trained as a mixture of real rollouts and decorrelated postures at 2:1 and 1:1
   (command-disjoint 248/82/84 split; 20000 optimiser updates each, identical batch/lr/val/early-stop).
   Result: unseen-command FK attitude 20.2 deg -> **0.69 / 0.61 deg** (validation),
   **0.73 / 0.67 deg** (test), 0.75 / 0.66 deg on fresh-command on-target probes, command
   sensitivity (droll 0.1/0.2) 21.3/23.4 -> **0.4/0.7 deg**. Closed loop (18 commands, 8 of them
   never supervised): C1 first step 14.3 (B0) / 9.8 (b0dec) -> **0.5 / 0.4 deg**, 2.5 s
   12.5 (B0) / 16.3 (b0dec) -> **0.5-0.7 deg**, position 76-115 -> **10 mm**, jitter 0.21 -> 0.02 deg --
   equal to the online-IK reference (0.6 deg / 9 mm). Three-mode regression: mode A EE position
   0.0919 -> **0.0091 m**, mode C 0.0814 -> **0.0238 m**, attitude residual at 0.2 rad
   0.204 -> **0.012 rad**. **Cost: the chassis got worse** (mode A linear-velocity error
   0.0114 -> 0.0550, mode B chassis creep 0.0019 -> 0.039 m/s), because supervised training only
   anchors `[vx, wz]` to B0 on real states. Neither run reached a plateau within the 20000-update
   budget (last-10000 gain 18-20%), so "converged" is not claimed. Next: the PPO fine-tune in
   plan 13.6 (small arm exploration std, IK supervision mixed into the PPO loss, closed-loop
   regression every 250 iterations); MuJoCo (4.6) stays blocked until that restores chassis
   tracking.
   **Stage 4.5j (2026-10-30) ran standard PPO on top of it for 6000 iterations.** The actor was
   initialised from `actor_mix11_best.pt`, the critic re-initialised, the optimizer state emptied,
   and the action std set to the per-dimension values standard PPO itself had converged to
   (0.079-0.157) rather than the config default 1.0 (0.25 rad of joint noise, 20x the arm map's
   precision). No IK teacher, no auxiliary loss, no new module: the default agent config only.
   Training was healthy -- reward 17 -> 187, value loss 59 -> 0.36, success 0.86, 9.26 h at
   2048 envs -- and by iteration 4000 it had matched the original 1000-iteration run's final
   training metrics. Closed loop (10 commands, same protocol as 4.5i): chassis yaw tracking
   **54% -> 97%** (wz 0.081 -> 0.146 of a 0.15 command) and steady-state chassis drift
   **0.0392 -> 0.0015 m/s**, while EE attitude went 0.55 -> **1.20 deg** and position 10 -> **24 mm**.
   Three modes at 64 envs put `model_5999` between mix11 and `model_1198` on every metric and
   clearly on the right side of each: mode B' attitude 0.0268 rad (mix11 0.0157, 1198 0.1443),
   mode C position 0.0476 m (0.0236 / 0.0814), mode A EE position 0.0365 m (0.0091 / 0.0919),
   success 100% in A/B/C.
   The key measurement is *when* the precision was lost: **one PPO update** moved the
   deterministic EE error from 0.59 deg to 8.02 deg (action means shifted 0.52-0.94 units,
   KL(init||new) median 123 against a target of 0.01), and 6000 iterations only clawed it back
   to 3.44 deg -- the adaptive controller dropped the learning rate to its 1e-5 floor inside
   that first iteration, after the damage. Offline one-step error and closed-loop steady-state
   error are not the same quantity: the 3.44 deg probe is a single-step target error, the
   closed loop rejects it down to 1.2 deg.
   Verdict: **situation B of the 4.5j brief** -- chassis recovered, EE accuracy partly lost.
   The single-factor follow-up was then **executed** (plan 14.9): arm exploration std
   0.12 -> 0.03, initial lr 5e-4 -> 1e-4, 1500 iterations, everything else -- algorithm,
   network, reward, observations, action interface -- unchanged. It held the **one-step** map
   (2.26 deg vs the main run's 3.44 deg, position 25 vs 51 mm) and the best training success
   (0.866), but its **closed loop was worse** (2.1 deg / 36 mm against 1.2 deg / 24 mm) and its
   chassis yaw recovered to only 55% (main run 97%). So neither direction reaches the target
   set at once, and `model_5999` stays the best 8-D policy. MuJoCo (4.6) then ran on that
   checkpoint (entry below); the next lever remains the reward (orientation weight, position
   kernel width), not more training or a new module.
   **Stage 4.5k (2026-10-30) measured the static drift and added an optional deadband.** On the
   4.5j policy, with the external chassis command exactly zero and the arm moving for 30 s, the
   actor still commands `|vx| = 0.0117 m/s` and `|wz| = 0.0112 rad/s`; the base controller obeys
   it and the robot accumulates 1.4-2.1 mm of drift (two independent runs). So the source is the
   actor's output, not the operator command and not the low-level controller. A conditional
   zero-lock (`base_command_filter.py`: when a channel's effective command is zero, that
   channel's action is zeroed; the six arm channels are untouched) cuts the 30 s drift to
   0.43-0.87 mm (four repeats; unfiltered 1.41-2.50 mm, so about 1/3 and lower in every paired
   run) and the static yaw rate from 1.7-2.1 to **0.6-0.7 mrad/s**, with no measurable change to
   EE accuracy (40.2 mm / 1.71 deg either way) or to low/normal/zero-switch tracking. The input
   deadband alone is a no-op when the command is exactly zero -- it only matters for a stick
   that does not return fully to zero (0.01 m/s residual). Threshold 0.02 m/s / 0.02 rad/s:
   0.05 demonstrably eats a legitimate 0.05 m/s command (actual speed 0.0018 instead of 0.05),
   0.01 misses the 0.01 residual. Caveat for MuJoCo: the lock hands position holding to tyre
   friction, so it needs re-checking on slopes and low friction.
   **Stage 4.6 (2026-10-31) deployed the 8-D policy in MuJoCo and the two simulators agree.**
   There was no MJCF for this robot, so `mujoco/robots/ranger_cr10/build_mjcf.py` generates one
   from the same converted URDF Isaac uses (every mass, inertia and joint transform parsed, not
   retyped); actuator gains, armature and the contact groups come from the articulation config.
   `scripts/ranger_cr10/check_mujoco_interface.py` then compares the deployment against the *live*
   Isaac env: 117-D observation assembly `<=3.7e-10`, MuJoCo's own sampling of the same state
   `<=2.5e-8`, TCP forward kinematics **0.002 mm / 0.0001 deg**, 256 random actions through
   `BaseVelocityAction` vs the ported `ChassisAction` `<=6.1e-7`, deterministic actor identical.
   Closed loop, MuJoCo vs Isaac on the same fixed commands: C2 median 2.5 s attitude
   **1.40 deg vs 1.37 deg**, position **25.5 vs 25.9 mm**; C2b (vx 0.25 / wz 0.15 / roll +0.2)
   vx 0.284 vs 0.280, EE 30 mm / 0.79 deg vs 31 mm / 0.72 deg; 15 s driving at 0.05 / 0.25 m/s
   matches in speed (0.0619 vs 0.0622, 0.2873 vs 0.2891) and in distance travelled. So EE accuracy
   does **not** degrade in MuJoCo, and the three modes work (arm-only leaves the chassis at
   `<=0.0002 m/s`). The 4.5k filter is even more valuable here: the 30 s arm-moving static drift
   falls 54.6 -> **0.5 mm** and the driven path 448 -> 3.9 mm, with identical low/normal/switch
   tracking and identical EE error. Two real defects were found and fixed on the way: MuJoCo
   writes a free joint's velocity in the **world** frame (the observation needs the body frame),
   and the analytic cylinder wheels had **no rolling resistance** (added 4.0 Nm, derived from
   Isaac's measured droop: low-speed speed becomes 0.0619 vs 0.0622, static drift 100 -> 55 mm;
   `--wheel_frictionloss 0` reproduces the rigid-wheel model). **One correction to 4.5k**: its
   drift numbers averaged `base_x/base_y` over **16 envs** whose `base_com` randomisation differs,
   which cancelled the drift -- single-env the same script gives 13.6 mm, not 2.5 mm. The
   conclusion (the lock removes ~2/3 or more) stands; the absolute figures were low by ~5x, and
   drift must be reported per-environment from now on. The 4.5k slope/low-friction caveat was then
   settled in MuJoCo (`teleop_eval.py --suite terrain`): on flat ground the lock holds 0.4-0.5 mm
   at wheel-ground mu 0.35, 0.20 **and** 0.10 (friction is not involved when nothing pushes
   sideways); on a 3 deg / 5 deg slope it creeps 37 / 66 mm per 30 s against 248-1683 / 303-5196
   unfiltered, and it is never worse than no filter in any cell -- so no "disable the lock on a
   slope" fallback is warranted, only the statement that its guarantee is flat-ground. Known residual differences: arm-driven
   chassis creep 54.6 vs 13.6 mm, ride height 0.4125 vs 0.4071 m (a cylinder does not squash), and
   no actuator delay (Isaac has 0-10 ms). Full detail: `docs/plans/teleop_plan.md` section 16.
   **Model completeness (2026-10-31):** the MJCF now matches the URDF->MuJoCo conversion already
   in `~/locomani/UniLab` link for link (identical to 0.000 mm), the AG95 linkage and both
   RealSense bodies are back (they were dropped with their parent frame), and the collision
   proxies moved to geom group 3 -- they had been *drawn* over the meshes, which is why the robot
   looked like a grey box. The wrist d455 and the front d435 were drawn on their side because the
   generator ignored each link's `<visual><origin>` (rpy = (90, 0, 90) for both cameras; every other
   link happens to be identity) -- now honoured, and checked against the URDF chain rather than by
   eye: the d455 optical +z is 0.0 deg from the tool axis. **Viewer key conflict solved:** pressing W toggled the viewer's
   wireframe because `pynput` only observes keys; `ViewerFocusGuard` hands the X input focus back
   to the launching window (and re-checks 4x/s), with `ViewerKeyPin` as a backstop. Measured on
   the picture itself: 38.0% of pixels changed without the guard, 0.0% with it.

   **Stage 4.7 (2026-11-01) expanded the end-effector workspace and rebuilt the keyboard limits
   around measurement.** Task A first: `check_workspace_reach.py` sweeps the six axes by moving
   1 cm / 2 deg at a time from the default pose (a multi-restart IK answers "does any
   configuration reach this" and is reported alongside, because the two disagree badly -- `Y+0.20`
   only exists in a branch with joint1 at -3.4 rad). Measured: X -0.05..+0.45, Y -0.45..+0.07,
   Z -0.26..+0.45 at the default attitude; roll -18..+70, pitch **-14**..+70, yaw +-70 deg. So
   the old +X weakness was never a reach problem (the arm goes 0.45 m forward while the old
   policy was 39 mm off at 0.05), while part of the old box (X-0.12 at the default attitude) was
   already outside the continuously reachable set; pitch -45 deg is genuinely unavailable, so the
   target box ships with pitch capped at -30 deg. 66-68% of the candidate box is reachable by
   multi-restart IK, 0% of reachable targets put the arm into the ground.
   The training box now lives in `scripts/ranger_cr10/workspace_limits.py` -- one file read by
   both the Isaac task and the MuJoCo keyboard -- and grows in four stages promoted by the
   command's own success rate (threshold 0.85, at least 2000 steps per stage, 30% of samples
   replayed from the old box). 6000 PPO iterations ran in three segments (2000 + 1000 + 3000);
   the gate had to be fixed twice on evidence (a single-sample comparison on a statistic that
   fluctuates +-0.04, then reading `success_rate`, which is a running average since the last
   resample and sits 0.10 below the instantaneous fraction). **The curriculum still stopped at
   stage 1**: success EMA plateaued at 0.84 against the 0.85 needed, so stages 2-3 never ran.
   Result on a fixed 60-target set from the *new* box: median position error 142 -> **61 mm**,
   orientation 10.1 -> **4.0 deg**, 80 mm/10 deg coverage 8.3 -> **66.7%** (30 mm/2 deg 0 -> 8.3%).
   On the *old* commands nothing degraded: 2.5 s convergence 0.79 deg / 23.4 mm (was 1.37 / 25.9),
   three-mode EE attitude improved across the board, chassis linear/yaw error 0.159/0.145 against
   4.5j's 0.154/0.138, static drift with the lock still 0.5 mm. The keyboard box is now the
   *measured* usable range rather than the training box (X -0.10..+0.25, Y -0.35..+0.10,
   Z -0.20..+0.25, roll -30..+40 deg, pitch -20..+40 deg, yaw +-60 deg), it is asymmetric because
   the arm is, and the status line names the axis that hit its clamp.

   **Stage 4.8 (2026-11-02) expanded the workspace again and fixed what stopped 4.7.** Three
   changes, each pinned to a measurement. (a) *The curriculum gate.* 4.7 stalled because success
   was averaged over targets the arm can never hold, so its ceiling was the reachable share;
   the gate now counts only targets inside a kinematic reachability table
   (`scripts/ranger_cr10/reach_table_48.json`, 5x5x5 attitude cells, checked in), promotes at
   0.80 on three consecutive 2000-step windows, prints the *unfiltered* rate next to the filtered
   one on every window, and has a logged forced-promotion escape hatch. The table's error was
   measured in both directions: 3.0% "says reachable, IK cannot solve" (dangerous) against 25.5%
   "says unreachable, IK solves" (conservative). (b) *The reward.* `4.5*exp(-d^2/0.1)` has its
   steepest slope at 224 mm and only 1.8 reward/m at 20 mm; a second narrow term
   `0.5*exp(-d^2/0.01)` was added and nothing else touched (gradient x2.07 at 20 mm, x1.00 at
   300 mm). (c) *Reachability was redefined.* The 4.7 sweep walked from the default posture and
   therefore reported `roll=-45` / `pitch=-30` as unreachable; the policy demonstrably holds roll
   -30, so the table seeds each attitude cell with any solvable configuration and only then walks
   position. Training: 6000 PPO iterations from 4.7's `model_2999` (iter rebased, actor
   bit-identical), 8.9 h; **the curriculum reached the final stage at iteration 500, both times by
   success (EMA 0.950 then 0.939, never forced)**. Results on a fixed 60-target set from the 4.8
   box: median position error 95 -> **24 mm**, orientation 6.7 -> **2.7 deg**, 50 mm/5 deg
   coverage 18 -> **77%** (reachable targets 85%); on the new keyboard box 16 mm / 1.6 deg and
   95% (100% of reachable). The keyboard box is now X -0.05..+0.40, Y -0.50..+0.10,
   Z -0.25..+0.40, roll -30..+60 deg, pitch -20..+60 deg, yaw +-80 deg, with three switchable
   profiles (4.7 / 4.8 / 4.8_explore) and startup printing the active limits. **Honest regression:**
   the old box's six-dimensional targets improved (36 -> 14 mm, 2.5 -> 1.6 deg), but the 14 fixed
   convergence commands' median orientation went 0.81 -> 1.28 deg, concentrated in negative pitch
   (B5: 0.37 -> 3.33 deg); the mechanism was not isolated by ablation and is the next thing to test.

   **Stage 4.10 (2026-11-03) points the tool forward and puts the camera on top of the gripper.**
   The default pose now has the tool (TCP +z) along base +X, the D455 mounted **on top of the
   AG95** rather than on its side, and the whole arm extended forward so the receiver sits at
   the front of the chassis. Three things had to be fixed on the way: (a) the tool's default
   orientation was pointing *down*, not forward, so "point forward" is a 77 deg change and not
   `rpy = 0`; (b) with the tool horizontal the arm can only hold the pose extended (x = 0.80 m,
   no solution at the old 0.55), which moves the command box forward -- trimmed to
   X -0.15..+0.40, Y -0.40..+0.10; (c) rolling `cr10_joint6` by -142 deg put the camera above
   but tilted the image and left 0.66 rad of joint travel, so the mount itself was changed in
   the URDF (`d455_joint` origin (0, 0.10, 0.14) rpy (45, -90, -135) deg), the USD regenerated
   from it, and **q6 returned to 0**. Final pose `[0.236, 0.086, -2.398, -0.830, -1.335, 0]`:
   D455 centre **0.880 m** above ground (Isaac 0.872 settled), optical axis **0.03 deg** from
   base +X (Isaac 0.87), image-up **0.02 deg** from world +Z (Isaac 0.91), camera 100 mm
   straight above the TCP, TCP 0.780 m, joint slack 0.46 rad, zero internal contacts, and 5 s
   of zero command moves the tool 1.4 mm. The position-dependent Z floor was re-measured for
   the new geometry: **96% of the (x, y) columns can now go below the old -0.05**, the three
   far columns are unrestricted to -0.40, and only the columns next to the lidar keep
   -0.04..-0.08. The 4.9 policy is **not** compatible with the new pose (650 mm / 136 deg error
   at it), and a fine-tune from it does not recover (stalled at 0.34 m / 2.25 rad, KL -> 0);
   zeroing the actor's 8-D output layer breaks that basin (0.29 m / 0.74 rad within 100
   iterations) and is the starting point for the retrain.

   **Stage 4.10 training (2026-11-04) converged in 6000 iterations (8.97 h).** Started from
   4.9's `model_5000` hidden layers with the 8-D output layer **zeroed** -- fine-tuning from
   4.9 directly stalls in the "pull the arm back to the old pose" basin (0.34 m / 2.25 rad
   after 525 iterations, KL -> 0), while the zeroed readout reaches 0.29 m / 0.74 rad in 100.
   Final: EE position **0.056 m**, orientation **0.141 rad**, success **90.4%**, collision
   proxy **0.24%**; value 8.26 -> 1.65, entropy +0.55 -> -3.77, std 0.28 -> 0.168. Deployed
   checkpoint `stage410d_ppo/model_5999` (chosen over 4500/5000/5500 on 50 mm/5 deg coverage:
   65.0% against 43.3/48.3/53.3). On the 4.10 command box: 65.0% at 50 mm/5 deg (69.6% over
   collision-free-reachable targets), position median 32 mm, orientation 3.7 deg. **All eleven
   low-target collision scenarios are at 0% contact** with 10-19 mm clearance -- the gripper
   through the lidar is gone. New residual: arm self-collision `Link3 <-> Link5` on **11% of
   the steps** of random six-dimensional targets (4.9 had 3%, `Link3 <-> d455`), because the
   new default folds the wrist more; the relative 20 mm margin in the safety term is too weak
   for that fold and is the next thing to fix. The position-dependent Z floor is now actually
   used: per column the tool reaches -0.10/-0.15/-0.40 m on the far side and stops at 0.00
   directly above the lidar, against 4.9's single -0.05 everywhere.

   **Stage 4.10e (2026-11-04) extended the run to cumulative 10000.** `rsl_rl`'s
   `learn(num_learning_iterations)` is *relative*, so `--max_iterations 10000` from `model_5999`
   targets 15999 (the log says `9335/15999`), and stopping at 10000 needs `4001` from 5999 or `1000`
   from 9000. The extended run **diverged at iteration 9336** -- value loss `inf` then `nan`, then
   `normal(std < 0)` -- with the environment metrics still healthy one iteration earlier (EE 0.0515,
   success 93.7%, collision 0%); same critic-target blow-up as 4.5j. Log kept as
   `outputs/stage410/train_e_diverged_at_9336.log`; the run resumed from the last healthy checkpoint
   (`model_9000`) for the remaining 1000 iterations with no further NaN. Final measurements on the
   4.10 box (5999 -> 9999): 50 mm/5 deg 65.0 -> **68.3%**, 30 mm/2 deg 16.7 -> **28.3%**, position
   median 32 -> **22 mm**, orientation 3.7 -> **2.5 deg**, real self-collision 11.0 -> **9.5%**. The
   50 mm/5 deg figure is saturated (65-68% across 7000/8000/9000/9999), so the honest summary is
   "the last 4000 iterations bought 10 mm of position and 12 points of the strict tier, not a new
   operating regime". **Deployed `stage410f_ppo/model_9999`**, with `5999` kept as the margin-first
   alternative: the chassis clearance fell from 15 mm (5999) to 0.4 mm at 9000 and 7 mm at 9999 --
   never a contact, but the reward barely distinguishes anything inside 2 cm, so "trains into the
   margin" is structural. `Link3 <-> Link5` self-collision stays at 9.5% and is listed as the next
   stage's job, not folded into this result.

   **Stage 4.11 (2026-11-04) fixed the self-collision distance and did not fix the collision.**
   The distance proxy in `mdp/safety.py` had been copied by hand out of `m.mesh_vert`, which is the
   **geom frame**, not the link frame -- MuJoCo rotates these meshes 60-90 degrees, so a 675 mm
   link's box pointed along the wrong axis. Measured against MuJoCo, the old proxy was blind to
   **63.4%** of real `cr10_Link3 <-> cr10_Link5` contacts and optimistic by +107 mm; the new box
   distance is exact against a brute-force check (worst error 0.17 mm), misses **0** contacts, and
   is 8-15 mm conservative. The table is now generated by
   `scripts/ranger_cr10/build_collision_boxes.py` from the model, which also picked up the D455
   re-mount that 4.10 had left stale. Reward: absolute 15 mm margin (replacing the per-episode
   reference), self pairs included, structural pair excluded, self/sensor and per-pair clearance
   logged separately.

   Fine-tuned from `model_9999` with a fresh optimiser (`--load_weights_only`). The run stopped at
   **2800 of the planned 3500**: every restart from `model_2800` died within three minutes inside a
   PPO update (`value loss 3 -> 1e14 -> inf -> normal(std < 0)`), so the supervisor spent its five
   attempts without making progress. Checkpoints 500/1000/1500/2000/2200/2400/2600/2800 all verify
   finite. Accuracy plateaus after 1500 (50 mm/5 deg 17-23%, 30 mm/2 deg 0% from 2000 on) while
   real contact hovers at 7-9%. **It did not pass acceptance and `model_9999` stays deployed**: real
   contact went 10.0% -> 7.0% (target was <1%) while 50 mm/5 deg fell 68.3% -> 21.7% and 30 mm/2 deg
   28.3% -> 0.0%, with the minimum clearance getting *worse* (7 mm -> 1 mm). Per-target analysis
   shows the contact comes from 8 targets that are collision-free reachable (the 4 unreachable ones
   are never touched, 105 mm error), and the fine-tune rescued 3 of those 8 while sacrificing
   accuracy. The reward is not the problem -- at every real contact configuration the penalty is at
   its maximum and its slope is 150x the tracking term's -- the *proxy* is: one box per link is
   8-17 mm conservative, so 28.1% of configurations read as contact. Offline, a 4-slab-per-link table
   drops that to 9.5% and the bias to -5.3 mm; that is the next version's starting point, to be
   validated offline before any further training.

   **Stage 4.12 pre-flight (2026-11-05): the geometry did not pass, so no training was started.**
   Four representations were measured on the same 1800 operating poses: one box per link (45.9%
   false-alarm steps, band error -8.5 mm, 0 misses), four slabs (38.3%), the lidar as 16 radial
   sectors (43.2%), 6 oriented-box clusters (33.0%, band error -3.5 mm, **6.3% dangerous misses**),
   6 clusters with overlap/inflation (49-51%, 0 misses) and 16 clusters (18.9%, +18.7 mm tail).
   A union of boxes cannot be tight and conservative at once -- the mesh surface between two
   clusters lies inside neither box -- so nothing met the "<=3 mm with no misses" gate. The next
   step is an exact distance (convex decomposition + GJK), not a tighter box. The per-pair
   attribution from the previous entry was also wrong (an ad-hoc script labelled columns by their
   enumerate index); measured properly the lidar dominates: Link6-lidar 24.4%, Link3-Link5 19.1%,
   Link5-lidar 12.5%, Link4-Link6 11.2%.
   The critic blow-up was attacked from both arms: full restore and weights-only, 400 iterations
   each from `model_2800`, **neither reproduced it** (targets and predictions 8.6-9.7e1, gradients
   <=1.5e2 before clipping, value loss <=9.7). The training crash therefore does not follow from
   the checkpoint -- it depends on the run's data stream -- and the only established amplifier is
   the timeout bootstrap writing `gamma*V ~ 93` into a single-step reward. Recommended (not
   implemented): a guard that skips the update and rolls back instead of letting
   `torch.normal(std < 0)` end the process.

   **Stage 4.13b0 (2026-11-06) rebuilt the reference distance and re-tested the tooling.** The 4.13
   reference took a minimum of vertex-to-surface distances in both directions, which reports ~90 mm
   for two boxes crossing at their centres and cannot distinguish contact from separation. It is now
   an exact triangle-triangle distance (point-face plus edge-edge, 15 features) with a separate
   intersection test and a winding-number containment test, pruned by a provable radius bound rather
   than a k-nearest-centroid guess. Eight analytic cases pass, including the three from the brief
   (crossing boxes 0.000 vs the old 90.0 mm; the same pair offset 25 mm gives exactly 5.000 mm; the
   large-triangle-vs-centroids case 1.000 vs the old 118 mm), plus a brute-force cross-check over 20
   random mesh pairs at 0.000000 mm disagreement. FCL could not be installed (the conda-forge channel
   is unreachable here), so the independent check is exhaustive enumeration, not FCL. The asset audit
   shows the STLs are vertex soups; after welding Link3/4/5/6 are closed but the gripper base and the
   lidar are not, so containment for those reports "unknown" rather than guessing. Replaying the six
   anomaly poses with the rebuilt reference gives the stage's answer: **0 real contacts, 6 hull
   phantoms** -- the hulls penetrate by 0.4 mm while the meshes are 30.2 mm apart -- and the box proxy
   fires there too (0.0 mm), so it was never the hull alone. The full 1800-step sweep was not run: the
   exact reference costs 10-30 s per pair in pure Python, which is itself a reason the 4.13b
   vectorised implementation is needed before a threshold sweep can be validated.
   The index work brought that cost down (Link3-Link5: 12.8 s -> 1.9 s, 21.6 s -> 2.7 s, identical
   distances) and the attribution now carries a proper confusion matrix: over the six anomalies both
   proxies are TP 0 / FP 6 / FN 0 / TN 6 against the mesh reference, so the earlier "the box proxy had
   zero false alarms" sentence was wrong and is corrected to "zero *box-only* false alarms". The
   48-point accuracy loss is no longer stated as caused by the box proxy -- it was not isolated.

   **Stage 4.13b (2026-11-06) validated the first convex-decomposition candidate on an independent
   boundary set and did not approve it.** The frozen candidate is Link3 5 pieces / Link5 13 pieces;
   its actual CoACD parameter is **relative threshold 0.02, real_metric=False** (the script recorded
   `real_metric=True` but never forwarded it; all 18 npz files are byte-identical to the earlier
   relative run). The set has 12 full-FK C clusters and 8 rigid-transform B families, 346 rows, all
   distance bins decided by the corrected mesh reference. First, the reference itself had to be
   fixed: the double-precision triangle intersection called **47/360** separated pairs intersecting
   (exact rational arithmetic: 0 false negatives); the old "2 overlap misses" and the §27.10 "pass"
   were that bug. After the exact fix, the corrected set finds **51 true overlaps, 51 detected, 0
   missed**, and 14 numerically uncertain-band samples reported separately. Accuracy splits sharply:
   C-only |e| P95 **1.58 mm** (max 1.68), B-only **3.17 mm** (max 3.89). Overall 0-20 mm P95 is
   **1.65 mm**, but the **3-5 mm bin P95 is 3.73 mm > 3 mm**, driven by four B2_2 samples localised to
   `cr10_Link3_p3 | cr10_Link5_p8`. The first overfill numbers were wrong: the analysis script used
   `contains=True` (inside) as "outside", so "p8 5.876 mm" and "p3 38.5 mm" were **inside** distances
   and are retracted. With the corrected flag, p8's outside overfill is 353/400 points at P95/max
   **1.13/1.32 mm** (0 >3 mm), while p3's is 157/400 at **4.02/5.31 mm** (24 >3 mm): the dominant
   side is **Link3 p3**, not Link5 p8.
   Coverage is incomplete: 5/12 C clusters (C04/C05/C08/C09/C10) never reach near-contact or
   overlap (minima 7.4-16.0 mm). False contacts are conservative: 70/275 separated samples, all 0-1
   mm gaps, FP 4.3% at a 5 mm margin and 2.1% at 10 mm, FN 0. No GJK or reference query failed.

   **Stage 4.13b local correction (2026-11-06) fixed the Link3 side and passed the fixed and
   holdout sets.** Old Link3 p3 was replaced by 50 original-mesh pieces selected from a 2 mm
   `merge=False` decomposition (4 old + 50 = 54 pieces / 2907 vertices; p3-region coverage max
   0.078 mm; whole-Link3 overfill P95 1.56 mm, max 2.40 mm). Link5 stayed at the old 13 pieces.
   Fixed-set result: **3-5 mm P95 1.64 mm** (was 3.73), B 1.54 (was 3.17), C 1.58, overall 1.54,
   51/51 overlaps, 0 misses, 0 unknown, A 0/0. The 2x2 comparison is decisive **within these four candidates and the dev anomalies**: Link5-only leaves
   B2_2 at -3.89 mm; Link3-only drops it to -0.92 mm; both sides add 810 pairs and no benefit.
   Query cost 702 pairs, median 0.071 s (old 65 pairs, ~0.015 s).
   The pre-fixed holdout (seed 20261106, 317 rows, 12 new C clusters, 8 B families) gives 3-5 mm
   P95 1.58, C/B 1.60/1.42, 26/26 overlaps, 0 misses, 0 unknown, A 0/0. Coverage is short of the
   target: **9 C clusters with true overlap cumulative** (dev 7 + holdout 2), not 10; the holdout
   did not reproduce the dev p3 overfill, so it confirms no regression rather than independently
   reproducing the gain.
   **Stage 4.13b close (2026-11-06) checked the reference trigger, the seam, a targeted C cluster
   and a small radar baseline.** The 0.5 mm near-zero trigger is an acceleration heuristic, not a
   conservative condition; the final reference now tests every AABB-overlapping triangle pair with
   the exact predicate. Dev 346 / holdout 317 rows: **0 label changes, 0 distance changes**; AABB /
   exact-test medians 9.5/7 and 56/56, maxima 1572/1251; reference median 7.26/8.49 s, wall 259/272 s
   with 10 workers. The candidate results therefore share the same labels and were not recomputed.
   The seam sample (857 faces, 500 points) has observed gap P95 0.0446 mm, max 0.0745 mm, 0 above
   0.10 mm; this is an observation, not a strict no-gap proof. The targeted C-cluster search was
   **not found within budget** (3000 joint samples, 52 new-region seeds, 30 reference seed
   evaluations, 8 seeds x 3 directions x 12-point paths, plus a 12-query gradient search): the top
   seeds have reference 1.5-3.4 mm but the candidate is already in contact at s=0, and their Link3
   witness is ~39 mm outside the old p3 hull (new piece p33 boundary). Cumulative true-overlap C
   clusters remain **9**, not 10; the stage-close "new targeted config" condition is not met.
   **Radar cap/2x2 re-audit (2026-11-07).** The earlier five-pose result mixed a cap value with an
   exact d_ref and mixed the 0 mm and 20 mm thresholds; it is marked superseded, not overwritten.
   The corrected reference returns **1 exact** (pose 1538, Link3<->lidar, 48.876 mm) and **28
   certified_culled** rows with `lower_bound=threshold=0.05 m`; unknown 0. The lower bound is valid
   for the 0/20 mm classification, but no exact median/P95 or nearest point is claimed from culled
   rows. Welded containment: 29 rows / 49 constituent checks, 0 flagged; raw-STL containment remains
   unknown. On 29 valid alarm rows (five poses + four extra by a pre-fixed rule), the 2x2 gives:
   A arm box+radar box **11 contact FP / 16 margin FP**; B arm hull+radar box **7 / 10**;
   C arm box+radar hull **0 / 0**; D arm hull+radar hull **0 / 0**. The **lidar/radar box is the
   dominant false-alarm source**, the arm box contributes less, and replacing only the radar box
   with the radar hull removes the original proxy's **11 contact and 16 margin false alarms**
   **in these 29 valid samples**. All 29 reference distances are at least ~48.9 mm, so this
   supports far-distance attribution only, not near-contact precision or miss detection. The
   earlier "arm-side box" conclusion is retracted.
   The main-pair change is a **proxy-table version difference**: the deployed built-in safety.py
   table flags Link2/Link3; the external `collision_boxes(_{s4}).json` tables flag Link5/Link6, on
   the same 1800 poses and model, so the two are reported separately and their percentages are not
   compared. The old scan's Link6 last-column overwrite and the old `PRIORITY` omission of Link1/2
   are recorded. The next minimal task is to use the existing **lidar mesh convex hull** as the
   offline lidar-pair baseline (arm box + radar hull, C), validate it on a pre-fixed larger
   alarm/near-contact set, and not tighten boxes, generate radar decomposition assets or start PPO.
   (This task was completed on 2026-11-07; the result is **neither C nor D**, see the following
   paragraph.)
   `model_9999` remains the deployment policy. The C-cluster search correction is recorded: a
   reference-separated seed is a valid start even if the candidate is conservatively in contact at
   s=0; no extra search budget was spent this round. Artifacts: `radar_2x2/`,
   `radar_cap_semantics.json`, `radar_main_pair_audit.json`, `radar_alarm_scan_corrected.json`,
   `radar_alarm_scan_tables.json`, `radar_containment_audit.json`; candidate freeze
   `freeze_link3_L5_20261106.json`.
   **Radar replay + independent near-contact validation (2026-11-07).** The full 1800-pose x
   6-pair replay is **10800/10800 pair-steps, 0 missing**: reference 37 exact (min 40.538 mm),
   10763 certified_culled at 50 mm, 0 failed/unknown, 0 contacts, so the run-distribution miss
   rate is **N/A**. A still has **192 contact / 379 margin false alarms** at pair-step level
   (166/298 per pose); C and D have **0/0**, and A->C/A->D remove all 192/379 with no new alarms.
   This is far-distance improvement only: no reference row is below 20 mm. The pre-fixed near set
   (seed 20261108, 50k joint samples, 342 reference rows: 248 exact, 94 culled, 0 failed, 80
   overlaps) shows the near-contact answer is different: A/C/D contact TP/FP/FN/TN =
   81/226/0/35, 81/114/0/147, 81/20/0/241; 20 mm margin FP = 139/105/43. Exact separated error
   P95 is A 26.71, C 25.11, D 19.60 mm; D passes most 0-5 mm rows but fails 5-20 mm (Link2
   5-10/10-20 9.25/12.44 mm; Link3 6.40/15.28 mm; Link4/5/6 also >3 mm), and C fails Link3 3-5 mm
   at 3.43 mm. All three detect **80/80 overlaps**, 0 misses, 0 unknown. Coverage gaps are
   recorded, not padded: Link2 0-5 mm has no sample, Link6 0-3 mm has none, Link1 has no near
   sample. **Choice: neither C nor D satisfies the 3 mm per-bin near-contact requirement; D is
   better than C but still fails.** A reference bug was found and fixed: `closest_to_in_frame`
   containment tested untransformed guest vertices; 342 near labels had **0 changes** (80 contacts
   all surface, 0 containment), the 1800 replay has 0 contacts, a full reference-only recheck of all 10800 replay rows after the fix gives 0 label changes, and the candidate holdout has 26
   surface contacts, 0 containment; only the hybrid attribution v1 was invalid (8 false
   `lidar_hull_only`), marked superseded. Corrected attribution: C's false contacts are the arm
   box; D's residual error is mixed (6 arm-hull-dominant, 3 lidar-hull-dominant, 3 small, on 12
   representative rows). Next minimal task: local arm Link2/3 patch, plus a local lidar patch only
   for the lidar-hull-dominant rows, validated on the same near set/replay; no global decomposition,
   no box tightening, no PPO, candidate unchanged. Artifacts: `radar_replay/`,
   `radar_near_contact/v2/`, `radar_near_contact_rule.json`,
   `radar_geometry_coverage_audit.json`, `failure_attribution_v1_SUPERSEDED.json`.
   **Radar MM/HM/MH/HH attribution + minimal candidate (2026-11-07).** A new frozen round
   directory (`outputs/stage413/b/radar_round2_2026_11_07/`) records code/geometry/pose/near-set/
   replay hashes and separates strict surface intersection, complete containment, clearance <=0.10 mm
   (1 row) and clearance >0.10 mm (261): **80 strict surface overlaps and 81 tolerance positives**
   are kept as separate denominators; raw non-watertight containment is unknown, not separation.
   All **111 exact separated rows with MM-D >3 mm** were attributed (57 rows <=3 mm listed as
   excluded): MM/HM/MH/HH per row, winners, witnesses, monotonic checks (0 violations), HH vs D
   max 0.018 mm. Side counts: Link2 **45/45 arm**, Link3 **13 arm / 10 radar**, Link4
   **12 radar / 2 arm**, Link5 **13 radar / 2 arm**, Link6 **14/14 radar**; total 62 arm / 49 radar.
   The shared radar loss justified one minimal candidate: the single lidar global hull replaced by
   95 per-component convex hulls (54 watertight, 41 non-watertight, 48 degenerate kept; no component
   deleted; all 1271 piece vertices inside the old hull). Files, parameters, hashes and mapping are
   in `candidate_lidar_v1/`. Sampled coverage max 0.049 mm; unsigned overfill P95/max
   2.16/22.15 mm (inside/outside unknown), watertight-component outside P95/max 8.15/51.14 mm
   (41 non-watertight components unknown); this is a sampled observation. On the fixed 342-row set
   the candidate changes 80 strict / 81 tolerance / 190 margin TP to FP 10/14/28 (D: 12/20/43),
   exact P95 16.69 mm (D 19.60), with 0 FN; on the new 187-row holdout (seed 20261109, 187/500
   refs) 36/36/95 TP, FP 8/9/17 (D 10/11/31), P95 12.65 mm (D 17.29). Link5 and Link6 pass the
   holdout 0-20 mm bins; Link6 also passes dev; Link2, Link3 10-20 and Link4 10-20 still fail;
   Link5 dev 3-5/5-10 (3.11/3.94) are just over. Coverage gaps remain: dev Link2 0-5, Link6 0-3,
   Link1 no near; holdout Link2 0-1, Link6 0-3, Link3/4/5 0-5. The candidate is **local success,
   overall not passing**; Link2 is arm-side and was not patched. 1800 replay: component-aware
   reference recheck 10800 rows **0 changes**; D min 40.12 mm and candidate >=D, so **0 new
   alarms**. Containment regression (rotation/translation, swapped, same transform, multi-component,
   non-watertight unknown) passes; 342 and 10800 labels unchanged. No PPO, no deployment asset, no
   commit/push; `model_9999`, `M agx`, Link3<->Link5 candidate unchanged.

   **Stage 4.13 (2026-11-05) audited the reference geometry and built a distance baseline.** No
   training was run. The audit pins the three sources apart: MuJoCo 3.13.0 with margin 0 and no
   enable flags, 52 collision geoms over 9 Isaac groups, **36 pairs of which 31 are checked and 30
   enter the reward** (five parent/child pairs excluded by MuJoCo, the structural pair checked but
   not rewarded), and hashes for the poses, models and checkpoint. The convex hull is a loose *shape*
   -- 13-19 mm from the mesh at the median, up to 60 mm on the lidar -- but a faithful *interface*:
   where two links actually come closest the hull and mesh differ by **-0.2 mm median**. The box
   proxy on the same poses is **-17 to -22 mm median, -32 mm at p95**, so the 4.11/4.12 "false
   alarms" were the cover's fault, not the simulator's. A GJK prototype on the same hulls matches
   `mj_geomDistance` to **0.000 mm** at `tol=1e-8`, so algorithm error and geometry error are now
   separated and measurable. Convex decomposition is justified by the shape measurement but was not
   completed: `trimesh` here has neither shapely nor rtree, and the fidelity metric that works
   around it had not finished by the end of the stage -- reported as not run, not as passed. The GPU
   path and the 1/64/512/2048 performance table are also not done; CPU GJK measures 0.18 ms per pair.

   Two runs' worth of instability to record: `rsl_rl` died inside a PPO update at iterations 1402,
   1209 and 2037 with value loss 3 -> 1e14 -> inf -> `normal(std < 0)`, environment metrics healthy
   throughout -- the same failure as 4.10e at 9336, but now every 200-1000 iterations. Checkpoints
   500/1000/1500/2000 were all verified finite and the run was auto-restarted from the newest good
   one each time (`scripts/ranger_cr10/supervise_training.sh`, `check_training_health.py` -- the
   latter exists because `pgrep -f` on the script name matched the launching shell and made a dead
   run look alive for four hours).

   **Stage 4.9 (2026-11-02) gave the robot collision geometry and taught the policy to respect it.**
   The user saw the arm pass through the lidar and the chassis camera in MuJoCo; the reason was
   structural -- only the chassis, the steering forks, the wheels and the six arm links carried
   collision geometry, so the lidar, both RealSenses and the whole AG95 were invisible to
   physics and `d.ncon` stayed at 0 while the tool swept through them. Adding geometry exposed
   the real culprit: the *palms* kept 19 mm of clearance while the *fingertips* went 27 mm into
   the lidar at Z-0.25 (-44 mm at the keyboard-box corners), because the AG95's eight finger
   links had never had collision bodies. The generator now emits them (two jaw boxes, one per
   finger, leaving the jaw gap open), takes the lidar and both cameras from the URDF, fixes a
   1000x mesh-scale error that had made the chassis camera invisible since stage 4.6, and turns
   on robot-robot contacts with parent/child pairs excluded (30 pairs, all structural). Measured
   with the 4.8 policy on the corrected model: **51% of the steps of the Z-0.25 sweep are in
   contact** with the lidar, 93% at X-0.05/Z-0.25 and at low negative pitch, 5% of random
   six-dimensional targets. Isaac Lab cannot see any of it: its URDF conversion merges fixed
   joints, so `lidar_link0`, `d435_link`, `d455_link`, `gripper_base_link` and `cr10_base_link`
   are not articulation bodies there at all, and `enabled_self_collisions` is False. The
   safety signal is therefore an analytic clearance (`mdp/safety.py`: link covering spheres
   against base-frame boxes, reference-relative 20 mm margin, validated against MuJoCo's convex
   hulls as 94% conservative with 0% missed at the 20 mm criterion), not a contact force. A
   6000-iteration fine-tune from 4.8's `model_5999` ran with that penalty (8.8 h, curriculum
   starting at the final stage); **deployed checkpoint `stage49a_ppo/model_5000`**. Measured on
   the corrected model: contact with the lidar falls from 51%/93%/93%/12% (Z-0.25 sweep,
   X-0.05/Z-0.25, low pitch, keyboard corners) to **0% in every scenario**, and the only
   remaining contacts (3% of random six-dimensional targets) are the wrist camera grazing its
   own elbow. On targets that are collision-free reachable the 50 mm/5 deg success rate is
   **identical to 4.8 (77.2% vs 77.2%)** -- the safety term costs nothing where the target is
   executable, and the 1.7-point overall difference is exactly the 5% of targets that can only
   be "reached" by passing through the lidar. The keyboard box is re-measured and one axis had
   to shrink: **Z- goes from -0.25 to -0.05** because at Z-0.20 the tool is inside the lidar's
   volume -- the old range was never physically reachable, and 4.8 only appeared to hold it by
   penetrating. X-/Y+ grew slightly (X- -0.10, Y+ +0.15); roll/pitch/yaw unchanged.

7. **New platform**: the port plan for the wheeled `rangerboxcr10lidar` (AgileX Ranger 4WS/4WD +
   Dobot CR10 + AG95) is at `docs/plans/plan.md`. **Stages 0-4 are done; stages 5-6 (MuJoCo, real-robot alignment) have not started.**
   The work lives on branch `rangercr10-world`; branch `rangercr10-teleop` (body-relative
   teleoperation WBC) is to be cut from it and does not exist yet. The two are meant to be kept
   apart by task id, experiment name, log directory and exported model.
   The scheme was **revised on 2026-09-23**: the base is no longer an external velocity command.
   The policy now outputs **8 dims — `[vx, wz, cr10_joint1..6]`** (`vx`, `wz` limited to ±0.5, no
   `vy`), so RL decides the chassis motion and the arm together given an end-effector pose target;
   the 8 chassis joints stay out of the action space and are resolved by a base controller in sim /
   by the AgileX driver on the real robot (`/cmd_vel`), which keeps the two semantics identical.
   Still locked: joint limits follow `rangercr10lidar.urdf`, end-effector frame is the gripper
   fingertip centre, one unified 10 Hz policy (200 Hz physics, `decimation = 20`, base held
   zero-order between policy steps). The speed-tracking rewards are dropped in favour of base
   velocity and base action-rate penalties.
   **R5 is resolved (2026-09-23)**: the end-effector target is kept in the **world frame** internally
   (`target_pose_w`, resampled as the current base pose plus a local offset and then frozen for that
   command's lifetime), the policy observes it **relative to `base_link`** (`target_pose_b`), and the
   tracking reward is computed **in the world frame** — a new `UniformPoseWorldCommand` used only by
   `ranger_cr10`, leaving GO2-PIPER's `UniformPoseWBCCommand` untouched. This is what makes "targets
   that require driving the base" exist at all.
   Remaining open items are the plan's §9 R1, R3 and R4 (TCP offset, success criteria, robot access).

   **Stage 1-3 complete (2026-09-23).** The platform now trains end to end. Stage 1
   (articulation + env cfgs + registration) and stage 2 (base controller) are done, and a
   first WBC policy was trained: 2048 envs x 1000 iterations in 85 min, run
   `logs/rsl_rl/ranger_cr10_wbc/2026-09-23_14-04-03/`, exported to `exported/policy.pt`
   and `policy.onnx`, with a video at `videos/play/rl-video-step-0.mp4`.

   Result: orientation error 1.06 -> 0.25 rad and mean reward -5.8 -> +32.4 over the run.
   At the near-target regime the policy reaches **0.076 m position / 0.180 rad orientation**
   error, and **freezing the base costs 60% more position error** (0.076 -> 0.122 m), so the
   policy is genuinely using the chassis rather than the arm alone.

   Honest limits: the command curriculum **stalled at 1.4 of its 3.0 m limit** -- the far
   targets that most need base motion are not being reached yet, so more training or a
   slower curriculum is needed. Yaw tracking also under-delivers in sim (about 40% of the
   commanded rate, from tyre scrub at large steer angles), which matters for sim-to-real.

   Stages 1-3 turned up nine defects that had to be fixed before training was meaningful;
   they are documented in the plan's stage-1 and stage-2 notes and in the commit history.
   Seven were measured, not inferred (friction/rolling resistance, per-wheel sign
   convention, mimic constraints dropped by PhysX, reverse kinematics, steering sign,
   branch-dependent steering clamp, and an unreachable orientation command that made the
   reward mostly a constant penalty).

   **Stage 4 (stability and curriculum optimisation) complete (2026-10-09).** The task and
   experiment were renamed for the branch split -- `RANGER-CR10-WORLD-WBC` /
   `ranger_cr10_world` -- and the 2026-09-23 baseline stays under the old name, unreplayable
   by design (its exported policy is 99-dim; the observation is now 108-dim).

   Six defects, each pinned to a measurement, are in plan.md section 7 stage 4. The two that
   mattered most: the base action was **hard-clamped** while the policy's raw output sat at
   4x the limit, where `clamp` has zero derivative and the channel was therefore dead-locked
   with no way back; and the position reward's `exp(-d^2 / 0.1)` kernel is dead past ~0.75 m,
   while the mean distance to target was 1.06 m -- so far targets paid the same (nothing)
   whether the policy drove to them or not.

   Acceptance, three policies under identical frozen-target tests (`scripts/ranger_cr10/eval_world_wbc.py`):

   | | baseline | optimised |
   |---|---|---|
   | position error, targets mean 1.99 m away | 0.0999 m | **0.0801 m** |
   | far stratum (>1.15 m, 449/512) success | 94.95% | **95.99%** |
   | envs within 5 cm | 122/512 | **306/512** |
   | chassis linear rate once on target | 0.128 m/s | **0.0053 m/s** |
   | chassis yaw rate once on target | 0.270 rad/s | **0.0158 rad/s** |
   | position error with `(vx, wz)` forced to zero | 1.0493 m | 1.0578 m |

   Freezing the base costs **13x** the position error, so the chassis is doing real work, not
   decorating an arm that could reach anyway.

   Honest limits: orientation ended **12% worse** (0.283 vs 0.252 rad) in both optimised runs,
   most likely the linear distance term trading attitude for position -- recorded as a
   deliberate trade, not hidden. The curriculum reached 1.35 of its 3.00 limit; it is still
   advancing at the end (success rate 0.73 against a 0.60 promotion threshold) but the claim
   supported by evidence is "96% success on targets well beyond the training box", not "the
   curriculum is finished".


   **Stage 0 (URDF→USD) complete**: `assets/ranger_cr10/` holds the conversion-only URDF, config,
   driver script and the USD (22 MB, kept as a regular Git object like the source meshes). Verified
   by a printed joint table: 22 joints, correct parenting, arm limits equal to the URDF's.
   Two things differ from go2_piper and are easy to get wrong — see the plan's stage-0 notes:
   `convert_mimic_joints_to_normal_joints` must be **true** here (the AG95 has 7 mimic joints, and
   `false` leaves them as free hinges), and the USD's limits are in **degrees** on both platforms.
   The source meshes were decimated first: 83 MB / 1.73 M faces → 19 MB / 0.38 M faces.

   **Simple arm collision + independent Isaac self-collision, v2 (2026-11-07).** The test-only
   `RANGER-CR10-TELEOP-SIMPLECOLL` now loads `assets/ranger_cr10_simple_v2/ranger_cr10_simple_v2_flat.usd`
   (23 bodies, 30 colliders, articulation self-collision true). Link1--6 are one box each with
   joint-end retreats (v2 default adjacent clearances 40.0/16.0/25.8/**2.0**/**44.4** mm vs v1
   40.0/16.0/25.0/**-27.0**/**-25.6**; **0 negative adjacent/non-adjacent/protected pairs over the
   1800 operating poses**). `box_link` is two solid boxes: left enclosure up to its lid (top
   0.2555 m, freed 126.1 mm / 0.0525 m³ gross above the v1 0.3816 m top) plus a small top-accessory
   box (0.18×0.18×0.1261 m, 7.8% of the lid footprint); the right mounting plate collision was
   removed per user request and is visual only;
   merged into base_link, both colliders follow the base. **77 body-level filtered pairs are
   applied; collider-level FilteredPairsAPI was measured not to work in this PhysX setup and the
   earlier per-pair `ClearTargets` kept only the last pair.** The v1 chassis/wheel contacts
   (83.6/72.1/55.7 kN at wheel positions, separations -20/-18/-145 mm) disappear with body
   filters. Two empty AG95 mimic `referenceJoint` targets were repaired. With body filters, home
   hold 200 steps: arm drift 0.0216 rad, base 31.97 mm, 0 self-contacts (off 0.0193 rad / 25.40 mm);
   small sinusoid 240 steps: 0 N contact; 5 resets and 0.342 m base motion: no self-contact. Clean
   local blocking: box left on target error 0.479 rad / pair +5.0 µm / contact at the new lid vs
   off 0.025 rad / -104.3 mm; Link3↔Link6 on 0.280 rad / +0.5 µm / only that pair vs off
   0.022 rad / -36.0 mm; over-box target reaches with +18.7 mm clearance and no contact (same pose
   is -91.5 mm against the v1 box); the right plate collider was removed per user request, so its
   blocking test is **N/A** and the plate is visual only. The chassis was reverted to the previous
   version at the user's request: URDF/PhysX unscaled 346-face convex hull (0.3331 m³), MuJoCo AABB
   box (0.4926 m³); 1800-pose arm-chassis minima Link1 52.05 / Link2 59.0 / Link5 24.14 mm, all
   positive. The 0.98-scaled-hull trial was measured (0.3135 m³, global proxy P0024 false-safe)
   but is **superseded and not in the current candidate**.
   The simple distance proxy is **not acceptable as a reward proxy**: corrected union aggregation
   row-pair tolerance **20/81** misses, margin **42/190**; global tolerance FN0 and margin FN4.
   All 20 tolerance misses are Link3 at the distal joint4 retreat
   (x -0.574..-0.610, outside the box end -0.554). The earlier "11 Link6 misses" was an
   **aggregation bug** (the d455 geom overwrote the Link6 main box in `(arm, protected)` keys);
   with atomic geom entries the Link6 main box covers them, row tolerance FN=0. The old P0021--P0024
   1.19/4.18/5.18/18.62 mm were the **global** minimum (Link5/4 vs base_link), not the
   Link3-lidar pair; Link3-lidar is 42.3--52.9 mm and the 20 mm global false-safe rows are
   D0106/D0109/D0157/D0264. `safety.py` (sha `6e081e59...`) is unchanged. Verdict: single-env
   self-collision stability and local blocking pass; the 64-env validation subsequently passed
   under the current fixed initialization/control/test protocol (next paragraph), but **no PPO /
   reward-proxy replacement**, and the default deployment, USD and frozen assets are untouched.
   Evidence: `outputs/stage413/b/simple_collision_v2/validation_summary_v2.json`; rebuild:
   `assets/ranger_cr10_simple_v2/README.md`.

   **64-env + independent proxy patch (2026-11-07).** 64 env, fixed home init, 10 Hz control,
   explicit hold (`use_default_offset=False`, zero action is not hold), no terminations: hold
   worst base 32.0 mm/env 12 and arm 0.0093 rad/env 33; all reset base z 0.4071 m; partial reset
   8 envs leaves non-reset max 6.3 mm; motion/base no abnormal contacts; env 0 box block
   (0.4772 rad, +5.78 µm, step 75 `base_link↔cr10_Link2`) and env 1 Link3↔Link6 (0.2788 rad,
   +3.25 µm, step 104) reproduce; every env has self-collision true and 23 body-filtered prims;
   no non-finite/cross-env. Performance: RTX A6000, control 0.1689 s (1 env baseline 0.1641 s,
   +2.9%), physics estimate 8.44 ms, 379.0 env control steps/s (per-env 5.92 Hz), 7,581 physics
   steps/s, ~11.98 GB used, torch peak 0.0337 GB. **64-env physical pass.** The offline proxy union fix changed the
   v2 row counts to 61/10/20/251 tolerance and 148/39/42/113 margin; Link6 patch has no FN
   benefit and adds FP, so it is not adopted. Link3 patch wide removes all 20 fixed / 15 new
   row tolerance FN but adds 15 fixed / 3 new tolerance FP and 17 fixed margin FP (9 certified culled >=30 mm, 8 in 20-30 mm); tight
   patch still has 6 culled / 3 20-30 mm margin FP and leaves 1 fixed / 3 new FN. Under the
   A-only global scope, D0157/D0264 appeared as global margin misses; the B global check (next
   paragraph) shows both are confirmed by other active pairs, and D0109 is B-global safe. These
   were not B global FN. Proxy not accepted; no PPO, no `safety.py` replacement. Evidence:
   `outputs/stage413/b/simple_collision_v2/proxy_patch_summary.json`,
   `validation_64env.json`, `proxy_new_set.json`.

   **PhysX-consistent proxy and corrected per-pair/global labels (2026-11-07).** The 64-env
   physical test is recorded as **passed under the fixed initialization/control/test protocol**
   (64 env, home, 10 Hz, explicit hold, no randomisation/terminations), not extrapolated to random
   init/arbitrary actions/all scales. The proxy round started from the actual flat-USD collision
   prims: 30 colliders, 22 in the internal-arm-obstacle scope (6 base, 5 arm boxes, Link6 main +
   AG95 + D455, 8 fingers), 8 wheel/steering colliders explicitly out of scope. The collisions
   scope is authored in the **URDF link frame**, which is also the MuJoCo body frame; composing
   the USD rigid-body frame rotated the arm boxes by 90° and was rejected. The chassis now uses
   the actual unscaled `ranger_base_link` convex hull (175 hull points), not the old MuJoCo AABB.
   The generated proxy model is `ranger_cr10_simple_v2_physproxy.xml`; the physical USD/URDF are
   unchanged.

   Per-pair and global labels are now separate. B (actual collider shapes, exact GJK) gives fixed
   342 row tolerance **67/0/0/275**, margin **187/0/0/155**, global tolerance **259/0/0/83**,
   global margin **312/0/0/30**; new 71 row tolerance 14/0/0/57, margin 19/0/0/52, global
   34/0/0/37 and 49/0/0/22. B distance error is ≤7.2e-9 m (fixed) / ≤3.8e-9 m (new), and the
   union regression passes (Link6 11 atoms; main/AG95/D455/finger winners observed). A (original
   mesh, arm-lidar only) still has 21 tolerance / 42 margin fixed FN and 15/13 new FN; these are
   A-vs-B geometry differences, not B-vs-PhysX errors. A global-safe rows are **unknown**, not
   TN: fixed A margin confirms 190 unsafe / 152 unknown, new 30/41, 1800 replay 0/10800.

   The 78-row diagnostic set (rule saved first) covers the 42 A margin FN rows, Link6 subfamilies
   and 32 random arm-box/chassis rows across 0-30 mm bands: B pair tolerance 8/0/0/70, margin
   29/0/0/49; global B 66/0/0/12 and 75/0/0/3; 8 contacts agree; max non-contact error 8.7e-9 m.
   On the 1800 operating poses the reused A arm-lidar reference is all safe, while B global
   margin flags **691 poses / 4146 pair-steps**, all from the active non-adjacent
   `Link4↔Link6` pair (2.56-20.00 mm); global A is unknown there. Contact timing on two blocking
   paths: measured per-collider contact offset 0.5-8.70 mm, rest offset 0; actual first contact
   step 75/105, proxy contact-tolerance step 75/104, pair identity matches; no offsets changed.
   Performance labels corrected: 0.16885 s control, 8.4425 ms is amortised physics step (not
   kernel), GPU total 51.03 GB, process ~11.98 GB, torch allocator peak 0.0337 GB; 379.0 env
   control steps/s (5.92 Hz per env), 7,580.7 amortised physics steps/s; not PPO throughput.
   Decision: B proxy passes vs the frozen physical collider; A does not; no reward integration,
   no `safety.py` replacement, no PPO. Next round may prepare an independent training config that
   protects B; if A protection is still required, the 42/21 + 15/13 differences must be accepted
   or resolved first. Evidence: `outputs/stage413/b/simple_collision_v2/phys_proxy_summary.json`,
   `phys_proxy_eval.json`, `phys_targeted_set.json`, `phys_proxy_contact_timing.json`,
   `collider_proxy_map.json`; plan §38.

   **Independent B-distance reward and frozen-policy rollout (2026-11-07).** The independent
   `RANGER-CR10-TELEOP-SIMPLECOLL` now replaces only `arm_sensor_clearance` with
   `phys_proxy_clearance_penalty`: the frozen B shape table (22 relevant actual colliders, 44
   active pairs, Link6 11 atoms), quadratic margin formula, weight 2.0, 20 mm margin. The
   default teleop config, `safety.py`, USD and deployment assets are untouched. Interface
   checks: 44 pairs, unit m, contact 0, union-min, `(N,)` output on the asset device; failure
   is conservatively treated as contact and counted. `model_9999` loads frozen through RSL-RL
   (obs 117 = actor input 117, action 8, no normalization) and ran 64 env x 200 control steps
   with seed 42, actual terminations/startup-reset randomisation, one explicit reset: 0 NaN/Inf,
   0 query failures, 3 configured `base_contact` terminations, step time 1.425 s mean/P95
   1.600 s. Safety reward sum -2.906 (0.46% of negative reward magnitude); EE position error
   41.4 mm mean, orientation 0.0434 rad. Link4-Link6 is the closest pair in 99.97% of
   env-steps but is below 20 mm in only 79/12,800 (0.62%), with 0 contact; it contributes
   79.6% of the safety term while the safety term itself is 0.46% of negative magnitude. Keep
   the first-version 20 mm/weight 2.0; no filtering or geometry change. **Can prepare a short
   training run**; CPU proxy cost is the main expected training cost, not a correctness blocker.
   Evidence: `phys_reward_integration_summary.json`, `phys_reward_rollout.json`; plan §39.

   **Budgeted short PPO fine-tune on the independent SIMPLECOLL B reward (2026-11-08).** Started
   from `model_9999` with its compatible `agent.yaml`; 64 env, new seed 20261108, actual horizon
   24, 50 PPO updates, wall 1355 s (22.6 min), final `model_10048.pt`. Actor/critic/optimizer/
   iteration all loaded (optimizer 17 states; weights match), 76,800 env-steps, 388 episodes;
   actor 9/9 and critic 8/9 tensors changed, so gradients occurred. No NaN/Inf, no B query
   failures, no abort. Training losses value 2.385->1.075, entropy -5.8179->-5.8164, actual LR
   1e-5 (configured 5e-4 adaptive). Training B safety did not improve (per env-step -0.0171->
   -0.0223); Link4-Link6 <20 mm 47.0%, 0 contact; actual PhysX non-wheel contact 3/76,800
   env-steps. Same-protocol 64 env/200 step/seed 42 before/after: original vs candidate EE
   position mean 41.35 -> 43.52 mm, P95 106.59 -> 107.53 mm; orientation 0.04344 -> 0.04418 rad;
   safety sum -2.906 -> -3.171; Link4-Link6 <20 mm 79 -> 81; actual non-wheel contact 2/5 ->
   4/9 env-steps/body-events; terminations 3 -> 4 base_contact; 0 NaN/failures. **Training chain
   passed, benefit not established**; candidate slightly worse, differences small and not
   statistically reliable. Recommendation: stop and keep original `model_9999`; retain
   `model_10048.pt` as experiment only. If continuing, test one variable (actual LR 1e-5 vs
   configured 5e-4, or safety term weight) in a separate short comparison; do not auto-extend.
   Evidence: `physproxy_short_ppo_summary.json`, `phys_reward_eval_original.json`,
   `phys_reward_eval_candidate.json`; plan §40.

   **Why training Link4-Link6 <20 mm was 47% but the fixed evaluation was 0.62% (2026-11-08).**
   No new PPO. The training 47.0% is 36,087/76,800 env-steps over 50 updates x 64 env x 24
   steps, including every rollout step; per-update 35.7%-57.9%, first update 42.1%, first10
   45.0%, last10 45.9%. Both training and fixed evaluation use the same
   `_step_reward[:, arm_sensor_clearance] * dt` per env-step: training -0.01982 overall,
   fixed -0.000227; no unit mismatch. A matched-distribution frozen rollout (64 env, 200
   steps, seed 42, training 4-8 s command resampling/stage-3 box, training reset/startup
   randomisation, deterministic mean inference, corruption off, random initial episode
   lengths) reproduced the training behaviour: original 43.64%, candidate 43.96% (delta
   +0.32 pp), safety -0.017691 vs -0.017999 per env-step; identical initial digest, 200/200
   command digests and 12,800/12,800 paired commands. The fixed evaluation freezes the
   orientation at 0 deg; training command rotation is median 45.8 deg / P95 64.8 deg, and
   the <20 mm rate rises from 26.0% (0-30 deg) to 50.1% (45-60 deg) and 71.4% (>60 deg).
   A HOLD-like position (+/-0.05 m) and orientation (<=10 deg) slice has 0 samples in the
   12,800 training-distribution env-steps. **The 0.62% fixed result is a deployment-like
   narrow slice, not evidence of policy degradation; the original policy already had 43.6%
   under the training distribution.** LR read-only trace: checkpoint optimizer LR 5.0625e-5,
   candidate 1e-5; `PPO.load` does not restore `self.learning_rate` (stays 5e-4), and the
   adaptive KL branch lowered it to 1e-5 during the first update. KL is computed but not
   logged, so it cannot be reconstructed. Recommendation: make matched-distribution evaluation
   the primary safety metric and keep fixed HOLD/offset as a secondary slice; do not start new
   PPO. The LR restore issue is confirmed but should be a separate one-variable test. Evidence:
   `outputs/stage413/b/dist_explain/train_dist_original.json`,
   `train_dist_candidate.json`, `train_dist_comparison.json`,
   `RESULT_MANIFEST_DIST_EXPLAIN.json`; plan §41.

   **LR restore consistency fix and same-budget 50-update control (2026-11-09).** One new PPO
   run from `model_9999`, seed 20261108, 64 env, horizon 24, 50 updates, 1285.79 s, final
   `2026-11-09_22-14-55_physproxy_lr_sync_50/model_10048.pt`. The only behavior change was
   syncing the adaptive scheduler's internal LR to the restored optimizer LR after
   `runner.load`: checkpoint/live optimizer LR 5.0625e-5, scheduler before 5e-4, after
   5.0625e-5; one param group; optimizer momentum and actor/critic weights unchanged;
   `first_update_precondition_ok=true`. `config_diff` behavior and budget diffs were empty.
   LR/KL logging added without changing update order: first update started at 5.0625e-5,
   briefly rose to 7.59375e-5 at mini-batch 1, then dropped to 1e-5 by mini-batch 10; first
   update KL mean 0.01832, per-sample max 0.67287. Later updates had KL mean 0.01239-0.02061,
   LR oscillating 1e-5-2.25e-5 and ending at 1e-5. The old run has no KL log (missing; not
   reconstructed). First rollout was identical to the old run before the first update
   (return/step 0.8263, safety -0.01572, Link4-Link6 42.1%). Training behavior changed:
   new value loss was noisier (first10/last10 mean 5.914/11.542; 4 spikes >10, max 39.15)
   versus old 2.385/1.075 (1 spike, max 16.5); new-vs-old weight difference max/mean abs
   0.00531/0.00272 actor and 0.00577/0.00217 critic. No NaN/Inf, 0 B query failures, 380
   time_out + 5 base_contact, 385 episodes. Matched-distribution evaluation (64 env, 200
   steps, seed 42, deterministic mean, corruption off; initial digest equal and 200/200
   command digests equal): original 43.64% / old 43.96% / new 43.78% Link4-Link6 <20 mm;
   safety/env-step -0.017691 / -0.017999 / -0.017806; EE position mean 44.33 / 44.43 /
   45.22 mm; new has 1 actual non-wheel contact env-step / 2 body events, same as both
   baselines. **Restore problem fixed; training process changed; 50-update policy benefit
   still not established.** Keep `model_9999`; do not deploy the new candidate. If one more
   training run is attempted, the only option is a fixed-LR=5.0625e-5 single-variable control;
   otherwise stop this PPO direction. Evidence: `outputs/stage413/b/lr_restore/`,
   plan §42.

   **Atomic proxy failure propagation and 500-update SIMPLECOLL result (2026-11-10).**
   `reference_group_distance` now records atomic failures and returns `unknown` when any
   subquery fails unless another subpair confirms contact; the reward layer keeps its
   conservative distance-0 fallback and counts atomic failures. Four fault-injection cases
   pass; the reward-layer propagation check passes; the Link6 union regression still passes.
   Normal-query distances and the original baseline are unchanged (initial digest and 200/200
   command digests equal; max per-record difference 0.0). The fixed gripper check shows no
   gripper action, target 0 for the driven and seven mimic joints, reset transient 0.0326 rad,
   steady maximum 0.00878 rad, so the fixed AG95 proxy needs no calibration. A 500-update run
   from `model_9999` (64 env, horizon 24, seed 20261108) completed in 15,082.79 s (4.19 h),
   final `model_10498.pt`; checkpoint iteration = 9998 + new updates; checkpoints every 50
   updates including `model_10098` (+100), `model_10248` (+250), `model_10498` (+500). No
   NaN/Inf or B query failures; 3,860 episodes, base_contact 29 (0.75%), 27 actual non-wheel
   contact env-steps; 17 value-loss spikes >10 (max 48.36) were isolated. Matched-protocol
   evaluation: Link4-Link6 <20 mm 43.64% -> 43.76% -> 43.21% -> 42.95%, but safety/env-step
   -0.017691 -> -0.018120 -> -0.018733 -> -0.018336, EE position mean 44.33 -> 45.97 -> 48.78
   -> 49.79 mm, orientation mean 0.06772 -> 0.07303 -> 0.08301 -> 0.08086 rad. Tracking mean
   and safety worsened while the alarm count fell; position P95 improved, so this is a mixed
   tradeoff, not a gain. **Training chain and engineering fix passed; policy benefit not
   established.** Stop at 500, do not run 1000, do not run the two-seed holdout (no candidate
   qualified), keep `model_9999`. Evidence: `outputs/stage413/b/long_ppo/`, plan §43.

   **B safety weight=0 single-variable ablation (2026-11-16).** RewardManager skips zero-weight
   terms, so the training script queries the B proxy before reset in `reward_manager.compute`,
   records a reference-weighted shadow metric (same formula/margin/weight=2) outside PPO, and
   writes per-step actual reward, actual B contribution 0, shadow B, all 44 pair distances,
   alarms, contacts and atomic failures. Interface check: first rollout Link4-Link6 <20 mm 647,
   same as weight=2; shadow B -24.143427 vs weight=2 actual -24.143426; 0 B failures. The 500
   new updates from `model_9999` completed in 17,848.1 s (4.96 h), final `model_10498.pt`,
   checkpoints every 50; 3,893 episodes, time_out 3818, base_contact 75 (1.93%), actual
   non-wheel contact 50/768,000 env-steps, 0 NaN/Inf/B failures. Training shadow B/env-step
   first10/last10 -0.02124 -> -0.01906 (weight=2 actual -0.02118 -> -0.01782); Link4-Link6
   46.7% -> 45.9% (weight=2 46.7% -> 45.1%); value-loss spikes 45/500 >10 (max 85.08).
   Matched evaluation at +100/+250/+500: original Link4-Link6 43.64%, safety -0.017691, EE pos
   44.33/161.09 mm, orientation 0.06772/0.20134; weight=2 +500 42.95%, -0.018336,
   49.79/152.35 mm, 0.08086/0.20542; weight=0 +500 46.48%, -0.021341, 46.47/136.24 mm,
   0.07615/0.21449. weight=0 tracking is better than weight=2 but safety is worse; both
   fine-tuned groups have worse tracking mean/orientation than original, so B is not the sole
   cause of tracking degradation. **No candidate; keep model_9999.** Protocol caveat: weight=0
   stage command digest is only 2/200 because baseline/weight2 had a base_contact at step 2 and
   weight=0 did not, shifting command RNG; initial state is equal but later commands are not
   strictly paired. Next step should fix evaluation-side termination/command replay before
   another reward ablation. Evidence: `outputs/stage413/b/weight0/`, plan §44.

   **Fixed external-command evaluation protocol (2026-11-17).** No PPO. Built a
   policy-independent command plan from `(eval seed, env id, global step)` with 4--8 s ee and
   velocity epochs, stage-3/replay box and standing fraction; reset no longer resamples commands;
   per-env reset events use `eval_seed*1000003 + env_id*7919 + reset_count*104729` and restore
   global RNG, so one env's termination cannot change another env's command/reset. Reward, B
   distance, tracking error and actual contact are captured before reset. Short validation:
   4 env/30 steps, forced reset env 0 at step 5; 30/30 commands matched plan, cache cleared,
   other env state unchanged, reset command digest matched plan. Six formal rollouts (3 policies
   x seeds 42/43, 64 env/200 steps, weight=2 eval) all have equal initial digest, equal plan hash
   and 200/200 step command digests within each seed. Robust result: both fine-tuned +500 policies
   still have worse EE position mean/orientation mean than original (aggregate original
   36.40 mm/0.06449 rad; weight2 41.96/0.07687; weight0 42.45/0.07292); position P95 is slightly
   better. Safety differences are small and direction-inconsistent (aggregate safety/env-step
   -0.020117/-0.020049/-0.020031; seed42 fine-tuned worse, seed43 slightly better), so the old
   weight0 "tracking better, safety worse" claim does not hold. All fixed rollouts had 0 actual
   non-wheel contacts, 64/64 timeouts, 128 resets, 0 NaN/B failures. **No candidate; keep
   model_9999.** Old weight0 cross-policy comparison is marked as not strictly paired. The
   `arm_deviation` hypothesis suggested here was tested in the next entry and is **not**
   supported as the single next ablation. Evidence:
   `outputs/stage413/b/fixed_eval/`, plan §45.

   **Attribution of the fine-tuning tracking loss: reward terms and phases (2026-11-18).** No
   PPO, no reward deletion. The six fixed-command rollouts were re-run with all 15 active reward
   terms recorded (weight x dt per env-step plus raw term value) and a fixed phase split
   (`reset_transient` = episode_length <= 10, `switch` = min command age <= 5, `hold` = rest;
   priority reset > switch > hold). Term sum vs actual total reward: max abs difference 5.72e-5,
   max relative 4.67e-9. Results (two-seed means; per-seed tables are in the artifact): the
   fine-tuned policies have **lower same-protocol total reward** than original (0.96296 vs
   0.95525 weight2, 0.95579 weight0; -0.00770 / -0.00717 per env-step). Loss composition
   (weight2): orientation tracking 53.9%, position tracking (both terms) 30.1%, base velocity
   tracking 16.0%. Gains offset only 16.0% / 6.2% of the negative total, and consist of
   arm_deviation +0.000855 / +0.000366, dof_torques_l2 +0.000364 / -0.000050, dof_acc_l2
   +0.000135 / -0.000218, action_rate +2.8e-5 / +4.2e-6, joint_power +1.8e-5 / +2.0e-6, safety
   +6.8e-5 / +8.6e-5. Error sits in **hold**: position 24.86 -> 30.92 / 31.88 mm and orientation
   0.0473 -> 0.0611 / 0.0563 rad, worse in both seeds, carrying 82.9% (weight2) / 87.6%
   (weight0) of the excess position-error mass; switch and reset are a small remainder, so this
   is a persistent bias, not a switch-response or reset-transient problem. Error grows with
   command magnitude for every policy and the fine-tuned ones are worse in every bin.
   `arm_deviation` gains correspond to a real but small change (sum|q-q_default| 3.264 ->
   3.179 / 3.227 rad), worth 11% / 5% of the net loss, so it is **not** supported as the single
   next ablation. Remaining untested confounder: the fine-tune also changed the physical
   environment (self-collision ON, box geometry, margin 20 mm vs the original 15 mm), which is
   consistent with a persistent hold-phase bias. **Stop the fine-tune branch; run one
   cross-environment discriminator with no training** (fine-tuned checkpoints evaluated in the
   original teleop environment, tracking only). Evidence:
   `outputs/stage413/b/attribution/FINAL_REPORT_ATTRIBUTION.json`,
   `attribution_summary.json`, `config_diff.json`; plan §46.

   **Baseline published, cross-environment control done, experiment dirs cleaned (2026-11-18).**
   Published `model_9999` as `models/ranger_cr10/{model_9999.pt,params/agent.yaml,README.md}`
   with SHA-256 `94ffb7af2f9d0d8864920fb2a38f799938f2b7afffe8c7a75a1050057a5d7ce5`
   (5,125,429 B), annotated tag `ranger-cr10-model-9999` on commit `6772068`, and a verified
   remote round-trip. Because the LFS batch endpoint is unreachable from this machine, `models/**/*.pt`
   is stored as a regular Git object (documented exception in `.gitattributes` plus a
   `check-added-large-files` exclusion for `^models/`). Cross-environment control: same three
   policies in the original teleop env (`RANGER-CR10-TELEOP-WBC`, mesh asset, self-collisions
   off, 15 mm term) and in v2, same pre-generated plan (plan hashes and 200/200 step digests
   identical; `initial_digest` identical across assets, so no cross-asset initial-state
   difference). Hold-phase increments vs the same environment's `model_9999`, two-seed means:
   weight2 +6.062 mm / +13.733 mrad (v2) vs +6.068 mm / +13.739 mrad (teleop); weight0
   +7.015 / +8.991 vs +7.033 / +8.995; v2 minus teleop below 0.02 mm and 0.006 mrad.
   **The tracking degradation is environment-independent**, so the §46.6 physics confounder is
   excluded and the branch is closed: adopt `model_9999` + v2 as the simulation baseline for the
   fixed-gripper / D455 observation validation. Cleanup: measured `logs/` 1.3 GB and `outputs/`
   473 MB, found the largest items are evidence and kept them; deleted 15 unreferenced interface
   smoke/diagnostic run dirs (~75 MB; run dirs 75 -> 60) and two temporary wrapper scripts; left
   `2026-10-29_20-04-13_stage45j_hy_test` (5.0 MB) in place as purpose-unclear for the user to
   decide. Evidence: `outputs/stage413/b/cross_env/cross_env_table.json`; plan §47.

   **§47 wording corrections and the D455 fixed-view protocol (2026-11-19).** Corrected three
   §47 statements without re-running anything: (a) the remote tag fetch's SHA-256 check and the
   local-copy load test are now recorded separately, with the note that `params/agent.yaml` is
   needed only by the script loaders, not by `OnPolicyRunner.load()`; (b) the cross-environment
   claim now separates the **increment** difference (<=0.02 mm / 0.006 mrad, the decision
   quantity) from the **absolute-error** difference (<=0.036 mm / 0.085 mrad, also small but
   larger, previously conflated with the increment); (c) the cleanup count is 15 directories and
   ~75 MB, not 14 / 61 MB, with two temporary scripts removed and run dirs going 75 -> 60.
   Prepared, but did **not** execute, the D455 fixed-view observation check: the sim has no camera
   sensor (the D455 exists only as a collision box), so the new script adds an in-memory RGB
   camera on the v2 URDF's `d455_color_optical_frame` (Link6 -> gripper_base_link -> d455_link ->
   d455_color_frame -> optical; ros convention), 640x480 with f = 372 px, plus three temporary
   0.06 m markers placed on each view's expected optical axis at 0.35 m. Views (front / side /
   top) and all acceptance thresholds were fixed before any run (plan §48). **No per-view result
   table exists**: the session's command channel refuses all execution (auto-mode safety check
   unavailable), so Isaac and Python could not start; the script is untested and may need one or
   two API fixes on first run. Nothing was committed for this entry.

   **D455 fixed-view observation executed (2026-11-19).** Three implementation bugs fixed without
   changing the protocol: `AssetBaseCfg` resolves to `XformPrimView` here (use `set_world_poses`
   plus `_sync_usd_on_fabric_write`); a marker with `rigid_props` has its transform pushed back
   to the init pose every step by PhysX (visual-only markers now); and colour matching by
   distance to the nominal RGB missed a correctly placed marker under scene lighting (switched to
   channel dominance). Mount self-check: a probe on the measured optical axis images at
   (321, 240) with a 71 px extent, the mount-chain **predicted** axis lands at (321, 238), and the
   reversed probe is absent — the chain and the `convention="ros"` conversion are correct.
   Results with `model_9999`, 1 env, 6-step arrival, 60-frame hold: target visible 60/60 in all
   three views; EE position error 16.5 / 11.3 / 8.3 mm; camera axis error 0.60 / 0.93 / 0.38 deg;
   mount self-consistency 4.82 mm; 0 terminations, 0 contacts, 0 NaN. Pre-registered pixel
   criterion **fails**: mean offset 33.7 / 30.4 / 90.8 px (A1, world-fixed target) and
   21.1 / 56.9 / 71.6 px (A2, target re-registered at hold start). Decomposition: at hold start
   the aim is 15.1 / 8.1 / 15.9 px and residual jitter is 1.2 / 6.0 / 7.3 px, while the target
   moves 9.5 / 59.2 / 74.4 px across the 6 s window; base yaw drift is 0.25 / 3.15 / 2.53 deg and
   base translation 4.8 / 16.2 / 12.2 mm, which at 0.35 m predicts most of it. So the failure is
   **station-keeping during the hold, not the camera**: the arm holds the pose but the chassis
   yaws and translates, and the view slides. Recommendation: re-test with a 1-2 s window and
   measure base yaw/position hold error under a zero velocity command before adopting this as the
   VLN observation baseline; do not relax the 20 px threshold. Evidence:
   `outputs/stage413/b/d455_views*/`; plan §48.

   **D455 short-window re-reading and the source of the top-view slide (2026-11-20).** Two
   offline additions to section 48, no new training. (a) The existing hold records were re-sliced
   into fixed prefixes (1 s = 10 frames, 2 s = 20) with the pre-registered thresholds; A1 has no
   passing view at any window (front 31.8/32.9/33.7 px mean, side 11.6/21.5/30.4 with std(u)
   9.71/14.98/11.62, top 63.8/71.6/90.8), while A2's front passes only at 1 s (19.4 px, std
   3.14/0.80) and is 20.4 px at 2 s, i.e. a fail. Front in A1 enters already 26.1 px off centre,
   side enters aligned (8.1 px) and slides at about 42 px/s, top does both. Independent
   recomputation by four workflow agents reproduced every cell and found no discrepancy; the
   critique caught two real problems in the earlier prose: the 60/40 "chassis explains it"
   figure was an order-of-magnitude projection presented as an apportionment, and A1's yaw
   column was a `0.0` default rather than a measurement. Both are now fixed: the analyzer emits
   `null` when `base_yaw_deg` is absent (regenerated all three decompositions). (b) A detailed
   re-run of the same seed and view order recorded per-frame chassis pose, D455 optical-frame
   pose and target pose for `top` only. It reproduces A1 to 0.03 px, confirms no marker re-place
   (`marker_replaces_in_hold = 0`, target world pose unchanged), and separates the arrival
   decision (step 6) from the first hold frame (step 7). Four-way reprojection of the fixed
   target: of the detected 46.27 px first-second motion, rotation about the chassis origin
   accounts for 43.34 px (dyaw -1.69 deg in the first second, -2.53 deg at 6 s, with the camera
   on a ~1.07 m lever), chassis translation 6.86 px, camera-relative-to-chassis (arm) 2.08 px,
   interaction 0.34 px; residual 2.06 px. Over 6 s the same split is 61.27 / 9.57 / 2.10 / 0.47
   with a 2.29 px residual. The projection matches the detection frame by frame (RMS 2.18 px,
   max 2.62 px over 60 frames), and the cube's 3D centre sits a constant 17.5 px from its
   silhouette centroid. **Priority: chassis yaw hold after arrival, not the camera mount or the
   arm.** The earlier 1.06 px/mm and 6.5 px/deg scales are valid only for translation
   perpendicular to the optical axis; yaw about the base origin is ~3x stronger here. Next step
   is an isolated yaw-hold test under a zero velocity command; `side` stays deferred. Evidence:
   `outputs/stage413/b/d455_views_detail/`, `d455_views/d455_short_windows.json`; plan
   §48.7-48.9.

   **Deployment zero-velocity filter vs unfiltered, on the D455 top view (2026-11-21).** The
   evaluation entry now has `--deploy-filter`, wired in the same order as
   `ranger_cr10_deploy.py` (deadband the command -> policy observes the deadbanded value ->
   `filter_action` -> sim step), reading `mujoco/deploy/deploy_mujoco/ranger_cr10/config.yaml`
   (`vx_deadband=0.02`, `wz_deadband=0.02`, `lock_output=true`, `hysteresis=0`). Two closed-loop
   frozen-inference runs share the same top reset state (base `[-0.389, 0.364, 0.407]`, joint
   digest `1e690da2...`), the same zero upper command, and the same re-used target world pose
   `[-1.1931, 1.4328, 0.769]`; the OFF arm reproduces the historical A1 readings (entry 31.74 px,
   first-second image move 46.26 px, first-second yaw -1.689 deg, arrival step 6, visible
   60/60). With the filter: first-second image move 46.26 -> 9.58 px (-79%), six-second
   69.66 -> 14.52 px, first-second yaw -1.689 -> -0.002 deg, six-second -2.531 -> -0.336 deg;
   the controller receives wz = 0 on all 60 hold steps (raw action peaks at 0.121 and is zeroed),
   wheel and steering targets are exactly 0.0, and the six arm actions are bit-identical before
   and after filtering. All three windows now pass the original criteria: 1 s mean 15.4 px with
   std 1.42/3.18, 2 s 12.8 with 1.65/4.52, 6 s 7.7 with 3.41/3.46; EE tracking is unchanged
   (8.3 -> 8.0 mm). The remaining limiter is the **entry aiming offset** (16.2 px at the first
   hold frame, 81% of the 20 px budget at 1 s) rather than drift, so the single next step is to
   reduce that initial aim, not to chase yaw. Residual noted, not explained: with wz locked the
   chassis still translates ~20 mm (yaw only -0.34 deg/6 s) and one wheel reads 2.4 rad/s while
   its velocity target is exactly 0.0 (the other three ~0.02). Evidence:
   `outputs/stage413/b/d455_cmp_{off,on}/`, `filter_comparison.{json,png}`; plan §48.10.

## Known minor documentation drift (verify before editing docs)

Recorded because it misleads edits; neither item changes runtime behavior.

- `PROJECT_INTRO.md` §6 says "所有 8 个机器人"; `README.md` and `PROJECT_INTRO.md` §3 both say
  7 platforms.
- `PROJECT_INTRO.md` §5.5 lists a reward term `arm_torques_max` (−5e-5), but the completed runs log
  `Episode_Reward/arm_deviation` and no `arm_torques_max` tag exists in any run.

   **Three-view D455 baseline reached with the deployment filter (2026-11-21).** `front` and
   `side` were re-paired against `model_9999` + v2 + `--deploy-filter`, each on its own A1 world
   target from the earlier OFF run, with a shared preset marker orientation (identity) because the
   old records did not store the cube quaternion; `--marker-world` now selects the target by view
   name and fails loudly when the view is missing, and records the read-back position and world
   quaternion. Both arms start from the recorded historical resets (`front` `d495e2bc22`, `side`
   `a8be113ac9`). With the filter every view arrives at step 6 with 60/60 visible and passes all
   three windows: `front` 1 s 9.0 px (std 0.87/2.16), 6 s 5.5 (2.35/1.62); `side` 1 s 17.2
   (3.13/0.95), 6 s **19.8** (1.78/0.66); `top` 1 s 15.4 (1.42/3.18), 6 s 7.7 (3.41/3.46).
   First-second image displacement is 7.2/10.2/9.6 px, against 8.3/33.9/46.3 unfiltered. This
   configuration is now the **measured three-view simulation observation baseline**; the
   fixed-view observation round is closed. Known margin, kept for later: `side`'s six-second mean
   is 0.2 px under the 20 px limit and slowly grows (17.2 -> 18.7 -> 19.8), passing on spread
   rather than on centring; the 9.6-16.2 px entry offsets are aiming errors, not drift; 24-33 mm
   of chassis translation remains. Evidence: `outputs/stage413/b/d455_fs_{off,on}/`,
   `d455_three_views_summary.json`; plan §48.11.

   **Continuous drive -> park -> observe run: completed, `top` misses by 0.7 px (2026-11-22).** New
   entry `validate_d455_continuous.py` resets once and runs settle -> drive (vx 0.15 m/s, 1.0 s) ->
   turn (wz 0.25 rad/s, 0.6 s) -> park -> front/side/top with 6 s holds, 230 steps in total, no
   termination and no contact events. The plan mode fixes the world targets from the planned
   parking pose before the evaluated run; the actual park lands 9.5 mm / 0.75 deg away (including a
   0.70 deg roll the pure-yaw plan did not model). The deployment filter behaves per phase: drive
   and turn commands pass the deadband unchanged (0.150/0.250), park and observe are locked to
   zero on every step, and the six arm actions are bit-identical before and after ``filter_action``
   throughout. All three views arrive (steps 40/105/170) and stay visible 60/60; front passes with
   12.7/11.6/10.5 px and side with 7.6/7.7/7.7, but top reads 19.1/19.4/**20.7** px, so the 6 s
   mean exceeds the 20 px criterion by 0.7 px. The chassis moves at most 2.7 mm during any hold and
   the projection matches detection within 1.5 px, so this is a static aim offset (parking error
   plus arm steady state), not sliding: top moves 10.8 px in its first second and only 2.9 px more
   over the remaining 5 s. The single next direction is to close the parking loop (9.5 mm /
   0.75 deg down to ~2 mm / 0.1 deg) with everything else unchanged. Offline, the three-view
   summary now requires all three views present, arrived and with complete 1/2/6 s windows, and the
   translation metric is renamed `max_offset_from_reset_mm` with a separate
   `max_offset_from_first_hold_mm`. Evidence: `outputs/stage413/b/d455_cont_{plan,full}/`; plan
   §48.12.

   **Stage 4.14: the tool workspace can be raised to +0.80 m, and the high training config is
   ready (2026-11-23).** Question: with the default TCP, X/Y and tool attitude held, can the tool
   go +0.80 m up, and if so what should PPO sample? `check_high_reach_080.py` (new) answers the
   mechanics; no training was run. Continuous IK from the default posture to +0.80 m in 1 cm
   steps converges every step (final residual 1.1e-7 m / 3.8e-8 rad), with joint-limit slack
   >= 0.472 rad, smallest Jacobian singular value 0.168 and condition number <= 12.3, and the
   largest DLS step 1.2e-3 rad -- no branch jump, no singularity. The measured ceiling on the
   same X/Y and attitude is **+0.89 m** (first failure at +0.90, 4.3 mm position residual).
   MuJoCo's convex-hull model gives a minimum clearance of 3.6 mm at +0.80, owned by
   `Link3 <-> Link5`; no step has a contact and the gripper/D455/lidar/base are never the
   binding pair. The fine triangle-mesh reference puts that pair at **20.9 mm** at +0.80
   (default 31.6 mm, +0.40 31.6 mm, +0.60 31.7 mm; Link4/Link6 24.9 mm throughout), so the hull
   is conservative here by ~17 mm. The hull is *not* uniformly conservative: at y=0, yaw -15 deg
   the hull reports 10.5 mm while the mesh is 1.68 mm, which is why the sampled box is drawn
   from measured targets rather than from the hull alone.
   The binding constraint at +0.80 m is not reach but the X/Y/attitude corner: the original 4.10
   footprint (x -0.15..+0.40, y -0.40..+0.10, pitch -30..+45, yaw +-60) is partly unreachable
   there (e.g. x +0.20, y -0.20 misses by 31.7 mm; pitch +15 is unreachable; yaw -30 hull-contacts
   and yaw +30 has 1.0 mm of hull clearance). The measured band used in the config is **x
   -0.15..+0.10, y -0.40..-0.10, z +0.40..+0.80, roll +-45 deg, pitch -30..0 deg, yaw +-15 deg**:
   159 of 160 uniform samples are continuously reachable (99.4%), all with positive hull
   clearance (min 7.3 mm, p05 18.6 mm), and the worst sampled configuration is 27.3 mm on the
   fine mesh. Config: `workspace_limits.HIGH_BOX_410`, `teleop_high_env_cfg.py`,
   registration `RANGER-CR10-TELEOP-HIGH`, and a separate PPO runner cfg
   (`RangerCr10TeleopHighPPORunnerCfg`, experiment `ranger_cr10_teleop_high`) whose actor/critic,
   hyper-parameters and 8-D/117-D interface are inherited unchanged. The original 4.10 box
   remains 30% of every resample (`replay_ratio` unchanged, now drawn from `TARGET_BOX_410`);
   the 4.8 reach table is not used because it stops at +0.55. Short functional tests: in Isaac
   Lab, feeding the continuous-IK joint targets through the real action term holds +0.80 m with
   13.4 mm mean TCP error, of which 10.4 mm is vertical gravity droop, 0.0076 rad maximum joint
   tracking error, 0.0165 rad (0.94 deg) orientation error and <=0.12 mm TCP spread over 6 s,
   with zero terminations and zero non-wheel contacts; the frozen `model_9999` at the same
   command reaches only 114.2 mm (vertical -64.6 mm, orientation 0.108 rad) and creeps the base
   188 mm, i.e. the current policy does not cover the new band. The env smoke test confirms
   8-D actions, 117-D policy observations, 30.9% replay outside the high box (all inside the
   4.10 box), no NaN and no termination. A 2-iteration resume functional test from `model_9999`
   (8 envs, weights only) completed in 10 s, removed nothing, and created its own
   `logs/rsl_rl/ranger_cr10_teleop_high/2026-11-23_20-32-56_high_smoke_2it/`; the baseline run is
   reachable there through the `baseline_model_9999` symlink. **Verdict: +0.80 m is
   kinematically reachable with a collision-free continuous path and mechanically holdable; the
   recommended sampling range is the measured box above, and `model_9999` must be retrained to
   use it.** No long PPO run was started. Evidence: `outputs/stage414_high/high_reach_080.json`, `high_hold_ik.json`,
   `high_hold_policy.json`, `high_env_smoke.json`; plan section 49.

   **Stage 4.14 preview: pulling the default TCP back 0.20 m is kinematically exact but
   self-colliding (2026-11-23).** Requested target `(0.6998, -0.0999, 0.3727)` m, i.e. base
   −X 0.20 m from the default, with Y/Z and the gripper/D455 attitude held. IK reaches it
   exactly (`q = [0.5549, 0.7139, -2.7161, -1.1398, -1.0161, 0.0002]` rad; position residual
   1.6e-7 m, orientation 3e-6 deg; nearest-to-default multi-start returns the same q; all six
   joints inside limits with the smallest slack 0.144 rad at joint 3). It is **not physically
   feasible**: the `Link2 <-> Link5` triangle meshes intersect (fine reference, status
   `exact`, `intersects = true`; MuJoCo reports the same pair at −20.3 mm). Only one IK branch
   exists (300 random restarts converge to the same configuration). The 1 cm boundary sweep
   along the same branch: −0.15 m 31.9 mm fine, −0.16 m 21.1 mm, −0.17 m 10.7 mm (last clear
   step), −0.18 m 0.46 mm (tangent, the last collision-free 1 cm step), −0.19/−0.20 m intersect.
   With the training safety margin of 15 mm, the largest supported pullback is **−0.16 m**
   (21.1 mm). Both poses were rendered from
   identical cameras in the deployment MuJoCo model (side/top/oblique, chassis footprint
   outlined in the top views, red/blue overlay, contact sheet) and saved with joints,
   clearances and the footprint comparison in
   `outputs/stage414_high/initial_pose_xminus020_preview/`. The gripper still protrudes 290 mm
   in front of the chassis footprint at the default and 90 mm after the pullback; the D455
   250 mm / 50 mm. No default joint, TCP constant, workspace/training config, checkpoint or
   previous +0.80 result was modified; no PPO was started. Evidence: `metrics.json`,
   `pullback_sweep.json`, `README.md`; script `preview_initial_pose_xminus020.py`.

   **Stage 4.14 preview follow-up: raising the TCP 5 cm clears the pullback collision
   (2026-11-23).** Keeping the 20 cm base −X pullback, the Y coordinate and the tool attitude,
   a 5 cm lift gives `q = [0.554908, 0.778498, -2.636519, -1.284038, -1.016092, 0.000153]` rad,
   TCP `(0.69978, -0.09989, 0.42268)` m (residual 1.1e-7 m / 2.7e-6 deg), joint slack 0.223 rad,
   and **22.54 mm** fine-mesh clearance at `Link2-Link5` (hull 17.38 mm, conservative), i.e.
   above the 15 mm training margin. The height sweep at x = 0.70 m: +0.00/+0.02 m intersect,
   +0.03 m 6.80 mm, +0.04 m 14.71 mm, **+0.05 m 22.54 mm**, +0.10 m 61.47 mm. Raising only the
   height at x = 0.90 m is always clear but does not change the forward reach. Footprint is
   unchanged in x/y: gripper 89.9 mm and D455 49.5 mm beyond the chassis projection. Renders
   (same cameras and model as the first preview) are in
   `outputs/stage414_high/initial_pose_xminus020_zplus050_preview/`; no default, config,
   checkpoint or +0.80 m result was modified. Evidence: `metrics.json`, `README.md`.

   **Stage 4.14 preview decision: selected initial pose = TCP (0.6998, −0.0999, 0.4727) m
   (base −X 0.20 m, +Z 0.10 m) (2026-11-23).** The operator chose the +10 cm lift. Continuous IK
   from the default posture gives `q = [0.554909, 0.814325, -2.553816, -1.402567, -1.016091,
   0.000153]` rad with 8.0e-8 m / 2.7e-6 deg residuals, joint slack 0.306 rad and 27.5 Jacobian
   condition number; all six joints inside limits. MuJoCo hull minimum is 18.55 mm (the constant
   Link1–base_link mount gap); the fine triangle-mesh minimum is **24.88 mm** on `Link4–Link6`,
   and the pair that blocked the unraised pullback, `Link2–Link5`, is 61.38 mm. Two IK branches
   exist: the continuous/nearest one above, and an elbow-down mirror
   `[0.555, -1.521, 2.554, 2.108, -1.016, 0]` with 0.049 rad slack whose Link2 intersects the
   lidar by 31.1 mm; a policy starting at the default posture follows the clear branch. Footprint
   is unchanged in x/y: gripper 89.9 mm and D455 49.5 mm in front of the chassis projection
   (default 289.9 / 249.5 mm). Renders (same model, EGL, identical cameras) are in
   `outputs/stage414_high/initial_pose_xminus020_zplus100_preview/`. Separately, the independent
   review of the original −0.20 m preview confirmed all numbers and the single-branch claim, and
   corrected the margin recommendation: the largest pullback with the 15 mm margin is **−0.16 m**
   (21.1 mm), not −0.15 m; the last collision-free 1 cm step is −0.18 m (0.46 mm tangency). The
   preview script now generates the sweep itself (`--sweep`), records the IK branch count and
   distinguishes collision / below-margin / clear, and the −0.20 m artifacts were regenerated
   with it. No default joint, TCP constant, workspace/training config, checkpoint or +0.80 m
   result was modified; no PPO, no commit.

   **Stage 4.14b: the selected new initial pose cannot raise +0.80 m safely; the Pitch
   expansion is blocked (2026-11-23).** Applied the operator-selected default
   `NEW_DEFAULT_Q = [0.554909, 0.814325, -2.553816, -1.402567, -1.016091, 0.000153]` rad
   (TCP 0.6998, −0.0999, 0.4727 m; orientation identical to the old default to 3e-5 deg) in
   an in-script Isaac override: the asset `default_joint_pos` matches it exactly, the reset
   uses joint scale 1.0 (the inherited 0.5–1.5 scaling would leave the safe branch), the
   post-reset gravity sag is at most 0.0105 rad (TCP 7.64 mm low), with no contacts or
   terminations. The straight continuous Cartesian path to z = 1.2727 m converges exactly
   (8e-8 m), with sigma_min 0.072, condition number <= 27.4 and >= 0.323 rad joint slack, but
   `Link3 <-> Link5` fails: the fine-mesh clearance is 19.29/17.36/15.38/13.36 mm at
   +0.48/+0.50/+0.52/+0.54 m, 7.66 mm at +0.60, 0.19 mm at +0.68, and intersects from
   +0.70 m. The MuJoCo hull is conservative below that (hull negative from ~0.54 m while the
   mesh is 13 mm) but agrees above +0.70. **Maximum safe height from the new pose: 0.52 m
   with the 15 mm margin; 0.68 m collision-free (0.19 mm, unusable); +0.80 m is not safe.**
   Cause: the new default starts 10 cm higher, so +0.80 m is z = 1.2727 m and the arm folds
   Link3 into Link5; even the old absolute top (z = 1.1727 m, +0.70 m from the new default)
   intersects. 300 restarts find a second IK branch at +0.80 m with 24.9 mm fine clearance
   (`q = [0.55, -0.38, 0.57, 2.95, -1.02, 0]`), but it is not reachable continuously from the
   new default and was not accepted. Isaac holds: +0.80 m 2.53 mm mean position error
   (max 4.43), −2.20 mm vertical, 0.0059 rad orientation, 0.0044 rad joint tracking; +0.52 m
   5.00 mm mean, −4.91 mm vertical, 0.0086 rad tracking; both stable, but self-collisions are
   off in that env and the fine-mesh result is the authority. D455 optical axis measured from
   the actual URDF chain: positive pitch maps 1:1 to depression (0.02/10.02/15.02/20.02/
   30.02/45.02/60.02 deg at 0/10/15/20/30/45/60 deg), so a downward view is possible, but the
   Pitch range was **not** expanded because the height gate failed. Per the task's failure
   rule the high training config and range were not modified: `NEW_DEFAULT_Q`,
   `NEW_DEFAULT_TCP_POS` and the absolute-target-preserving `REPLAY_BOX_NEW` are staged in
   `workspace_limits.py`, the current high config still uses the old pose, and its box plus
   the 4.8 reach table are invalid for the new pose. No PPO smoke, no commit. Evidence:
   `outputs/stage414_high/new_default_high_pitch/`; scripts `check_new_default_reach.py`,
   `check_new_default_isaac.py`.

   **Stage 4.14c: an X+pitch route reaches +0.80 m, but only with the D455 looking up; the
   downward view is safe only below +0.70 m (2026-11-23).** Kept the selected new default
   pose. Continuous DLS paths from it, fine-mesh checked at 15 mm along every sample:
   **X +0.20 m and Pitch −15° reaches +0.80 m** (target 0.89978, −0.09989, 1.27268), final
   joints [0.2307, 0.0173, −0.6890, −2.2016, −1.3483, −0.0607], fine minimum **24.79 mm**
   (Link4–Link6; Link3–Link5 above it), hull minimum 5.10 mm (conservative), joint slack
   0.1996 rad, sigma_min 0.079, condition number <= 25.0; X +0.25/+0.30/+0.35 with the same
   pitch also pass (fine 24.79). The D455 then points **14.98° up**. Pitch 0° at +0.80 m has
   no IK solution (60 restarts); Pitch +15/+30/+45° exist only in a far base-yaw branch
   (q1 ≈ −3.6…−3.85, slack 0.069–0.240), and the joint-space connections tried reach only
   9.22 mm (default → branch) and 10.10 mm (safe high pose → branch), below the 15 mm
   margin: **no safe downward +0.80 m route found**, not proven impossible. The downward
   view is safe lower: Pitch +30° up to +0.60 m (endpoint 30.09 mm, path min 19.35; +0.65
   unreachable) and Pitch +15° up to +0.70 m (endpoint 25.94, path min 17.87; +0.75
   unreachable), with path minima 22.85/24.35 mm at +0.40/+0.50 m. D455 depression equals
   pitch (15.02°/30.02° at +15/+30). Isaac holds: +0.80 m/X+0.20/Pitch−15 10.41 mm mean
   (max 12.02, vertical −7.91, 0.0071 rad joint tracking, spread <=0.22 mm); +0.50 m/X+0.30/
   Pitch+30 13.28 mm (max 15.54, vertical −11.45, 0.0088 rad, spread <=0.31 mm); both
   stable, self-collisions off in the env. Suggested position-dependent envelope: +0.40–
   +0.60 m with Pitch to +30°, +0.60–+0.70 m with Pitch to +15°, +0.70–+0.80 m only Pitch
   −15° (camera up); Y default, roll/yaw not re-validated. The high training config, its
   box, the reach table and all prior evidence were left unchanged; no PPO. Evidence:
   `outputs/stage414_high/route_search_080/`; scripts `search_high_route.py`,
   `check_new_default_isaac.py`.

   **Stage 4.14d: new default pose integrated into the +0.60 m high experiment; Pitch +30
   verified through execution (2026-11-23).** The independent high config now deep-copies the
   articulation config, sets the arm init joints to `NEW_DEFAULT_Q` (TCP 0.6998, −0.0999,
   0.4727 m; 0.873 m above the floor after the 7.6 mm sag), sets the command term's default TCP
   to the same position (quaternion unchanged), fixes the reset joint scale at 1.0 so a reset
   cannot leave the safe branch, drops the invalid 4.8 reach table, and samples
   `HIGH_BOX_060`: X 0.00..+0.20, Y −0.30..−0.10, Z +0.40..+0.60, Roll ±30°, Pitch ±30°, Yaw
   −5..+15° (relative to the new default). The 30% replay is the original 4.10 workspace
   re-expressed as absolute targets about the new default; its continuous reachability from
   the new pose is **82/100** random samples (the remaining 18% are mostly low-Z/extreme-
   attitude old targets, kept as the original distribution and not claimed reachable). The
   Yaw lower bound is measured at the Pitch +30 corner: −15° path min 4.1 mm, −12° 8.9, −10°
   12.1, −8° 15.6, −5° 21.2. The selected +0.60 m / Pitch +30 / X +0.20 route (fine min
   **19.32 mm** at Link3–Link5, endpoint 25.0, hull −0.89 conservative, joint slack 0.174 rad,
   sigma_min 0.108) was executed in Isaac as the exact 60-step joint trajectory: max joint
   tracking lag 0.147 rad, max joint speed **3.36 rad/s** (above the 3.0–3.2 actuator limits,
   so a formal evaluation route should be time-scaled), hold 6 s at **10.42 mm** mean position
   error (max 11.66, vertical −7.91, orientation 0.0136 rad, joint 0.0072 rad, spread <=0.14
   mm, base drift <0.001 mm, no terminations/contacts). Re-querying the **actual executed**
   joint states every third row (replay + hold) gives a fine minimum of **19.38 mm**, i.e. the
   tracking lag did not erode the 19.32 mm commanded margin. The high workspace was validated
   by 20/20 random box samples (mid+end fine min 24.78 mm) plus representative corners
   (Pitch ±30 at z 0.4/0.6, x 0/0.2, y −0.1/−0.3, Roll ±30, Yaw +15 all >=24.7 mm). The D455
   optical axis is 30.02° down at Pitch +30. Environment smoke: asset default q and command
   default TCP match, reset scale (1.0,1.0), 8-D action, 117-D policy observation, 69.06%
   high-box / 30.94% replay samples, no NaN/termination. `model_9999` on the new high targets
   is heavily OOD: 431/558/588/481 mm position error at z0.40/p0, z0.50/p+30, z0.60/p+30,
   z0.60/p−30 (orientation 0.084–0.270 rad), so it is a fine-tune starting point only. The
   64-env, 3-iteration PPO smoke from `model_9999` (weights only) completed in 14.9 s in its
   own directory; success 0 and `collision_sensor` 0.167 env-steps reflect the OOD baseline
   and the conservative Isaac box proxy (the fine mesh at the new default is ~25 mm), with no
   base contact or bad orientation. No long PPO was started. Evidence:
   `outputs/stage414_high/high060_pitch30/`; scripts `search_high_route.py`,
   `check_new_default_isaac.py`, `check_high_env_smoke.py`, `check_high_policy_baseline.py`.

   **Stage 4.14d: 10k high-task PPO launched from model_9999 (2026-11-23).** Authorized 10,000
   new PPO iterations on `RANGER-CR10-TELEOP-HIGH` with 4096 envs, seed 42, `--load_weights_only`
   from `model_9999`, independent run `high060_ft_10k_seed42`; 4096 envs fit (GPU 14.0/49.1 GB,
   34.6 GB free), first iteration 6.9 s, observed 15.7k FPS, ETA about 18–19 h. Config: new
   default pose/TCP, Z ceiling +0.60 m, `HIGH_BOX_060` (X 0.00..+0.20, Y −0.30..−0.10, Z
   +0.40..+0.60, Roll ±30°, Pitch ±30°, Yaw −5..+15°), reset joint scale 1.0, no 4.8 reach
   table. Replay: original 4.10 absolute positions with the orientation narrowed to the measured
   reachable subset (roll ±30°, pitch −20..+30°, yaw ±30°); continuous reach 96.7% over the full
   old position box versus 77.5% with the full old rpy. Stability: a first-update KL shock is
   inherent to a weights-only load from model_9999 (the 4.10-env control shows the same), so the
   high runner starts at 1e-4 instead of 5e-4; at 4096 envs the adaptive scheduler settles at
   **5.06e-5** (iteration 2), KL 0.009–0.011, value loss ~7.7, parameters finite. A metrics hook
   (`PPO_METRIC_JSONL`) writes per-iteration KL mean/max, actor/critic gradient norms, per-dim
   action std, value/return statistics and finiteness; `export_training_metrics.py` merges it with
   the TensorBoard scalars into `training_metrics.csv` (iteration, env steps, reward, losses,
   tracking/collision metrics, FPS, cumulative time). Snapshot: command, git HEAD/status/dirty
   diff, initial checkpoint SHA-256, versions, GPU state, config copies, run PID, detached monitor
   (`monitor_high_training.py`: process/GPU/disk/NaN checks, checkpoint SHA-256 manifest,
   SIGTERM only on non-finite parameters or 3 consecutive KL > 50). Output:
   `outputs/stage414_high/ppo_high060_10k_seed42/`; run dir
   `logs/rsl_rl/ranger_cr10_teleop_high/2026-11-23_22-53-10_high060_ft_10k_seed42/`. Checkpoints
   every 250 iterations (`--save_interval 250`); `model_0.pt` saved at launch. The 18-hour run
   continues independently; fixed-test checkpoint evaluation and paper data will be generated
   from the saved checkpoints after completion.

   **Stage 4.14d: 10,000-iteration high-task PPO completed; the best checkpoint is model_7000,
   not the final model_9999 (2026-11-24).** The 4096-env run finished 10,000 new updates in
   62,782 s (17.44 h) with no NaN/Inf, no SIGTERM and no OOM; 41 checkpoints (every 250,
   model_0…model_9999). Training rollout (first→last 10%): reward 108→184.5, TCP position
   error 386→52 mm, orientation error 0.091→0.127 rad (worse), success 0.03→95.1%, sensor-proxy
   collision 8.9→0.49%, proxy clearance 7.8→13.1 mm, base XY velocity error ~0.16 m/s
   (unchanged). Fixed-command evaluation (13 nodes × 3 eval seeds × 10 targets, 30 steps,
   50 mm/5° success with Wilson CI): high Z 0.40–0.60 success 0 % through 1000, 28.9 % at
   2000, 57–58 % at 3000–5000, 84.1 % at 6000/7000, **85.9 % at 8000**, then **57.4/58.5 % at
   9000/9999**; the regression is `high_60` (Z+0.60) falling from 80 % at 8000 to **0 %** at
   9000/9999, while Pitch+30 stays 84–87 % and replay stays ~86 %. Strict 30 mm/2° success is
   **25.6 % at model_7000 and 0 % at model_8000** (orientation mean 4.06/4.08° exceeds 2° in
   most categories); model_0 is 0 % on both. Best balanced checkpoint: **model_7000** (high
   50/5 84.1 %, 30/2 25.6 %, high pos 53.7 mm, high rot 4.06°, replay 86.1 %); highest coarse
   success: **model_8000** (85.9 %, high pos 59.8 mm, replay 86.1 %). Per-seed high success at
   8000 is 84.4/85.6/87.8 %. No contact steps in the fixed evaluation; the Isaac proxy is
   conservative, and the fine-mesh re-check of the fixed trajectories is running. Artifacts:
   `outputs/stage414_high/ppo_high060_10k_seed42/` (`training_metrics.csv`,
   `checkpoint_evaluation.csv` 390 rows, `checkpoint_summary.csv`, `training_summary.md`,
   `figures/` 1–10, `checkpoint_manifest.json`); run
   `logs/rsl_rl/ranger_cr10_teleop_high/2026-11-23_22-53-10_high060_ft_10k_seed42/`. The final
   model is not the recommended one; the training seed count is one (42), so the three
   evaluation seeds are not independent training seeds.

## Stage 4.15 — centered default, MuJoCo interface fix, full workspace (2026-11-26)

**MuJoCo interface bug, found and fixed.** The Stage 4.14 preview imported `ranger_policy`
as a top-level module and patched its globals, while the deploy imported the same file as
`deploy_mujoco.ranger_cr10.ranger_policy`; the arm action target and the observation's
`joint_pos` therefore used the old `ARM_DEFAULT` while the physical reset, keyboard and TCP
command used the new pose. The deploy now reads one `defaults` block from its YAML
(`arm_default_q`, `tcp_default_pos`, `tcp_default_quat`) and passes it to the physical reset,
`RangerPolicyObs`, the action target, the keyboard controller and the initial command;
`ee_command_from_offset` takes the TCP defaults explicitly. Measured at the Stage 4.14 pose
with model_7000, Z+0.60/Pitch+30: **110.4 mm / 8.04 deg before, 12.4 mm / 3.46 deg after**.
The default `config.yaml` has no `defaults` block, so the 4.10 deployment is unchanged.

**Y = 0 is kinematically infeasible.** With the required attitude (gripper +X, TCP +Z along
base +X, horizontal jaws) continuous IK from the Stage 4.14 pose stops at q1's 0.94 upper
limit with a 0.20 m residual at Y=0; even a 64-restart global solve leaves 33.9 mm / 0.0137 rad
and zero joint slack. Tool-roll variants about the approach axis (+-30/45/60/90 deg) also
fail. The closest continuous candidate is Y=-0.05 m (1.3 mm residual, only 0.013 rad slack);
Y=-0.06 reaches with 0.088 rad slack. **Selected: Y=-0.065 m**, 3.5 cm closer to the
centreline than the Stage 4.14 -0.0999 m pose, with 0.126 rad minimum joint slack, Jacobian
condition 36.2, and 24.82/24.96 mm fine clearance (mid/end of the lateral move; minimum pair
Link4-Link6). New default q `[0.813893, 0.896194, -2.569049, -1.469314, -0.757107,
0.000329]`, TCP `(0.6998, -0.065, 0.4727)`, attitude unchanged.

**+0.60 m / Pitch+30 from the centred default passes the 15 mm fine margin.** Path to the
preserved high-box target (0.8998, -0.1999, 1.0727) has a 24.80 mm minimum at 25 % of the
path; the old route target (0.8998, -0.0999) has 16.47 mm at 50 % — no intersections on
either path. The endpoint q for the old route is unchanged from Stage 4.14, confirming the
new start does not change the high branch.

**Four measured regions.** Low Z -0.40..-0.20, mid -0.20..+0.20, transition +0.20..+0.40,
high +0.40..+0.60; low/mid keep the original 4.10 absolute X/Y targets re-expressed about the
new default (X 0..0.60, Y -0.435..0.065, attitude roll +-30, pitch -20..+30, yaw +-30), the
high region keeps the Stage 4.14 absolute high targets (Y -0.40..-0.20 -> offsets
-0.335..-0.135). Random 12-per-region continuous-IK validation: reach 9/12 low, 10/12 mid,
11/12 transition, 12/12 high; **no clearance failures among reachable targets** (min 21.56 mm).
The unreachable corners are concentrated at the attitude extremes (yaw +-25..28 deg, roll
-24 deg) and the low-Z edge. To keep them out of training, `build_full_target_pool.py`
generates a 1600-row pool at 20/30/20/30 (320/480/320/480) from reachable targets only
(position <= 3 mm, rotation <= 3 mrad, joint slack >= 0.05 rad); the command term samples this
pool (`target_pool_path`). The raw-box reach rates and the unreachable samples are recorded,
not hidden by an outer rectangle.

**Stage 4.15 env and MuJoCo profile.** `RANGER-CR10-TELEOP-FULL` / `RangerCr10TeleopFullEnvCfg`
(experiment `stage415_centered_full_10k_seed42`) fixes the reset joint scale at 1.0, removes
the 70/30 high/replay split and the 4.8 reach table, and keeps 8-D action / 117-D observation /
0.25 scale / rewards / PPO network. MuJoCo gets `4.15_full` (X 0..0.60, Y -0.435..0.065,
Z -0.40..0.60, roll +-30, pitch +-30, yaw +-30) and `config_full.yaml`; R returns to the
default and no longer jumps to +0.40. The profile sets `use_z_table: false`: the measured
`safe_z_table.json` is in the 4.10 default frame (its `default_tcp_b` is 0.8998/-0.0999/
0.3727), so applying it to the centered default is both out of frame and over-restrictive
(it clamps Z to -0.076 at neutral X/Y). The constant profile lower bound -0.40 applies
instead; the low band was validated by the pool's fine checks, not by the stale table.

**Stage 4.15 env smoke and high-path validation passed; the 10k run is launched.** The
pool-based `RANGER-CR10-TELEOP-FULL` smoke (8 envs, 320 command draws) matches the authored
q/TCP, keeps the reset scale at 1.0, reports 8-D action / 117-D observation, draws all 320
samples from the pool (fractions 23.8/29.4/20.6/26.3 % against the 20/30/20/30 pool) and has
no NaN or termination in 20 zero-action steps. Isaac key path (centered default -> absolute
0.8998/-0.1999/1.0727, Pitch+30): hold position error mean **11.97 mm** (max 16.06), rotation
0.0148 rad, joint tracking 0.0086 rad, base drift 0.00004 mm, zero contacts/terminations.
The 64-env 3-iteration PPO smoke from model_7000 is finite and improving (reward 7.52 ->
16.91 -> 25.63; KL 3.95 -> 0.020 -> 0.016; LR 1e-5 after the first update; gradients finite).
The 4096-env run started at 2026-11-26 21:42: **PID 984524**, run dir
`logs/rsl_rl/stage415_centered_full_10k_seed42/2026-11-26_21-42-00_full_10k_seed42/`, 10,000
iterations, seed 42, save every 250, weights-only from model_7000
(SHA-256 `64b6972d4ff4abef12c82c926c02fdf6b063cb03b6dcd4a09a1a02e240ceb092`). First
updates: KL 0.215 then 0.0094/0.0095, LR 1e-5 -> 2.25e-5 -> 3.375e-5, value loss 2.35-3.30,
all parameters finite; iteration time 6.31 s, ETA ~17.7 h. Output
`outputs/stage415/ppo_centered_full_10k_seed42/` (metrics JSONL, console, monitor, snapshots);
the fixed-test/paper evaluation will run on the saved checkpoints once they exist.

The 40 held-out evaluation targets are built (`outputs/stage415/heldout_targets.json`): 10 per
region, fine-checked at the endpoint (overall minimum **24.78 mm**), each at least 2 cm from
every training-pool position, so checkpoint selection and the final paper table are not
evaluated on targets the policy trained on.

**Independent read-only audit of the Stage 4.15 change set, and its fixes (2026-11-26).** A
four-dimension audit (MuJoCo defaults, full-env sampling, launched-run configuration,
pose/workspace artifacts) confirmed one real MuJoCo defect and three smaller issues; all were
fixed without touching the training process:

1. **The 4.15_full keyboard still applied the 4.10-frame `safe_z_table.json`** (its
   `default_tcp_b` is 0.8998/-0.0999/0.3727, so the floor is evaluated at the wrong absolute
   tool position). At neutral X/Y it clamped Z to **-0.076 m**, blocking the validated low
   band. `KeyboardTeleopConfig` now has `use_z_table`; `config_full.yaml` and
   `config_high060.yaml` set it to `false`, so the constant profile bound -0.40 applies.
   Verified: `z_floor(0,0) = -0.40`, and the high demo reaches X+0.20/Y-0.25/Z+0.60/Pitch+30.
2. The scripted high demo held X for 1.5 s (reaching +0.15) while its help promised +0.20;
   the hold is now 2.0 s and the run reaches **X+0.20**.
3. The run output had no config snapshot of the *untracked* env config/pool/scripts; a
   552 KB `config_snapshot/` (env config, command term, runner cfg, `workspace_limits`,
   pool builder + npz/json, preview/deploy config, held-out/smoke/Isaac artifacts, run
   `params/`) is now stored under `outputs/stage415/ppo_centered_full_10k_seed42/`.
4. The low/mid X comment claimed a pure 4.10 re-expression (X 0.05..0.60) while the box is
   0.00..0.60 to contain the default; the comment now says the 0.00..0.05 slice is added for
   the default/vicinity. No sampling or pool data changed.

Training was unaffected by these MuJoCo/documentation fixes: at 22:35 it was at iteration
**508**, with `model_250.pt` and `model_500.pt` saved (3 checkpoints in the SHA manifest),
KL 0.0088, LR 5.06e-5, no severe monitor event; ETA ~16.4 h.

**Stage 4.15 fixed evaluation, model selection and MuJoCo test (2026-11-27).** The 10k run
finished in 61,928 s with 41 checkpoints and no severe event (final rollout: reward 183.8,
success 93.7%, position 48.4 mm, orientation 6.72°, collision 0.29%). The fixed evaluation
used a 4-per-region **selection set** (18 targets, independent of training pool and held-out),
3 seeds and the 30-step Stage 4.14 protocol, plus a 6 s steady hold and a 40-target held-out
set. Results (stepwise 50 mm/5°): model_0 0%, 250 10.3%, 1000 22.8%, 2000 25.8%, 4000 30.4%,
6000 32.3%, 7000 29.3%, 8000 31.6%, 9000 31.6%, **9999 36.7%**. The final model is **not**
recommended: its high_60/pitch30 success collapses to **5.6%** (8000: 6.7%), against 81-83%
at 4000/6000/7000/9000. **model_9000 is the validation-selected checkpoint**
(balanced score 0.1844 with high_60 81.1%); model_7000 is the closest alternative
(balanced 0.1726, high_60 83.3%, held-out 63.9% vs 9000 62.1%). On the held-out set the
checkpoints are close: 9000 62.1%/18.8%, 7000 63.9%/23.1%, 8000 62.5%/26.0%, 9999
64.7%/23.2% (50/5 and 30/2 stepwise) — so 9999's better average does not recover the
high_60 capability.

The independent-target generalisation gap is large: training rollout 93.7% versus 31.6% on
the selection targets and 62.1% on the held-out targets at model_9000. The **default target
is not held**: 0% at 50 mm/5° for every checkpoint; model_9000 steady default error
**89 mm**, actual TCP y **-140 mm** from the centreline (authored -65 mm), tool +Z·base +X
0.9975. The training pool contains no exact default/centreline target, so this is a data
coverage failure, not a tracking transient. Strict 30 mm/2° success at 9000 is 5.3%
(selection), 18.8% (held-out) and 6.3% (6 s steady), limited by the 6-11° orientation error.

MuJoCo 4.15_full keyboard (config_full_best.yaml, model_9000) works end to end with
region-aware clamps and `use_z_table=false`: default hold 88 mm, six X/Y/Z directions
10-16 mm, rotations ~18 mm, Z+0.60 15 mm, Z+0.60/Pitch+30 7.7 mm, R returns the target to 0,
chassis+arm together 0.38 m/s, low region 69 mm. Frames/contact sheet and
`outputs/stage415/mujoco_best/mujoco_full_test.csv` are saved. The default hold limitation is
the policy's, not the keyboard's.

Paper data: `outputs/stage415/paper_data/` (fig01-10 PNG/PDF/SVG, workspace_layers.csv) and
the evaluation CSVs/raw JSONL under `outputs/stage415/ppo_centered_full_10k_seed42/`. The
fine-mesh validation of the 1600-target pool and of the model_9000 fixed trajectories is
running; its results will be appended when it finishes.

**Fine-mesh check of the model_9000 fixed trajectories passed (2026-11-27).**
`check_eval_fine.py` re-queried Link2-base, Link3-Link5 and Link4-Link6 at every 5th step of
the selection (30-step), 6 s steady (60-step) and held-out trajectories: 1,692 samples,
3 seeds × 6 categories, **0 intersections, 0 samples below 15 mm, minimum 24.77 mm**
(Link4-Link6; default 24.78, high_60/pitch30 24.77, low 24.77, transition 24.77). This is a
sampled trajectory check, not a continuous-time proof. The full 1,600-target pool validation
(2 samples per target) is still running; no pool-wide fine-safety claim is made until it
finishes.

**Full 1,600-target pool fine validation completed (2026-11-27).** `validate_full_target_pool.py`
re-solved every pool row and checked Link2-base, Link3-Link5 and Link4-Link6 at the path
midpoint and the endpoint: 1,600/1,600 kinematically reachable, **1 intersecting (0.06 %)**,
**3 below 15 mm (0.19 %)**, the other 1,597 with a minimum of 21.6 mm. All three violations
are **endpoint Link3-Link5** at pitch ~26-27° near the low x/z edge:
transition (0.035, -0.011, 0.200; 22.4/26.9/-12.9°) intersects at 0.0 mm;
transition (0.090, -0.009, 0.341; 8.1/25.6/-1.0°) 11.22 mm;
mid (0.070, 0.041, 0.125; 2.7/26.9/-7.0°) 13.03 mm. The worst midpoint is 17.32 mm
(Link3-Link5); every midpoint is >=15 mm. The pool and the completed training are not
modified; the three rows are listed in `outputs/stage415/pool_fine_violations.csv` for the
next training's fine filter. Continuous IK plus a 0.05 rad slack filter was therefore **not
sufficient** as a safety screen; a fine endpoint check must be part of pool construction.
The selected policy's actual trajectories were checked separately: 1,692 samples, 0
intersections, 0 below 15 mm, minimum 24.77 mm — sampled every 5 steps, not a continuous-time
proof.
