# MEMORY.md — Durable Project Knowledge

Verified, long-lived facts only. Current state lives in [PROGRESS.md](PROGRESS.md); engineering
history and failed attempts live in [PROCESS.md](PROCESS.md) and
[docs/plans/teleop_plan.md](docs/plans/teleop_plan.md). The pre-cleanup records are frozen at
[PROGRESS_ARCHIVE_2026-11-29.md](docs/plans/PROGRESS_ARCHIVE_2026-11-29.md) and
[MEMORY_ARCHIVE_2026-11-29.md](docs/plans/MEMORY_ARCHIVE_2026-11-29.md); link to them instead
of copying stage history here.

## Repository memory system

- The only agent-facing rules are [AGENTS.md](AGENTS.md); do not create `CLAUDE.md`,
  `.cursorrules`, per-agent notes or other memory files. The four files AGENTS/PROGRESS/
  MEMORY/PROCESS are the single source of truth.
- PROGRESS is a current snapshot, not a log. Ended experiment detail belongs in PROCESS or the
  plan/archive, referenced by a link.

## Runtime environment

- Use conda env **`env_isaaclab5`** (`/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python`).
  The similarly named `isaaclab` env is incompatible.
- Launch Isaac through `from isaaclab.app import AppLauncher` and import USD-dependent modules
  after the launcher is constructed. Standalone `import pxr` is expected to fail.
- A script ending in `finally: simulation_app.close()` can swallow a Python exception and still
  exit 0 because `close()` terminates from native code. Never treat exit 0 or "no error output"
  as success; require a positive artifact (stdout, file, metric). A run stuck in `close()` can
  keep GPU memory.
- `pgrep -f <script>` can match the shell or another copy; check the actual python PID, its
  elapsed time and the output artifacts.
- Identify this extension by `env_cfg_entry_point`, never by `entry_point`.

## Assets, models and Git

- Large USD assets are deliberately untracked. Never `git add` `source/.../assets/**/*.usd` or
  `logs/` checkpoints. `check-added-large-files` is 5000 KB; published policies under `models/`
  are exempted in `.pre-commit-config.yaml`, matching the existing `models/**/*.pt` regular-Git
  policy in `.gitattributes` (5.1 MB per file, no LFS fetch needed).
- The published Stage 4.15 weights are `models/ranger_cr10/stage415/model_9000.pt` (recommended),
  `model_7000.pt` (alternative) and `model_9999.pt` (final, not recommended); see the model
  README and `manifest.json` for SHA-256. The 4.10 baseline `models/ranger_cr10/model_9999.pt`
  is a different, older policy and must not be replaced.
- `M agx` and untracked USD assets are local changes; never stage them.

## MuJoCo deployment contract

- `ranger_cr10_deploy.py` reads one YAML `defaults` block (`arm_default_q`, `tcp_default_pos`,
  `tcp_default_quat`) and uses it for the physical reset, `RangerPolicyObs`, the action target,
  the keyboard TCP default and the initial command. Do not reintroduce a second module name or
  monkeypatch module globals; the Stage 4.14 preview bug mixed new and old defaults and gave a
  110 mm error instead of 12 mm.
- `safe_z_table.json` is measured in the **4.10 default frame**. Any profile about another
  default must set `use_z_table: false`; `4.14_high`/`4.15_full` do. The 4.15 profile also uses
  `region_aware: true`: X/Y/RPY are clamped to the current Z region and a Z move into a region
  whose envelope does not contain the current X/Y/RPY stops at the boundary instead of jumping.
- The viewer steals teleop letters unless focus is handed back; the deploy handles this. Keep
  the terminal focused when using the keyboard.
- With `region_aware`, move Y/RPY into the next region **before** raising Z across a boundary;
  raising Z first stops at the boundary by design. The high demo had this ordering bug and was
  fixed on 2026-11-29.
- The legacy `scripts/ranger_cr10/preview_high_mujoco.py` is a thin `os.execv` compatibility
  shim; `--demo high` maps to `--script high`. The deploy is the single parser and script owner.


## Isaac soft limit vs the authored default (Stage 4.16)

- The original CR10 USD has q1 **hard** limit 0.94 and **soft** limit 0.697 rad. The Stage 4.15
  default q1 is 0.813893, so `reset_joints_by_scale(1.0)` clamps every reset to 0.697; the
  reset TCP is 53.5 mm off the authored target. MuJoCo/URDF allow 0.94 and the deployment
  starts at 0.8139. Stage 4.16 fixes this in its own config with
  `soft_joint_pos_limit_factor=1.0` (soft=hard), verified reset q1=0.813893. Any future env
  that uses the Stage 4.15 default must do the same or it will train at the clamped soft limit.
- Default error decomposition (Stage 4.16 diagnostic): 53.5 mm reset clamp, ~8 mm zero-action
  gravity/PD, remaining policy/OOD because the exact default was absent from the finite pool.
  Do not blame the TCP transform: MuJoCo FK is exact to 0.025 mm.
## Stage 4.15 default and workspace

- Default q `[0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]`, TCP
  `(0.6998, -0.065, 0.4727)` m, tool quaternion `(0.499873, 0.500027, 0.500173, 0.499927)`.
- TCP Y=0 is kinematically infeasible with the required attitude: continuous IK hits q1's 0.94
  limit and still misses by 0.20 m; global IK leaves 3.4 cm. -0.065 is the closest safe posture
  (0.126 rad slack, 24.8 mm fine clearance). Do not "fix" this by changing X/Z or the attitude.
- Current workspace: low/mid/transition/high regions in `workspace_limits.FULL_REGIONS`, pool
  ratios 20/30/20/30. Historical boxes above the `CURRENT STAGE 4.15` header are frozen for
  archived configs and evaluations.
- `check_stage415_consistency.py` is the single cheap check that the YAML previews, archived
  manifest, env.yaml and `workspace_limits` defaults agree; run it after touching any copy.

## Evaluation contract

- Fixed evaluation uses absolute TCP targets in `base_link`, 3 seeds (42/43/44), fixed base
  poses, 10 zero-action settle steps and 30 measured policy steps. Success is 50 mm/5° and
  30 mm/2° stepwise; "steady" is the final step, "continuous" is every step. The 6 s hold uses
  20 settle steps at the target and 60 measured steps.
- Selection and held-out sets are separate: `outputs/stage415/selection_targets.json` (4 per
  region + default + high_60) selects; `outputs/stage415/heldout_targets.json` (10 per region)
  is final only. Never use held-out for checkpoint selection.
- **Always report Z+0.60/Pitch+30 separately.** The region average hides the late collapse:
  8000/9999 drop to 6.7/5.6% while 4000/6000/7000/9000 stay at 80-83%. model_9999 is not
  recommended despite the best held-out average.
- model_9000 is validation-selected (balanced 0.1844, high_60 81.1%); model_7000 is the closest
  alternative (held-out 63.9%/23.1%, high_60 83.3%).
- The finite pool overfits: 93.7% training rollout vs 31.6% selection / 62.1% held-out at 9000.
  The exact default was never sampled, so default hold fails (89 mm, TCP y -140 mm from the
  centreline). Next training needs dense sampling including the default/centreline.

## Collision and fine geometry

- Online training uses the Isaac contact sensor and arm-sensor/clearance reward proxies; the
  fine authority is the MuJoCo triangle-mesh `reference_geometry.MeshRef` with the pairs
  Link2-base, Link3-Link5, Link4-Link6. The MuJoCo convex hull is a loose shape with a faithful
  interface; do not treat hull distance as the physical clearance.
- Continuous IK plus a 0.05 rad joint-slack filter is **not** a fine-collision screen. The 1,600
  Stage 4.15 pool was fully reachable but had 1 intersection and 3 targets <15 mm (endpoint
  Link3-Link5, pitch 26-27° near the low x/z edge). The pool/training were not modified; the
  rows are in `outputs/stage415/pool_fine_violations.csv`.
- model_9000's fixed trajectories were clean in a sampled check: 1,692 samples every 5 steps,
  0 intersections, 0 <15 mm, minimum 24.77 mm. This is not a continuous-time proof.

## Training and policy interface

- Stage 4.15 used 4096 envs, 10,000 new PPO iterations, seed 42, 250 save interval, 61,928 s,
  41 checkpoints, no severe event. Initial LR 1e-4 is the documented stability fix for a
  weights-only load; the adaptive schedule settles near 3.4-5.1e-5.
- Keep 117D observation (8 terms × 3 frames), 8D action `[vx, wz, 6 joints]`, action scale 0.25,
  the MLP 117-512-256-128-8 actor and the reward weights unchanged unless a stage explicitly
  changes them.
- Weights-only loading resets the iteration counter; a checkpoint is a full resumable file
  (actor, critic, optimizer, iter, infos), inference uses the deterministic actor mean.
- The Stage 4.15 env samples a 1,600-row target pool via `target_pool_path`; the region boxes
  are metadata/envelope. Do not change the pool, probabilities or RNG call order without a
  sampling-equivalence test.

## Where the detail lives

- Runtime chain and tool index: [docs/plans/RUNTIME_AND_TOOLS.md](docs/plans/RUNTIME_AND_TOOLS.md).
- Engineering history and failed attempts: [PROCESS.md](PROCESS.md).
- Stage detail and measurements: [docs/plans/teleop_plan.md](docs/plans/teleop_plan.md).
- Frozen old memory: [MEMORY_ARCHIVE_2026-11-29.md](docs/plans/MEMORY_ARCHIVE_2026-11-29.md).

- **Stage 4.16 added the default quota and fixed the q1 reset clamp, but the default hold
  still fails (2026-12-01).** The 20k run improved the held-out set versus Stage 4.15 in the
  same precision env (50/5 58.8% vs 47.1%; 30/2 18.0% vs 8.3%; position 60.9 vs 64.6 mm;
  orientation 6.17° vs 7.32°), and high_60 is retained at 84.4% at model_18000. However,
  default hold is 95–102 mm, full-space position 60.9 mm, orientation 6.17°, 50/5 58.8% and
  30/2 18.0% — the stage targets are not met. Default accuracy is not solved by adding 160
  default rows or fixing the reset limit alone; the next step needs a different mechanism
  (e.g. local default curriculum/reward or a separate default-hold policy), not another
  identical pool expansion. Fine trajectories are clean (min 24.77 mm).

- **Report the action time explicitly (2026-12-02).** The Stage 4.16 default diagnostic
  labelled the final 30-step action as `action_at_default` while computing the target delta
  from the initial action, producing an apparent −2.67 vs −0.52 inconsistency. `clip_actions`
  is null and the joint action has no clip; the q1 final target 0.1468 matches the measured
  q 0.14686. Any action/target report must state initial vs final step.
- **Default + zero-base coverage was 0.014 % of resamples in Stage 4.16.** The pool had one
  exact default row (0.057 %), 160 default-neighbourhood rows (9.09 %), and base standing
  0.25; independent resampling gives the joint event only 0.014 % (≈0.047 % of episodes).
  The Stage 4.17 A arm raises default_ratio to 0.20 and standing to 0.50 (10 % joint) to
  test whether default sampling is the missing mechanism. Do not treat 160 random default
  rows as sufficient coverage.
- **The coarse position reward is saturated at small errors.** `4.5*exp(-(d/0.3162)^2)`
  has only 0.90/m gradient at 10 mm and 1.79/m at 20 mm; the fine term at weight 0.5 adds
  ~10-20 % there. Stage 4.17 tests orientation weight -6 (B) and fine weight 1.5 (C) as
  separate single-variable ablations; full training must not change them together with the
  pool/reset again.

- **Stage 4.17 ablations did not find a free full-workspace win (2026-12-02).** A (exact
  default + zero-base sampling: 20% default, 50% standing) preserved selection/high_60 but
  default stayed 96.5 mm/0%; B (orientation -4 -> -6) improved orientation 8.42 -> 7.01° but
  position worsened 67.5 -> 78.2 mm; C (fine weight 0.5 -> 1.5) improved default 101.9 ->
  74.1 mm but collapsed high_60 to 3.3%. Sampling alone is insufficient; the fine reward
  weight helps the default only when applied globally, at the cost of high/far targets. Next
  training should use a localised default/fine curriculum or separate default-hold mechanism,
  not a global fine-weight increase.

- **Training `Metrics/ee_pose/success` is not the fixed-test success.** It is position
  < 0.10 m only (command_cfg.py:134), ignores orientation, and the episode log prints
  `instant_success` (pose_command_teleop.py:175-180), not a steady/terminal result. The
  same threshold feeds `success_rate`, which the curriculum reads only when
  `curriculum_enabled=True`; it is not read by reward or termination. Stage 4.18 adds
  logging-only `success50_5`, `success30_2`, their per-command rates and a 10-step
  `success50_5_steady`; these do not affect reward/curriculum.
- **model_18000.pt is a full resumable checkpoint** (actor, critic, 17-entry
  optimizer_state_dict, iter, infos), but `--load_weights_only` deliberately loads only
  actor+critic, including the actor `distribution.log_std_param`. The new Adam and LR schedule
  start fresh; a converged policy resumed at 1e-4 with 1024 envs produced a first-update KL of
  11.1 and a fixed 38.1 -> 22.1% model_0 drop, while LR 3.3e-5 / 4096 envs is the intended
  Gate 0 stability check.
- **Current action penalties are small**: action_rate_l2 -0.01, dof_torques_l2 -1e-5,
  dof_acc_l2 -2.5e-7, joint_power -2e-5; measured means around -0.0066/-0.0947/-0.184/-0.0070
  against position 4.31, orientation -0.386 and fine 0.394. Default-hold correction must be
  calibrated against these magnitudes, not added as another large global term.
- **Stage 4.18 final hold-out** is `scripts/ranger_cr10/stage418_holdout_FINAL_ONLY.json`
  (40 targets: 8/region + 8 near-default, chassis-linked commands recorded); it is FINAL
  ONLY and must not be read in Stage 4.18 short ablations or checkpoint selection.
