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

- **Hybrid clearance logging (Stage 4.19, `e21e1c7`).** Only `Metrics/ee_pose/min_clearance`
  carries the aggregate proxy distance. In `mdp/safety.py`, `clearance_summary` returns the
  same cached tensor for every group and pair. `pose_command_teleop.py` registers the minimum
  first, and Isaac Lab's `CommandTerm.reset` clears each tensor in place after reading it.
  All eight component distance series were zero throughout the 8,249 resumed iterations
  (12251–20499). Those zeros cannot identify contacts. The `collision_self` and
  `collision_sensor` flags also use the global minimum. Use independent pair measurements
  for attribution and separate storage for metrics that reset independently.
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

- **A stable weights-only resume needs the optimizer/LR schedule treated as new.** From
  model_18000, 4096 envs + initial LR 3.3e-5 gave a first-update KL of 0.0245 and preserved
  the fixed selection set (38.0%/10.4%, no collapse), whereas 1024 envs + 1e-4 gave KL 11.1
  and a 38.1 -> 22.1% model_0 drop. Use this as the Gate 0 baseline for any Stage 4.18
  ablation; do not mix reward changes with a different resume scale.
- **Stage 4.18 Gate 0 passed** (500 iters): selection 37.9%/10.4%, high_60 83.3%, model_0
  KL 0.0245, default 99.1 mm/0%. The default failure persists, so Gate 1 M1/M2/M3 are the
  controlled tests; the FINAL-ONLY hold-out is not used for them.

- **Stage 4.18 Gate 1 result (2026-12-05).** With a stable 4096-env / LR 3.3e-5 resume,
  M2_PoseSync (position-orientation product kernel, weight 0.5, sigma 45 mm/0.09 rad) is the
  only near-candidate: 50/5 38.4%, 30/2 10.6%, pos 68.8 mm, rot 7.76°, high_60 83.3%,
  default 95.4 mm/0%. M1/M3 default sampling/action penalty lower default a little but hurt
  strict success; M3 high_60 falls to 81.1%. No arm meets the default <=10 mm target or all
  hard gates. Do not start a 20k run from these; the next test must isolate a stronger
  default-local mechanism without changing the target distribution.

- **Stage 4.18 Step 1 isolated the default-hold blocker: the clearance proxy false-positives
  the authored default (2026-12-05).** At the default q, `arm_sensor_clearance` returns its
  maximum -1.0 because the box proxy has `Link2-lidar_link0 = 0.00 mm` (boxes overlap) and
  three other pairs inside 15 mm; with weight +2.0 that is -2.0/step. Fine triangle meshes at
  the same q are clear: Link2-lidar 51.61 mm, Link2-base 37.68, Link3-Link5 31.51,
  Link4-Link6 24.96, no intersection. Zero-action total reward is therefore 8.673/step vs
  model_18000 9.443/step: the policy is paid +1.81/step to leave the default. M1/M2/M3's
  +0.5/step local terms and M1's -0.02 action penalty (-0.38/step) cannot overcome this.
  Fix the proxy/penalty at the authored default before any default-hold reward tuning; do not
  try to overpower it with a larger action penalty. Full table:
  `outputs/stage418/diagnostics/step1_reward_audit.md`.

- **The clearance box proxy is systematically pessimistic in every workspace region
  (2026-12-06).** At model_18000's 70-step steady poses the fine-mesh minimum is 24.8-38.4 mm
  in low/mid/transition/high, while the current box proxy reports 0-19.5 mm, so the policy pays
  the 15 mm-margin penalty even when the true geometry is clear. The default is the extreme:
  fine 24.96/31.51/37.68/51.61 mm for Link4-Link6, Link3-Link5, Link2-base, Link2-lidar, but
  the box proxy reports Link2-lidar 0.00 mm (-2.0/step). One-OBB-per-geom, axis slabs, and
  recursive convex-hull OBB splits (2-32 pieces) reduce the default penalty only to
  -0.58...-0.69; Link2-base (7.48 vs 37.68) and Link4-Link6 (12.10 vs 24.96) are persistent
  box-corner false positives. A near-zero default needs a convex-hull/GJK (or mesh/SDF)
  distance, not another box table. Gate A was not passed; no proxy source change and no
  Control_ProxyFixed run. Tables: `outputs/stage418/diagnostics/region_clearance.md`.

- **GJK on the collision hulls is accurate; the remaining low-region false positive is the fat
  chassis collision box (2026-12-07).** Single-hull GJK matches MuJoCo `mj_geomDistance` on 400
  official pressure poses (0 misses, 0 false positives at 15 mm, max +0.31 mm), and gives
  default 24.96 mm (box proxy 0.00). The n=32 OBB 7.65 mm is a box-corner artifact, not arm
  concavity. Low Link5-base is different: the `base_link_col` chassis box is -35.0 mm against
  Link5 while the visual `base_ranger_link` mesh is 75.5 mm clear; replacing the box with the
  visual chassis hull gives 66.4 mm. A hybrid GJK (arm collision hulls + visual chassis/lidar
  hulls) is the accuracy direction. Throughput is the blocker: at 4096 envs the prototype
  (box broad phase + batched 14-subset GJK, 64 iters) costs +172% per step on the model_18000
  distribution (5,086 pairs) and +1607% on a random mixture (24,906 pairs), against the
  276.85 ms/env-step Gate 0 baseline. Do not integrate without a much faster simplex or an
  analytic narrow phase for most pairs.

- **The Stage 4.18 protected geometry is incomplete and the top control box is hollow
  (2026-12-07).** Under `base_link` the URDF also has `box_link` (top control box, 1.206 x 0.810
  x 0.399 m, hollow), `cr10_base_link`, lidar, d435 and eight wheel/steering links. The current
  safety table omits box/mount/wheels. A single convex hull of the hollow top box fills the
  cavity and reports Link2-box 0.0 mm while the fine mesh is 99.1 mm; a 12-piece convex split
  matches fine at 99.1 mm. The visual chassis hull gives Link5 low 32.8 mm (collision box
  -35.0 mm). The full hybrid 400-sample fine Gate A is not complete: the 106,920-triangle
  chassis exceeds the MeshRef leaf budget, so a decimated fine chassis or hierarchical query
  is required. Tight flat broad phase (266 pairs) does not reduce absolute candidates
  (58,728 random / 29,513 model). Fast GJK with support-plane early stop gives +25% model /
  +209% random env-step overhead, still above the <10% target.

- **Outer-envelope Warp GJK is fast enough on the model distribution (2026-12-09).** A
  64-direction outer polytope (support planes moved +0.5 mm, so the original hull is contained)
  cuts the 4096-env Warp GJK from 44.3 ms to 13.9 ms; with transform 1.9 ms the model_18000
  extra is 15.7 ms (5.7% of the 276.85 ms env step), meeting the <10% target. Random is still
  90.4 ms extra (32.7%) because the broad phase releases 24,906 pairs. The 56-part tight OBB
  table only removes 3-5% of candidates; a two-level broad phase is still required.
- **The full Hybrid Gate A still fails on arm-hull concavity (2026-12-09).** At default the
  hybrid GJK reports Link2-base 0.88 mm vs fine 40.84, Link2-mount 0.00 vs 37.68, Link2-box
  pieces 0.00 vs 150, Link5-gripper 3.17 vs 38.40. Fixed pairs Link6-gripper/d455 and
  Link1-base/mount are adjacency exemptions, but the Link2/Link5 cases are non-adjacent and
  require multi-convex decomposition of the arm links (and tighter chassis/box proxies). The
  400-sample + default/low 12/12 fine Gate A is not complete; do not claim 0 misses or zero
  penalty.

- **The Stage 4.18 arm false contacts came from the MuJoCo collision hull, not the visual
  mesh (2026-12-10).** Using visual-mesh hulls for Link1-6/gripper/d455 fixes Link2-base/mount/
  box false contacts. For the hollow top box, a 48-piece convex split is needed at the extreme
  high poses (12/24/32 pieces still gave 0-11 mm; 48 gave 49.9 mm). With visual arm hulls,
  box 48, visual chassis/lidar hulls, and fixed adjacency exemptions, the 48 region steady
  poses all have zero clearance penalty (default 21.83 mm; low min 15.36; mid 15.95;
  transition 19.08; high 16.39). The 400-sample run is still pending.
- **The 64-direction support-plane outer hull is not a 0.3-0.8 mm envelope.** Measured local
  outer error: Link2 50.3 mm, chassis 131.6 mm, wheel 18.7 mm (p99 43.6/121.1/14.6). Its 5.7%
  model benchmark is invalid; do not use it for Gate A. Exact-hull Warp is +17.4% on model.

- **Stage 4.18 AABB broad phase meets the model performance target on the 56-part benchmark
  (2026-12-10).** At 4096 envs, AABB culling drops 3,436/5,086 model candidates and
  10,326/24,906 random candidates. Model: GJK 13.16 ms + transform 5.49 ms = 18.65 ms extra
  (6.7% of 276.85 ms), meeting <10%; random 202.4 ms extra (73.1%). The full hybrid Gate A is
  still blocked: 400 exact-fine classification was stopped at 154/400 because MeshRef on the
  AABB subsets costs ~4 s/sample. Region steady poses already have zero penalty (default
  21.83, low 15.36, mid 15.95, transition 19.08, high 16.39). The 64-direction outer hull is
  invalid (Link2 50 mm, chassis 132 mm, wheel 19 mm local error). No safety.py change, no
  training.

- **The 400-sample Hybrid Gate A is complete (2026-12-13).** Frozen visual arm hulls, 48-piece
  box, visual chassis/mount/lidar/d435 and eight wheel/steering hulls, fixed flange
  exemptions. Independent AABB-culled fine truth: **0 misses**; 127/1,152 near-pair false
  positives at 15 mm (11.0%), 36/400 extreme-random samples with a conservative penalty.
  Default and all 12/12 low/mid/transition/high steady poses have penalty 0. Artifacts:
  `outputs/stage418/hybrid_gate_a/`.
- **Hybrid performance fails the model env-step gate despite fast standalone GJK
  (2026-12-13).** At 4096 envs, 10 iterations, weights-only model_18000: old box proxy
  6.43 s/iteration, Hybrid 7.95 s = +23.6% (+63 ms/step), above the ≤10% model gate. The
  training-like query set is 56.8 ms standalone vs 16.2 ms old, but the in-env Warp launch
  waits for PhysX, so the standalone 34 ms is not the env-step delta.
- **Stage 4.19 resumes by iteration, not by replaying the checkpoint (2026-12-13).** The
  stock RSL-RL runner starts at the checkpoint's own `iter`, so `--max_iterations 20000`
  would repeat iteration 499 and yield 19,999 new iterations. `scripts/rsl_rl/train.py` now
  has `--resume_next_iteration`, which sets the counter to `loaded_iter + 1`; the Stage 4.19
  run starts at 500 and covers 500–20499. Task `RANGER-CR10-TELEOP-S419` uses
  `RangerCr10Stage419PPORunnerCfg` (`stage419_hybrid_precision_20k_seed42`, save 250).
- **Stage 4.19 selected model_19000 (2026-12-18).** Completed all 20,000 new iterations
  (500–20499). Model selection over 81 checkpoints chose:
  `logs/rsl_rl/stage419_hybrid_precision_20k_seed42/2026-12-15_19-28-52_hybrid_20k_resume/model_19000.pt`.
  Selection 48 episodes: pos 55.1 mm, rot 3.29°, 50/5 76.5%, 30/2 74.2%; default 6 s hold
  6.5 mm / 0.32°, 100% at both thresholds; high_60 6 s hold 59.5 mm / 2.11° / 93.9%.
  Fine-mesh min 24.77 mm (Link4-Link6, no intersection); MuJoCo default 6.70 mm / 0.31°.
  Targets not met: full-space pos ≤30 mm, rot ≤3°, 50/5 ≥85%. FINAL-ONLY Hold-out still
  unread; MuJoCo deployment model not replaced.
- **Long jobs must be detached from the agent shell.** The Stage 4.19 background shell was
  killed at session teardown after iteration 12485 (last checkpoint `model_12250.pt`). Resume
  with `setsid env PPO_METRIC_JSONL=... python ... --resume --load_run <run> --checkpoint
  model_12250.pt --resume_next_iteration --max_iterations 8249`; do not rely on a background
  Bash task for multi-hour runs.
- **Hybrid Control_ProxyFixed is a large control win at a 28.2% wall-time cost
  (2026-12-13).** The same 500-iteration protocol as old Box Control (4096 envs, seed 42,
  weights-only model_18000, LR 3.3e-5) gives selection 50/5 37.9%→74.4%, 30/2 10.4%→36.7%,
  pos 69.34→65.45 mm, rot 8.21→4.88°, default 6 s hold 96.8→81.2 mm, low 113.1→100.1 mm,
  high 50/5 43.3%→80.0%; high_60 success 92.8%→93.3% with pos +7.4 mm. Training time
  3322→4259 s (+28.2%), throughput -22.0%. Hybrid is imported by `safety.py`; no 20k and no
  FINAL-ONLY Hold-out.

## Stage 4.19 archive and refactor baseline (2026-12-20)

- Stage 4.19 candidate archive: `models/ranger_cr10/stage419/` (`model_19000.pt` selected, SHA
  `755ae14b…e175e`; `model_20499.pt` final, SHA `f26ded7d…176d3`; configs `configs/agent.yaml`,
  `configs/env.yaml` from the resume run; manifest lists hashes of geometry, pool and assets).
  Not tagged or published; default MuJoCo `config.yaml` stays Stage 4.10.
- Independent Stage 4.19 MuJoCo config:
  `mujoco/deploy/deploy_mujoco/ranger_cr10/config_full_best_stage419.yaml`; its full-workspace test
  reproduces the recorded `outputs/stage419/mujoco_19000` CSV bit-exactly (default 6.70 mm /
  0.31°, lateral offset −2.98 mm).
- Fixed-input regression baseline: `scripts/ranger_cr10/check_stage419_baseline.py`. On the same
  GPU/env the deterministic rollout is bit-exact across runs (three runs same SHA-256), on
  default and selection target 0 (default mean 6.650 mm / 0.325°, reward 1.065597; selection0
  73.663 mm / 2.485°, reward 0.860429). It records the aliased clearance metrics before reset
  (`clearance_summary_same_object=true`; `reset_extras` has `min_clearance=0.024671` and eight
  component zeros). Use `--reference` to compare after a refactor: obs/action/reward/TCP/q/
  min_clearance/collision are the invariant keys; component clearance metrics are expected to
  become non-zero after the metric fix.
- Audit report: `docs/plans/ARCHITECTURE_AUDIT_2026-12-20.md` (script classification, reverse
  dependencies, confirmed bug mechanism, phase plan).

## Refactor guardrails (2026-12-20)

- `scripts/ranger_cr10/check_stage419_baseline.py` requires a new `--out` every run, never
  overwrites `logs/` or `outputs/`, refuses `--out == --reference`, validates the reference
  before writing, and checks policy SHA, protocol, 117/8 dims, term names/weights, shapes,
  NaN/Inf, empty/missing fields. `--self-test --reference outputs/stage419_regression/fixed_input_baseline_run1.json`
  exercises 24 negative/guard cases without launching Isaac. The four baselines run1–5 are
  byte-identical (`a0b385e8…`); invariants are exact (no noise band needed on this GPU).
- Shared quadruped MuJoCo implementation is `mujoco/deploy/deploy_mujoco/locomotion_deploy.py`;
  the six `<platform>/<platform>.py` are 34-line wrappers (`run_deploy(Path(__file__).parent,
  sleep_scale=...)`; go2_piper 2.0). CLI, YAML resolution relative to the platform dir and
  `{CURRENT_ROOT_DIR}` (= `mujoco/`) are unchanged. Old-vs-new fake-harness equivalence is
  exact (0.0 max diff for trajectories, ctrl, policy inputs; sleep pacing identical).
- First archive batch lives in `scripts/ranger_cr10/archive/{d455,workspace,collision,legacy_experiments}`
  (19 files, see `docs/plans/RUNTIME_AND_TOOLS.md`). Root paths in moved scripts are
  `parents[4]` (repo root); scripts run directly still find `d455_eval_common.py` beside them
  and shared modules via `ROOT/scripts/ranger_cr10`. Do not F401-autofix these historical
  scripts (`import LeggedManip_Lab.tasks` registers gym tasks). 12 of them carry pre-existing
  ruff violations unchanged from HEAD.
- Stage 4.19 recovery gap: `outputs/stage416/target_pool/full_target_pool_stage416.npz` and
  `outputs/stage416/eval_sets/*.json` are gitignored but required by the precision env /
  evaluation; archive them in a tracked location in Phase 3 (planned `datasets/ranger_cr10/`,
  noting `/datasets/` is currently gitignored) and update the hard-coded pool path.
- Pre-commit: `check-added-large-files` `exclude` must keep the `|` alternatives on one YAML
  line (a folded block adds spaces and breaks `^models/`). `check-yaml` skips model-archive
  `configs/`/`params/` run dumps because they contain `!!python/tuple` tags. Stage 4.19
  archive configs carry the Apache header added by `insert-license`; manifest hashes were
  refreshed to match.
