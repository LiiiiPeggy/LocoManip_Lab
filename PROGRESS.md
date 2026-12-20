# PROGRESS.md — Current Project State

Last updated: 2026-12-05. This file is the current snapshot only; detailed ended experiments
and their evidence are in [PROCESS.md](PROCESS.md), [docs/plans/teleop_plan.md](docs/plans/teleop_plan.md)
and the frozen pre-cleanup records
[PROGRESS_ARCHIVE_2026-11-29.md](docs/plans/PROGRESS_ARCHIVE_2026-11-29.md) /
[MEMORY_ARCHIVE_2026-11-29.md](docs/plans/MEMORY_ARCHIVE_2026-11-29.md).

## Current version

| item | value |
|---|---|
| branch | `rangercr10-teleop` |
| Stage 4.15 tag | `v4.15-full-workspace` (annotated, pushed) |
| published policy | `models/ranger_cr10/stage415/model_9000.pt` (tagged Stage 4.15) |
| Stage 4.16/4.17 code archive | `303bd4afd89dbbf584163cf83611437797c7070a` (pushed) |
| Stage 4.17 results commit | `85cfa5ed3ebb34a9d545d09ffe967113d7ef886d` (pushed) |
| latest experimental policy | `models/ranger_cr10/stage416/model_18000.pt` (not a new tag) |
| alternative | Stage 4.15 `model_7000.pt` (strict tracking) |
| not recommended | Stage 4.16 `model_19999.pt` (final, high_60 less stable) |
| current working tree | clean except `M agx` and untracked `check_stage417_sampling.py` / large USD assets |
| Stage 4.16 | completed 2026-12-01; results below |
| Stage 4.17 | four 500-iteration ablations and fixed evaluation completed; results below |
| Stage 4.19 | 20k Hybrid run complete; selected model_19000: default hold 6.5 mm/0.32°, selection 50/5 76.5%, 30/2 74.2%; full-space pos 55.1 mm target not met |

Stage 4.15 is a full low/mid/transition/high end-effector policy on the centered default
pose. Y=0 is kinematically infeasible; the selected default is TCP
`(0.6998, -0.065, 0.4727)` m with joint q
`[0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]`.

## Stage 4.16 precision run (completed 2026-12-01)

- **Training**: 20,000 new iterations, 4096 envs, seed 42, from Stage 4.15 model_9000
  (weights-only, new optimizer, iteration 0), 129,275 s (35 h 54 m), 81 checkpoints
  (model_0 … model_19999), no severe/NaN/OOM. Final rollout: success 93.4%, position
  47.1 mm, orientation 5.64°, proxy collision 0.41%, proxy clearance 13.1 mm.
- **Interface fix**: the Stage 4.15 default q1 was clamped by Isaac's soft limit 0.697
  (hard/URDF 0.94) on every reset, a 53.5 mm reset error; Stage 4.16 sets
  `soft_joint_pos_limit_factor=1.0` in its own env. MuJoCo FK is exact (0.025 mm); zero sag
  ~8 mm; the remaining default error is policy/OOD, not a coordinate bug.
- **Pool**: 1,760 rows = 1,597 Stage 4.15 fine-safe rows + 3 replacements + 160 default
  neighbourhood; 3 Stage 4.15 failures excluded; all new rows fine >=15 mm; counts
  320/480/320/480/160 (default 9.09%). SHA
  `208d904ce1e77a1713310c820273b2dff425a727f1bafdcb740d861dbd857858`.
- **Rewards/network/action scale unchanged**; the controlled change is the reset-limit fix
  plus default-heavy pool.
- **Selected model: `model_18000`** (not model_19999). Selection 16 targets: 50/5 38.1%,
  30/2 10.3%, pos 67.5 mm, rot 8.42°; high_60 84.4%; default 101.9 mm/0%. Held-out 40:
  50/5 58.8%, 30/2 18.0%, pos 60.9 mm, rot 6.17°. 6 s steady: 50/5 43.8%, 30/2 12.5%,
  pos 38.1 mm; default 96.8 mm; high_60 100% at 5°/34.4 mm. Against Stage 4.15 model_9000 in
  the same precision env and targets: 47.1%/8.3%, 64.6 mm, 7.32° — 4.16 is better on all
  four, but the absolute targets (default <=10 mm, pos <=30 mm, rot <=3°, 50/5 >=85%,
  30/2 >=50%) are **not met**. model_16000 is the strict alternative (30/2 15.3%, default
  95.1 mm); high_60 is non-monotonic (10000/15000: 0/12.2%; 16000–19999: 82–84%).
- **Fine trajectory check (model_18000)**: 1,692 samples every 5 steps across selection,
  specials, steady and held-out; 0 intersections, 0 <15 mm, minimum 24.77 mm
  (Link4-Link6). Sampled check, not a continuous-time proof. The new pool itself is fully
  screened (all new rows fine >=15 mm).
- **MuJoCo**: `config_full_best_stage416.yaml`, archived `models/ranger_cr10/stage416/
  model_18000.pt` (SHA `58d468a99a581696e99e3caf02121230148998dfd4bd72ee3f0e3cc2a8883cdc`);
  direct deploy and the preview shim are identical. Default 95.5 mm/2.61° (still failing),
  high 14.5 mm, low 63.7 mm, six directions 8–18 mm, chassis+arm 55.6 mm/0.39 m/s.
- **Paper data**: `outputs/stage416/paper_data/` fig01–fig10 PNG/PDF/SVG;
  `outputs/stage416/ppo_precision_20k_seed42/` raw CSV/JSONL, manifest, fine JSON.
- Committed/pushed in `303bd4a` / `85cfa5e`. Stage 4.15 released weights/tag, 4.10
  deployment and `M agx` untouched.

## Current performance (model_9000, fixed protocol)

| metric | selection (18 targets) | 6 s steady | held-out (40 targets) |
|---|---:|---:|---:|
| 50 mm / 5° stepwise | 31.6% | 37.5% | **62.1%** |
| 30 mm / 2° stepwise | 5.3% | 6.3% | **18.8%** |
| position / orientation | 73.3 mm / 9.34° | — | 58.7 mm / 6.49° |
| Z+0.60/Pitch+30 | 81.1% | 100% (5°) | — |
| default hold | 0% (101.6 mm) | 0% (89 mm) | — |
| MuJoCo high_60 | — | — | 7.7 mm error |

- Fine mesh, model_9000 fixed trajectories: 1,692 samples every 5 steps, 0 intersections,
  0 <15 mm, minimum **24.77 mm** (Link4-Link6). Sampled check, not a proof.
- Training target pool (1,600 rows): 1 intersection, 3 targets <15 mm, all endpoint
  Link3-Link5 at pitch 26-27° near the low x/z edge. The pool and the completed training were
  not modified; see `outputs/stage415/pool_fine_violations.csv`.
- MuJoCo 4.15_full: six directions 10-16 mm, Z+0.60/Pitch+30 7.7 mm, R returns, chassis+arm
  0.377 m/s + 51 mm; low 69 mm, default 89 mm.

## Known issues (open)

1. **Default hold fails** (89-93 mm; TCP y -140/-145 mm from the centreline). The finite pool
   did not contain the exact default; this is a data-coverage failure.
2. **Finite-pool generalisation gap**: 93.7% training rollout vs 31.6% selection / 62.1%
   held-out.
3. **Strict 30/2** remains 18.8% held-out; orientation 6-9° is the limiter.
4. **Z+0.60/Pitch+30** is retained at 7000/9000 but collapses at 8000 (6.7%) and 9999 (5.6%);
   checkpoint selection must keep this target in the loop.
5. **Low region** is the weakest (held-out 67%, 71 mm; MuJoCo 69 mm).
6. Training pool contains 3 unsafe fine targets (1 intersection); a future pool builder must
   run the fine endpoint check before training.

## Current commands

MuJoCo (recommended model, from the repository root; needs a display for the viewer):

```bash
/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
  mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py \
  --config config_full_best.yaml
```

The legacy preview entry is now a thin compatibility shim (same flags, `--demo high` maps to
`--script high`):

```bash
/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
  scripts/ranger_cr10/preview_high_mujoco.py --config config_full_best.yaml
```

Headless smoke / high demo:

```bash
.../python mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py \
  --config config_full_best.yaml --headless --duration 3
.../python mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py \
  --config config_full_best.yaml --headless --script high --duration 16
```

Fixed evaluation (current entry: batched; serial reference):

```bash
.../python scripts/ranger_cr10/eval_full_batched.py \
  --run-dir logs/rsl_rl/stage415_centered_full_10k_seed42/2026-11-26_21-42-00_full_10k_seed42 \
  --plan outputs/stage415/selection_targets.json --tag selection \
  --iterations 0 250 500 1000 2000 3000 4000 5000 6000 7000 8000 9000 9999
.../python scripts/ranger_cr10/eval_full_batched.py \
  --run-dir ... --plan outputs/stage415/heldout_targets.json --tag heldout \
  --iterations 9000 --settle-at-target --steps 60 --settle-steps 20   # steady mode
.../python scripts/ranger_cr10/summarize_full_ppo.py --csv .../eval_selection.csv \
  --raw .../eval_selection_raw.jsonl --out outputs/stage415/ppo_centered_full_10k_seed42
```

Fine geometry, target-pool consistency and paper figures:

```bash
.../python scripts/ranger_cr10/check_eval_fine.py --raw "outputs/stage415/.../eval_*_raw.jsonl" \
  --iterations 9000 --every 5 --out outputs/stage415/ppo_centered_full_10k_seed42
.../python scripts/ranger_cr10/validate_full_target_pool.py --workers 10
.../python scripts/ranger_cr10/check_stage415_consistency.py
.../python scripts/ranger_cr10/plot_stage415.py
```

Training (not to be started this round; recipe preserved):

```bash
.../python scripts/rsl_rl/train.py --task RANGER-CR10-TELEOP-FULL --headless \
  --num_envs 4096 --max_iterations 10000 --save_interval 250 --seed 42 \
  --resume --load_run baseline_model_7000 --checkpoint model_7000.pt \
  --load_weights_only --run_name <new_run>
```

## Next steps (Stage 4.18)

1. Gate 0: weights-only resume from model_18000 at a stable LR / 4096 envs, first-update
   KL < 0.2 and no selection-set collapse; do not proceed to reward ablations otherwise.
2. Dense/continuous target sampling with explicit default/centreline and boundaries; do not
   reuse only the finite 1,600-row pool.
2. Fine endpoint check inside pool construction; exclude the three known unsafe rows.
3. Improve orientation accuracy to raise strict 30/2 success.
4. Add a Z+0.60/Pitch+30 retention gate in checkpoint selection/early stopping.
5. Re-measure default hold and low-region accuracy first.

## Documentation map

- [AGENTS.md](AGENTS.md): working rules and protections.
- [MEMORY.md](MEMORY.md): durable contracts and verification rules.
- [PROCESS.md](PROCESS.md): engineering history, failed attempts, design decisions.
- [docs/plans/teleop_plan.md](docs/plans/teleop_plan.md): detailed stage plan/history.
- [docs/plans/RUNTIME_AND_TOOLS.md](docs/plans/RUNTIME_AND_TOOLS.md): current runtime chain,
  entry points, historical tools and collision dependency index.
- Frozen archives: [PROGRESS_ARCHIVE_2026-11-29.md](docs/plans/PROGRESS_ARCHIVE_2026-11-29.md),
  [MEMORY_ARCHIVE_2026-11-29.md](docs/plans/MEMORY_ARCHIVE_2026-11-29.md).

## Engineering cleanup (2026-11-29)

- `preview_high_mujoco.py` is now a thin `os.execv` shim (no argparse, no `sys.argv`
  rebuild, no monkeypatch); the deploy owns `--script demo|high`. Direct deploy and the shim
  produce identical status lines for the same config and duration.
- Fixed a real demo defect found during the move: the high timeline raised Z before moving Y,
  so the region-aware clamp correctly stopped at Z+0.40. The timeline now moves Y into the
  high envelope first and reaches Z+0.60/Pitch+30 (53 mm error at the final hover).
- Added `check_stage415_consistency.py` (YAML previews, archived manifest, run `env.yaml`,
  workspace constants, weight hashes) and `eval_common.py` (shared plan loader and pose-error
  definition for the serial and batched full evaluators).
- Equivalence checks: archived actor outputs bit-identical; full-env smoke identical
  (8D/117D, default q/TCP, reset 1.0, pool fractions, no NaN); MuJoCo direct vs shim identical;
  batched evaluation before/after the shared helpers differs by at most 6.5e-6 mm with
  identical success flags. Serial vs batched remain separate: on a model_0 low target they
  differ by 0.4 mm and 18 mm (both far from 50 mm, success 0%), so they are not treated as
  interchangeable physics; the serial script remains the reference.
- Historical scripts are retained; see `docs/plans/RUNTIME_AND_TOOLS.md`.

## Stage 4.17 default-pose diagnosis and single-variable ablations (2026-12-02)

- **q1 action reporting corrected**: the initial action at the default observation was q1
  ≈ −2.08 (target delta −0.5206 rad); the "action_at_default" field in the Stage 4.16 report
  was the **final action after 30 steps** q1 −2.668 (delta −0.6671, target 0.1468, matching
  q_policy_hold 0.14686). `clip_actions` is null and the joint action has no clip; the
  discrepancy was initial-vs-final reporting, not clipping.
- **soft-limit effect**: Stage 4.16 sets `soft_joint_pos_limit_factor=1.0` for all joints
  (q1 soft 0.697 -> hard 0.94); reset q1 is 0.813893. `dof_pos_limits` now penalises at the
  hard limits; physical hard limits unchanged. q1 default margin to hard upper is 0.126 rad.
- **Default coverage is still tiny**: exact default 1/1760 (0.057%); default neighbourhood
  160/1760 (9.09%); base standing 0.25. Joint exact-default + zero-base is 0.014% of
  resamples (~0.047% of 20 s episodes); default-neighbourhood + zero-base is 2.27%
  (~7.4% of episodes). Target hold 4-8 s. This is insufficient for exact default hold.
- **Reward response**: coarse position `4.5*exp(-(d/0.3162)^2)` is near-saturated at small
  errors (gradient 0.90/m at 10 mm, 1.79/m at 20 mm); fine `0.5*exp(-(d/0.10)^2)` adds only
  ~10-20% there. Orientation is linear `-4*angle` (constant -4/rad). B uses -6, C uses a
  fine weight 1.5 (triples small-error gradient), A uses default_ratio 0.20 + standing 0.50
  (joint default+zero 10% of resamples).
- **Ablations completed** (1024 envs, 500 iterations = model_499, seed 42, weights-only from
  model_18000). Fixed evaluation at 0/250/499 on the 16-target selection set + default/high_60
  specials:

| arm | sel 50/5 | sel 30/2 | pos | rot | default pos | high_60 | high_60 50/5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| model_18000 (init) | 38.1% | 10.3% | 67.5 mm | 8.42° | 101.9 mm | 79.8 mm | 84.4% |
| Control (499) | 32.8% | 10.5% | 77.3 mm | 8.26° | 92.0 mm | 94.6 mm | 80.0% |
| A default sampling | **38.0%** | 10.7% | **68.7 mm** | 8.50° | 96.5 mm | 86.4 mm | 82.2% |
| B orientation -6 | **38.6%** | **11.0%** | 78.2 mm | **7.01°** | 98.7 mm | 93.2 mm | 82.2% |
| C fine 1.5 | 23.3% | 0.6% | 84.8 mm | 8.44° | **74.1 mm** | 102.2 mm | **3.3%** |

  No arm is a stable full-workspace improvement over Control: A keeps the selection set and
  high_60 but default is still 96.5 mm/0%; B improves orientation only and loses position;
  C improves default position but destroys high_60 (3.3%). Default sampling alone is not the
  missing mechanism. The initial model_18000 remains the best overall checkpoint; the next
  step needs a localised default/fine mechanism, not another global reward weight.

## Stage 4.18 Gate 0 and Gate 1 (2026-12-05)

- **Gate 0 passed.** 4096 envs, LR 3.3e-5, weights-only from model_18000, 500 iterations:
  first-update `kl_mean=0.0245` (<0.2), second 0.0084; model_0 selection 38.0%/10.4% at
  68.5 mm/8.02° (no 22% collapse); 250 37.2%/10.2%; 499 **37.9%/10.4%** at 69.3 mm/8.21°;
  high_60 at 499 **83.3%**, default 99.1 mm/0%. The stable resume closes the Stage 4.17
  first-update shock.
- **Gate 1 results** (same 4096 env / LR 3.3e-5 / 500 iter / model_18000; 0/250/499 fixed
  selection, 3 seeds):

| arm | sel 50/5 | sel 30/2 | pos | rot | low pos | default | high_60 | first KL | final VL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial model_18000 | 38.1% | 10.3% | 67.5 mm | 8.42° | 112.3 mm | 101.8 mm | 84.4% | — | — |
| Control-Fixed | 37.9% | 10.4% | 69.3 mm | 8.21° | 113.1 mm | 99.1 mm | 83.3% | 0.0245 | 0.746 |
| M1_Default | 38.0% | 8.9% | 73.3 mm | 7.69° | 117.8 mm | 96.0 mm | 82.2% | 0.0201 | 0.784 |
| M2_PoseSync | **38.4%** | **10.6%** | **68.8 mm** | **7.76°** | **111.8 mm** | 95.4 mm | **83.3%** | 0.0268 | 0.962 |
| M3_Combo | 38.2% | 5.7% | 72.6 mm | 7.92° | 112.6 mm | **94.1 mm** | 81.1% | 0.0221 | 1.034 |

  - No mechanism fully passes the proposed gate: M2 is the only arm with high_60 >=82% and
    both 50/5 and 30/2 above model_18000 (38.4/10.6 vs 38.1/10.3), and it improves orientation
    and default vs Control, but default is still 95.4 mm/0% — not a significant drop.
  - M1/M3 default action sampling/penalty lowers default somewhat but degrades strict 30/2;
    M3 also drops high_60 to 81.1%. Deep default hold is not solved by these local terms.
  - Base velocity errors (training): Control 0.159/0.129, M1 0.126/0.120, M2 0.159/0.129,
    M3 0.127/0.123 (m/s / rad/s). Joint-limit check on 1,440 evaluated steps per arm: minimum
    slack 0.140-0.165 rad, 0 steps within 0.02 rad; no limit event.
  - The Stage 4.18 FINAL-ONLY hold-out was not read. No 20k training was started.
  - Recommendation: use M2_PoseSync as the only near-candidate, but do not launch a long run
    until a stronger default-local mechanism (without changing the target distribution) is
    tested; M1's sampling/action penalty and M3's combination are not promotable.
- **Step 1 default-reward audit (2026-12-05): blocked before Step 2.** In the precision env,
  exact default target, 10 zero settle + 30 measured: zero-action weighted reward is
  **8.6728/step (26.018 total)** vs model_18000 **9.4431/step (28.329 total)** — zero is
  *lower*. The hidden term is `arm_sensor_clearance` (+2.0): zero is **-2.000/step**, policy
  -0.192/step. At the authored default the box proxy reports `Link2-lidar 0.00 mm` (overlap),
  `Link2-base 7.49`, `Link3-Link5 6.70`, `Link4-Link6 12.10` mm, all inside the 15 mm margin;
  the fine meshes at the same q are **51.61 / 37.68 / 31.51 / 24.96 mm**, no intersection.
  This is a proxy false positive: the default is safe geometrically but pays the maximum
  clearance penalty, so the policy is rewarded to leave the default by +1.81/step. M1/M2/M3
  add at most +0.5/step and cannot reverse it; M1's -0.02 action penalty is -0.384/step and
  its sigma=30 mm position kernel is ~1.5e-5 at the 97 mm policy error. No Step 2 run, no new
  config, no 20k, hold-out untouched. Full table:
  `outputs/stage418/diagnostics/step1_reward_audit.md`.
- **Region clearance audit and proxy repair attempt (2026-12-06): Gate A not passed.**
  At model_18000's 70-step target-held steady poses (seed 42), the fine-mesh minimum is
  24.8-38.4 mm in every region, while the current box proxy reports 0-19.5 mm and charges the
  clearance penalty in low, mid, transition and high. The default fine minimum is 24.96 mm
  (Link4-Link6), 31.51 (Link3-Link5), 37.68 (Link2-base), 51.61 (Link2-lidar); the box proxy
  is 0.00 (Link2-lidar). Candidate repairs (OBB lidar, one OBB per collision geom, axis slabs,
  recursive convex-hull splits with 2-32 OBBs, z-bands) reduce the default penalty from -2.0
  to -0.58...-0.69, but never near zero: Link2-base stays 7.48 mm and Link4-Link6 12.10 mm
  because a box corner, not the mesh, is closest. Gate A's false-positive elimination fails,
  so no source proxy change and no `Control_ProxyFixed` training were started. Full tables:
  `outputs/stage418/diagnostics/region_clearance.md`.
- **GJK feasibility audit (2026-12-07): accuracy passes, throughput does not.** Offline
  `convex_distance.gjk_distance` on the existing collision hulls reproduces MuJoCo collision
  distance on the 400 official pressure poses: 0 misses, 0 near-misses, 0 false positives at
  15 mm, clear diff median 0 mm, max +0.309 mm. At the default GJK min is 24.96 mm (penalty 0;
  zero-action new total 10.6728 vs model_18000 9.6356). Mid/transition/high steady poses are
  >=19.83 mm; low has 3/12 Link5-chassis contacts because the **chassis collision box** is
  -35.0 mm while the visual `base_ranger_link` mesh is 75.5 mm clear. Replacing the chassis box
  with the visual mesh hull gives 66.4 mm at low and 302-310 mm at default. The n=32 OBB 7.65
  was a box corner; GJK gives 38.66 on the same pair. Throughput at 4096 envs: model_18000
  distribution 5,086 candidate pairs (2.22%, 1.24/env), box 18.2 ms + GJK 471.8 ms + transform
  3.7 ms = +172% over the 276.85 ms/env-step baseline; random/operating mixture 24,906
  candidates (10.86%, 6.08/env), GJK 4,422 ms = +1607%. Prototype max_iter 64, 14-subset
  simplex. Do not integrate yet. Full report:
  `outputs/stage418/gjk_validation/SUMMARY.md`.
- **Hybrid audit follow-up (2026-12-07): the protected set was incomplete.** `base_link` also
  carries the hollow top control box `box_link`, the CR10 mount, lidar/d435 and eight
  wheel/steering links. The current proxy omits the box, mount and wheels. A single convex hull
  of the hollow top box gives Link2-box 0.0 mm vs fine 99.1 mm; a 12-piece convex split gives
  99.1 mm. The visual chassis hull gives Link5 low 32.8 mm (collision box -35.0 mm). Full
  hybrid 400-sample fine Gate A is still open because the 106,920-triangle chassis exceeds the
  `MeshRef` leaf budget and needs a decimated fine chassis or hierarchical query. Tight flat
  broad phase (266 pairs) gives 58,728/29,513 candidates (5.39%/2.71%) — worse in absolute
  terms than the 56-pair table. Fast GJK early stop: model 66.1 ms GJK + 3.1 ms transform =
  +25.0% vs the 276.85 ms step; random +209%. Still above the <10% target. No source change,
  no training.

- **Outer-envelope Warp GJK and hybrid default diagnostic (2026-12-09).** A 64-direction
  outer polytope (support planes +0.5 mm, original hull contained) cuts the 4096-env Warp GJK
  from 44.3 ms to **13.9 ms**; with 1.9 ms transform the model_18000 extra is **15.7 ms =
  5.7%** (meets <27 ms / <10%), while random is 76.5 + 13.8 = 90.4 ms (32.7%). The full Hybrid
  default scan still shows non-adjacent false contacts: Link2-base 0.88 vs fine 40.84 mm,
  Link2-mount 0.00 vs 37.68, Link2-box pieces 0.00 vs 150, Link5-gripper 3.17 vs 38.40.
  Link6-gripper/d455 and Link1-base/mount are fixed adjacency exemptions, but the Link2/Link5
  cases need multi-convex arm decomposition and tighter chassis/box proxies. Full 400-sample
  + default/low 12/12 Gate A remains open. No source change, no training.

## Stage 4.18 final Gate A and performance gate (2026-12-13)

- **400-sample Hybrid Gate A completed.** The frozen geometry is the visual arm hulls, the
  48-piece hollow top box, visual chassis/mount/lidar/d435 and eight wheel/steering hulls,
  with the fixed flange exemptions. All 400 pressure samples and the default pose were run
  with independent AABB-culled fine-mesh truth. Result: **0 misses**; 127 false-positive
  pair decisions at 15 mm out of 1,152 fine-checked near pairs (11.0%); 36/400 samples had a
  proxy penalty where the true mesh minimum was >15 mm (all extreme random; default and all
  12/12 low/mid/transition/high steady poses have penalty 0). The false positives are the
  expected conservatism of a convex hull that contains a non-convex visual mesh; none is a
  missed contact. Artifact: `outputs/stage418/hybrid_gate_a/hybrid_gate_a.json` and the eight
  `pressure_samples_shard*of8.jsonl` checkpoints.
- **Old/new env-step A/B at 4096 envs (same seed, weights-only model_18000, 10 iterations).**
  Old box proxy 6.43 s/iteration; Hybrid 7.95 s/iteration = **+23.6%**, i.e. +63 ms on the
  276.85 ms step. The training-like 4096 query set measured 56.8 ms standalone vs 16.2 ms for
  the old proxy, but the in-env cost is higher because the Warp launch waits for PhysX. The
  model gate is ≤10%, so the performance gate is **not passed**.
- **safety.py was integrated for the A/B, then reverted.** The candidate implementation is
  `mdp/safety_hybrid.py` + `mdp/warp_gjk.py` + `mdp/hybrid_geometry.json`; it is not imported
  by `safety.py` now. No `Control_ProxyFixed`, no 20k, no FINAL-ONLY Hold-out read.
- The default-pose reward audit with the candidate active gave zero clearance penalty for
  both zero action and the policy (default fine min 37.7 mm), so the old false -2.0/step at
  the authored pose is removed by the Hybrid geometry. The earlier old-proxy audit
  (`default_reward_breakdown.json`) is retained as evidence of the failure.

## Stage 4.18 Control_ProxyFixed (2026-12-13, 500 iterations)

Hybrid was re-integrated into `safety.py` with the original reward formula/weight/15 mm
margin; the 48 box pieces are aggregated by the per-environment minimum, so one physical
entity pair cannot be penalised twice. No M1/M2/M3 code is active.

Training (4096 envs, seed 42, weights-only Stage 4.16 `model_18000`, LR 3.3e-5, 500 iters,
identical network/pool/117D/8D/action scale): first KL 0.046, final KL 0.0109, no NaN. Old
Control was the already-completed Gate 0 run with the same initialization and protocol, so it
was reused rather than retrained.

Fixed evaluation (same plans/protocol, `model_499.pt`, 48 selection episodes x 3 seeds):

| metric | old Box Control | Hybrid Control | delta |
|---|---:|---:|---:|
| selection pos mean | 69.34 mm | **65.45 mm** | -3.9 mm |
| selection rot mean | 8.21° | **4.88°** | -3.3° |
| selection 50 mm/5° | 37.9% | **74.4%** | +36.5 pp |
| selection 30 mm/2° | 10.4% | **36.7%** | +26.3 pp |
| low region pos | 113.1 mm | **100.1 mm** | -13.0 mm |
| mid region 50/5 | 22.2% | **86.7%** | +64.5 pp |
| transition 50/5 | 44.2% | **87.8%** | +43.6 pp |
| high region 50/5 | 43.3% | **80.0%** | +36.7 pp |
| default 6 s hold pos | 96.8 mm | **81.2 mm** | -15.6 mm |
| default 6 s hold rot | 2.46° | **1.84°** | -0.62° |
| high_60 6 s hold pos | 53.3 mm | 60.7 mm | +7.4 mm |
| high_60 6 s hold 50/5 | 92.8% | **93.3%** | +0.5 pp |

Training time: old 3322.24 s (14,794 env-steps/s), Hybrid 4258.79 s (11,541 steps/s):
**+28.2% wall time, -22.0% throughput**, inside the temporary ≤30% short-run gate. Safety:
training min_clearance 19.9 mm, zero collision, final `success` 0.947; evaluation contact
steps 0. Artifacts: `outputs/stage418/proxyfixed/` and
`logs/rsl_rl/stage418_gate0/2026-12-13_15-25-39_proxy_fixed_hybrid/`.

Conclusion: the old box proxy was a material cause of the default/low/mid control
degradation; this is a strong single-seed result, not a multi-seed proof. 20k was not started
and the FINAL-ONLY Hold-out was not read.

## Stage 4.19 formal 20k Hybrid run (started 2026-12-13)

- Task `RANGER-CR10-TELEOP-S419`, runner `RangerCr10Stage419PPORunnerCfg`;
  experiment `stage419_hybrid_precision_20k_seed42`, save interval 250.
- Resumed the full training state (actor, critic, optimizer moments) from
  `logs/rsl_rl/stage418_gate0/2026-12-13_15-25-39_proxy_fixed_hybrid/model_499.pt`
  through the `baseline_hybrid_500` symlink.
- Added `--resume_next_iteration` to `scripts/rsl_rl/train.py`: the stock runner replays the
  checkpoint iteration, so the flag starts at 500 and the 20,000 requested iterations cover
  500–20499. A 64-env smoke confirmed `model_500.pt` / `model_501.pt` are new files and the
  loaded state is finite.
- Run directory: `logs/rsl_rl/stage419_hybrid_precision_20k_seed42/2026-12-13_19-35-39_hybrid_20k/`;
  metrics: `outputs/stage419/training_metrics.jsonl`.
- Frozen: Hybrid geometry (visual hulls, 48-piece box, 15 mm), reward formula/weights,
  default pose, 1760-row pool, 117D/8D, action scale 0.25, network and PPO hyper-parameters.
  No M1/M2/M3, no IK teacher, no collision-performance work.
- First iteration KL 0.008, LR 3.3e-5, min_clearance 19.4 mm, no NaN. Training is expected to
  take roughly 47 h at the observed 8.5 s/iteration. The FINAL-ONLY Hold-out was not read.
- **Interruption and resume (2026-12-15).** The first background shell was terminated when the
  session ended at iteration 12485; the last complete checkpoint was `model_12250.pt`
  (11,750 new iterations, 58.8% of 20k). Health at that point: KL 0.0138, LR 1e-5, training
  50/5 92.9%, 30/2 56.1%, position 31.6 mm, orientation 2.37°, min_clearance 19.7 mm, zero
  collision. Resumed detached with `setsid` from `model_12250.pt` under
  `--resume_next_iteration --max_iterations 8249`, starting at iteration 12251 and ending at
  20499 (8,249 remaining). New run:
  `logs/rsl_rl/stage419_hybrid_precision_20k_seed42/2026-12-15_19-28-52_hybrid_20k_resume/`;
  metrics in `outputs/stage419/training_metrics_resume.jsonl`.
- **Completed (2026-12-18).** All 20,000 new iterations finished at iteration 20499. Selection
  scan over all 81 checkpoints (48 episodes each) selected **model_19000.pt** as the best
  balance: selection pos 55.1 mm, rot 3.29°, 50/5 76.5%, 30/2 74.2%; low/mid/transition/high
  50/5 43.1/87.8/88.1/87.2%. Default 6 s hold 6.5 mm / 0.32° (100% at both thresholds),
  high_60 6 s hold 59.5 mm / 2.11° / 93.9% 50/5. Targets met: default ≤10 mm/1°, 30/2 ≥50%,
  high_60 preserved. Not met: full-space pos ≤30 mm (55.1), rot ≤3° (3.29), 50/5 ≥85%
  (76.5). Fine-mesh check on 19000 selection trajectories: min 24.77 mm (Link4-Link6), no
  intersection. MuJoCo default: 6.70 mm / 0.31°, lateral offset -2.98 mm.
  Artifacts: `outputs/stage419/eval_selection_scan*.csv`,
  `outputs/stage419/eval_special_top.csv`, `eval_steady_special_top.csv`,
  `outputs/stage419/checkpoint_fine_collision.json`, `outputs/stage419/mujoco_19000/`.

## Technical debt

- Many historical stage scripts remain under `scripts/ranger_cr10/` (186 files); they are
  retained because evaluation, collision and paper reports still reference them. The index in
  `docs/plans/RUNTIME_AND_TOOLS.md` distinguishes current from historical.
- `eval_full_checkpoints.py` is kept as the serial reference; `eval_full_batched.py` is the
  current runner. They intentionally share the protocol but not the batching implementation.
- The Stage 4.15 sampler still carries curriculum/replay/reach-table branches used by older
  envs; the Stage 4.15 env uses only the target pool. Do not change its RNG semantics without a
  sampling-equivalence test.

- **Hybrid geometry correction (2026-12-10): region Gate A passes; 400-sample run pending.**
  Arm parts now use visual-mesh hulls (the MuJoCo collision hull was the source of the
  Link2 false contacts). With visual arm hulls, a 48-piece convex split of the hollow top box,
  visual chassis/lidar hulls, and fixed adjacency exemptions (Link6-gripper/d455,
  Link1-base/mount), the 48 region steady poses give: default 21.83 mm, low min 15.36 mm,
  mid 15.95, transition 19.08, high 16.39, **all penalties 0**. The 400 pressure run is still
  in progress. A 64-direction support-plane outer hull was measured to have local errors of
  50 mm (Link2), 132 mm (chassis) and 19 mm (wheel), so it is **not** a valid 0.3-0.8 mm outer
  envelope and its 5.7% benchmark must not be used; exact-hull Warp remains 44.3 ms GJK +
  3.9 ms = +17.4% on model. safety.py unchanged, no training.

- **Stage 4.18 final Gate A / AABB benchmark status (2026-12-10).** Hybrid geometry with visual
  arm hulls, 48-piece hollow box, visual chassis/lidar hulls and fixed adjacency exemptions:
  default 21.83 mm, low min 15.36, mid 15.95, transition 19.08, high 16.39; **all region
  penalties 0**. The 400 pressure run remains incomplete because exact AABB-culled MeshRef
  queries are ~4 s/sample; 154/400 were classified before stopping. AABB broad phase in the
  4096-env Warp benchmark drops 3,436/5,086 model candidates and 10,326/24,906 random
  candidates: model GJK 13.16 ms + transform 5.49 ms = **18.65 ms extra (6.7%)**, random
  157.4 + 45.0 = 202.4 ms (73.1%). Exact-hull Warp without AABB was 17.4% model / 130% random.
  The 64-direction outer hull is invalid (50/132/19 mm local error). No safety.py change, no
  Control_ProxyFixed, no Hold-out.

## Architecture refactor Phase 0–1 (2026-12-20)

- **Phase 0 audit** written to `docs/plans/ARCHITECTURE_AUDIT_2026-12-20.md`: 192 scripts under
  `scripts/ranger_cr10` (50,751 lines; ACTIVE 16 / SHARED 17 / REFERENCE 38 / HISTORICAL 120 /
  DUPLICATE 1), 91 `sys.path.insert` files, 47 registered envs (19 Ranger CR10), reverse deps on
  `workspace_limits.py`, the target pools and `phys_proxy.py`. The Stage 4.19 clearance metric
  bug is confirmed and its mechanism documented (§4 of the audit).
- **Stage 4.19 protection (Phase 1)**: `models/ranger_cr10/stage419/` now holds copies of
  `model_19000.pt` (SHA `755ae14bfcb944a07cb842c6804ce6a69907acf60938ee02ce411a664e2e175e`) and
  `model_20499.pt` (SHA `f26ded7d845afaf2842ac0aabcfd61dd3ebcb82c33f708ceb647d5f19b6176d3`),
  both run `params/` configs in `configs/`, evaluation summaries in `evaluation/`,
  `manifest.json` and `README.md`. Candidate status: no tag, no deployment change.
- **Independent MuJoCo config**: `mujoco/deploy/deploy_mujoco/ranger_cr10/config_full_best_stage419.yaml`
  points at the archive `model_19000.pt`; 4.10/4.15/4.16 configs unchanged.
- **Fixed-input regression baseline**: `scripts/ranger_cr10/check_stage419_baseline.py` records
  obs/action/reward/reward terms/TCP/q/min_clearance/collision for the deterministic actor of
  model_19000 on fixed targets (default + selection target 0). Artifacts:
  `outputs/stage419_regression/fixed_input_baseline_run{1,2,3}.json` (byte-identical SHA
  `a0b385e87f34303a8970ecfb4dd746a198bf991a7a7f48aa8698c2720be71066`), MuJoCo check
  `outputs/stage419_regression/mujoco_stage419_config_check/` (CSV identical to
  `outputs/stage419/mujoco_19000/`). The baseline also reproduces the metric bug:
  `reset_extras` shows `min_clearance` 0.024671 m with all eight component clearance values 0.
- Next: Phase 2 script archival, Phase 3 runtime dependency extraction, Phase 4 collision metric
  fix (with this baseline as the before/after comparator), Phase 5 config consolidation.

## Architecture refactor Phase 1.5 / 2A / 2B (2026-12-20)

- **Phase 1.5 baseline hardening**: `scripts/ranger_cr10/check_stage419_baseline.py` now
  requires `--out` (new filename every run), refuses `--out == --reference` (resolved path /
  samefile), refuses overwriting existing artifacts under `logs/` or `outputs/` even with
  `--overwrite`, reads and validates the reference before any write, and validates policy
  SHA-256, protocol seed/settle/measured, 117-D obs, 8-D action, reward term names/weights,
  every array shape (explicit shape equality, no broadcasting), NaN/Inf, empty arrays and
  missing fields. `--self-test --reference <baseline>` runs 24 negative/positive comparator and
  path-guard cases (24/24 pass, writes nothing). Reruns `fixed_input_baseline_run4.json` and
  `fixed_input_baseline_run5_phase2b.json` are byte-identical to run1–3
  (`a0b385e87f34303a8970ecfb4dd746a198bf991a7a7f48aa8698c2720be71066`); all invariant
  `max_abs_diff = 0`.
- **Phase 2A quadruped deploy**: shared implementation
  `mujoco/deploy/deploy_mujoco/locomotion_deploy.py` (309 lines) plus six 34-line platform
  wrappers replace six 301-line copies (1806 → 513 lines, −1293, −71.6%). A fake
  viewer/keyboard/clock old-vs-new harness (420 steps, policy input recorded) gives
  `traj/ctrl/policy_input max_abs_diff = 0.0` for all six platforms on `config.yaml` and for
  the five platforms with `config_wbc.yaml`; sleep pacing is identical and go2_piper keeps
  its 2× multiplier (0.004 vs 0.002). `--help` identical. Real-viewer smoke (`ago_z1`,
  0.6 s temp config) segfaults identically for HEAD and refactored scripts in this display
  environment (pre-existing viewer/GL limitation, not the refactor).
- **Phase 2B script archive batch 1**: 19 scripts moved to `scripts/ranger_cr10/archive/`
  (`d455/` 12, `workspace/` 3, `collision/` 3, `legacy_experiments/` 1). `summarize_d455_three_views.py`
  and `plot_training.py` reclassified REFERENCE → HISTORICAL (reporting/diagnostics of finished
  experiments, not reference validation); `d455_eval_common.py` moved with its only two
  consumers. 16 scripts had `parents[2]`/3×dirname root paths updated to the new depth; usage
  docstrings updated; `RUNTIME_AND_TOOLS.md` has the archive index. Verification: 19/19
  py_compile, ROOT resolves to repo root, referenced resources exist, local imports resolve,
  17/17 argparse scripts `--help` exit 0. 7 files are ruff-clean; 12 carry pre-existing ruff
  violations identical to HEAD (0 new violations; not auto-fixed because e.g.
  `import LeggedManip_Lab.tasks` is a registration side-effect an F401 autofix would remove).
- **Acceptance re-check**: model SHA-256 unchanged; run1–3 baseline SHA unchanged; env
  registration 47 rows / 19 Ranger; Ranger CR10 MuJoCo `config_full_best_stage419.yaml`
  reproduces recorded CSV byte-for-byte (6.701 mm / 0.307°, 619 rows); ruff check + format pass
  on all refactor-authored files.
- **Stage 4.19 recovery check**: training/eval code (incl. Stage 4.18/4.19 modules and
  `train.py --resume_next_iteration`) is committed at `e21e1c7`; robot URDF/USD/MJCF are
  tracked; weights/configs are in the untracked archive. Still **not git-restorable**: the
  1,760-row target pool (`outputs/stage416/target_pool/full_target_pool_stage416.npz`, 88 KB)
  and eval plans (`outputs/stage416/eval_sets/*.json`) live in gitignored `outputs/` and are
  referenced by absolute-path code; regression baselines are also in `outputs/`. Recommended
  Git additions: `models/ranger_cr10/stage419/`, `config_full_best_stage419.yaml`,
  `check_stage419_baseline.py`, audit doc, the Phase 2A/2B changes and this round's doc edits,
  plus (after confirming) `check_stage417_sampling.py`; archive the pool/eval plans into a
  tracked location in Phase 3. Not recommended: the large `ranger_cr10_simple` USD assets
  (historical SIMPLECOLL) and `agx` submodule move.
- **pre-commit fixes for the archive commit**: the `check-added-large-files` exclude was a
  folded YAML block, so the `^models/` alternative had a leading space and never matched the
  5.1 MB `.pt` files; joined the alternatives into one regex. `check-yaml` now excludes
  `models/**/(configs|params)/*.yaml` run-dump snapshots (`!!python/tuple` tags). The archive
  config copies received the Apache header / trailing newline fixes from the hooks and the
  manifest hashes were refreshed (manifest self-check: 0 mismatches).
