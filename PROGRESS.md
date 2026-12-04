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
| Stage 4.18 | Gate 0 stable-resume check is next; no long training started |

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

## Technical debt

- Many historical stage scripts remain under `scripts/ranger_cr10/` (186 files); they are
  retained because evaluation, collision and paper reports still reference them. The index in
  `docs/plans/RUNTIME_AND_TOOLS.md` distinguishes current from historical.
- `eval_full_checkpoints.py` is kept as the serial reference; `eval_full_batched.py` is the
  current runner. They intentionally share the protocol but not the batching implementation.
- The Stage 4.15 sampler still carries curriculum/replay/reach-table branches used by older
  envs; the Stage 4.15 env uses only the target pool. Do not change its RNG semantics without a
  sampling-equivalence test.
