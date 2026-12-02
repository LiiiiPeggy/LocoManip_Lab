# Runtime chain, entry points and tool index

This index answers "what actually runs today" and "which historical script is still evidence".
It is a map, not a replacement for PROGRESS.md or PROCESS.md.

## Current Stage 4.15 chain

```text
scripts/rsl_rl/train.py --task RANGER-CR10-TELEOP-FULL
  -> config/ranger_cr10/teleop_full_env_cfg.py
       -> workspace_limits.STAGE415_DEFAULT_Q / TCP / FULL_REGIONS / FULL_REGION_RATIOS
       -> commands.ee_pose.target_pool_path = scripts/ranger_cr10/full_target_pool.npz
  -> mdp/pose_command_teleop.py : UniformTCPBodyPoseCommand
       (_resample_command: target_pool -> region_boxes -> ranges; replay only if configured)
  -> agents/rsl_rl_ppo_cfg.py : RangerCr10TeleopFullPPORunnerCfg
  -> logs/rsl_rl/stage415_centered_full_10k_seed42/<run>/model_*.pt
```

Target-pool construction and safety:

```text
scripts/ranger_cr10/build_full_target_pool.py     # continuous IK + 0.05 rad slack (legacy build)
scripts/ranger_cr10/validate_full_target_pool.py  # fine mesh at midpoint and endpoint (current check)
scripts/ranger_cr10/full_target_pool.npz + .json  # 1,600 rows, 320/480/320/480
outputs/stage415/pool_fine_violations.csv          # 1 intersecting + 2 <15 mm rows (local evidence)
```

MuJoCo:

```text
mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py   # single parser / loop
  --config config_full_best.yaml                                  # archived model_9000
  --config config_full.yaml                                       # Stage 4.15 preview, model_7000
  --config config_high060.yaml                                    # Stage 4.14 preview
  --config config.yaml                                            # unchanged 4.10 deployment / model_9999
scripts/ranger_cr10/preview_high_mujoco.py                        # thin compatibility shim -> deploy
mujoco/.../keyboard_teleop.py                                     # region-aware 4.15_full clamps
mujoco/.../ranger_policy.py                                       # obs/action/TCP helpers, config defaults
```

Current evaluation and paper data:

```text
scripts/ranger_cr10/eval_full_batched.py        # current 13-checkpoint runner (N envs in parallel)
scripts/ranger_cr10/eval_full_checkpoints.py    # serial reference, same protocol
scripts/ranger_cr10/summarize_full_ppo.py       # stepwise/steady/continuous + selection ranking
scripts/ranger_cr10/check_eval_fine.py          # fine mesh on raw evaluated q (every N steps)
scripts/ranger_cr10/plot_stage415.py            # figures 1-10 + workspace_layers.csv
scripts/ranger_cr10/check_stage415_consistency.py  # defaults/YAML/manifest/env.yaml/weights
outputs/stage415/selection_targets.json         # checkpoint selection only
outputs/stage415/heldout_targets.json           # final generalisation only
outputs/stage415/ppo_centered_full_10k_seed42/  # raw CSV/JSONL, fine JSON, summaries
outputs/stage415/paper_data/                    # figures PNG/PDF/SVG + comparison CSVs
```

## Current vs historical

| class | examples | status |
|---|---|---|
| current training | `teleop_full_env_cfg.py`, `RangerCr10TeleopFullPPORunnerCfg`, `build_full_target_pool.py`, `validate_full_target_pool.py` | keep |
| current evaluation | `eval_full_batched.py`, `eval_full_checkpoints.py`, `summarize_full_ppo.py`, `check_eval_fine.py`, `plot_stage415.py` | keep |
| current MuJoCo | `ranger_cr10_deploy.py`, `config_full_best.yaml`, `config_full.yaml`, `keyboard_teleop.py`, `ranger_policy.py` | keep |
| compatibility shim | `preview_high_mujoco.py` | forwards to deploy; keep for old commands |
| Stage 4.14 reference | `eval_high_checkpoints.py`, `summarize_high_ppo.py`, `plot_training.py`, `check_high_*`, `check_new_default_*`, `search_high_route.py` | historical evidence; keep |
| Stage 4.10–4.13 | `check_*`, `preview_initial_pose_*`, D455 scripts, `check_mujoco_interface.py` | historical evidence; keep |
| collision research | `build_phys_proxy_model.py`, `audit_*`, `benchmark_reference.py`, `build_collision_boxes.py`, radar/lidar builders | historical; keep, do not rewrite |
| retired entry | direct duplicate preview logic | removed; preview is a shim |

## Collision dependency chain

1. **Online training**: Isaac PhysX contacts, the `arm_sensor_clearance` reward and the
   `end_effector_position_tracking_fine` proxy. These are training signals, not fine geometry.
2. **Offline authority**: MuJoCo triangle meshes through `reference_geometry.MeshRef`, used by
   `check_eval_fine.py` and `validate_full_target_pool.py`, with pairs Link2-base,
   Link3-Link5 and Link4-Link6. Do not replace this with hull distance.
3. **Historical studies**: MuJoCo convex-hull distance (`mj_geomDistance`), PhysX proxy models,
   radar/lidar collision candidates and the D455 visibility experiments. Their scripts and
   reports are retained; the index above is the entry point, not a rewrite.

## Adding a stage

1. Add the new defaults/regions in the `CURRENT` section of `workspace_limits.py`; leave old
   sections frozen.
2. Add a new env cfg/runner and registration; do not edit historical env ids.
3. Build a new target set; validate fine geometry before training, not after.
4. Add a config YAML under `mujoco/.../ranger_cr10/`; keep `config.yaml` (4.10) untouched.
5. Extend `eval_full_batched.py --plan ... --tag ...` and add a new tag/model archive only
   after selection; never overwrite `v4.15-full-workspace`.
