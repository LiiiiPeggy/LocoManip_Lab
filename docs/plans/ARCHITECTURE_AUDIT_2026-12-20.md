# Architecture audit — Phase 0 (2026-12-20)

Read-only audit of branch `rangercr10-teleop` at commit `e21e1c7` (working tree: `M MEMORY.md`,
`M PROGRESS.md`, `M agx` plus untracked USD assets and `scripts/ranger_cr10/check_stage417_sampling.py`;
the Stage 4.15/4.16/4.19 weights and `outputs/` are untouched). Measurements below come from the
working tree as found, `scripts/list_envs.py`, and the Stage 4.19 run artifacts. Source-tree
python is `scripts/` + `source/` + `mujoco/` (68,139 lines; `outputs/` and the `agx` submodule are
excluded).

## 1. Measured inventory

| area | count | python lines | notes |
|---|---:|---:|---|
| `scripts/` (all) | 199 files | 51,797 | includes 3 top-level + 4 `rsl_rl` + 192 `ranger_cr10` |
| `scripts/ranger_cr10/` | 192 files | 50,751 | 98.0% of script lines, 74.5% of source-tree python |
| `source/LeggedManip_Lab/` | 83 files | 10,933 | |
| `mujoco/` | 13 files | 5,409 | |
| `scripts/ranger_cr10` `sys.path.insert` | 91 files / 101 calls | | + 1 core file (`phys_proxy_reward.py`) |
| registered Gym envs | **47** | | 19 Ranger CR10 + 28 other platforms |
| Stage 4.19 checkpoints | 48 initial + 33 resume | | selected `model_19000.pt`, final `model_20499.pt` |

`scripts/ranger_cr10` classification (details in appendix):

| class | files | lines |
|---|---:|---:|
| ACTIVE | 16 | 2,548 |
| SHARED | 17 | 4,765 |
| REFERENCE | 38 | 11,046 |
| HISTORICAL | 120 | 32,230 |
| DUPLICATE | 1 | 162 |

## 2. Runtime chains as they actually run

**Training** — `scripts/rsl_rl/train.py --task RANGER-CR10-TELEOP-S419` →
`config/ranger_cr10/__init__.py` → `teleop_precision_env_cfg.py` (inherits
`teleop_full_env_cfg.py` → `teleop_env_cfg.py` → `leggedmanip_lab_env_cfg.py`) →
`mdp/pose_command_teleop.py` (`UniformTCPBodyPoseCommand`) → `agents/rsl_rl_ppo_cfg.py`
(`RangerCr10Stage419PPORunnerCfg`) → `logs/rsl_rl/stage419_hybrid_precision_20k_seed42/<run>/`.
`--resume_next_iteration` in `train.py` starts at `loaded_iter + 1` so the 20,000 new iterations
cover 500–20499.

**Evaluation** — `scripts/ranger_cr10/eval_full_batched.py --env precision` (current runner;
`eval_full_checkpoints.py` is the serial reference), `summarize_full_ppo.py`, `check_eval_fine.py`,
`mujoco_full_workspace_test.py`. Plans: `outputs/stage415/selection_targets.json` (selection) and
`heldout_targets.json`; `outputs/stage416/eval_sets/{selection,heldout,special}_targets_stage416.json`.
Stage 4.19 artifacts live in `outputs/stage419/`. `scripts/ranger_cr10/stage418_holdout_FINAL_ONLY.json`
is FINAL-ONLY and was not read.

**MuJoCo deploy** — `mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py --config <yaml>`
(single parser/loop; `scripts/ranger_cr10/preview_high_mujoco.py` is an `os.execv` shim to it);
`ranger_policy.py` owns the obs/action/TCP mapping, `keyboard_teleop.py` the region-aware clamps and
`teleop_eval.py` the Sim-to-Sim suite. `config.yaml` (4.10) is untouched; `config_full*.yaml` are
preview configs.

## 3. Reverse dependencies (core package → scripts/outputs)

| core file:line | dependency | mechanism |
|---|---|---|
| `config/ranger_cr10/teleop_env_cfg.py:82-89` | `scripts/ranger_cr10/workspace_limits.py` | walks parents, `importlib.spec_from_file_location` |
| `config/ranger_cr10/teleop_env_cfg.py:112` | `scripts/ranger_cr10/reach_table_48.json` | `Path(...).parent / file` |
| `config/ranger_cr10/teleop_full_env_cfg.py:73-78` | `scripts/ranger_cr10/full_target_pool.npz` | `ws.__file__.with_name(...)` |
| `config/ranger_cr10/teleop_precision_env_cfg.py:62-67` | `outputs/stage416/target_pool/full_target_pool_stage416.npz` | `Path(ws.__file__).parents[2] / "outputs" / ...` |
| `mdp/phys_proxy_reward.py:46-49` | `scripts/ranger_cr10/phys_proxy.py` | parent walk + `sys.path.insert(0, ...)` |
| `mdp/safety_hybrid.py:31` | `mdp/hybrid_geometry.json` (in-package, OK) | `Path(__file__).with_name` |
| `mujoco/deploy/.../keyboard_teleop.py` | `scripts/ranger_cr10/workspace_limits.py` | sys.path / import |

Core code never imports historical scripts; the reverse dependencies are the single-source constants
(`workspace_limits.py`, `reach_table_48.json`), the target pools (under `scripts/` and `outputs/`) and
the PhysX proxy. The runners config also mentions `scripts/ranger_cr10/teleop_ik_teacher.py` in a
docstring and default `ik_teacher_path: logs/ik_teacher/teacher.pt` (env var override).

## 4. Collision modules and the Stage 4.19 metric bug

Modules: `mdp/safety.py` (old analytic OBB proxy + penalty + summary), `mdp/safety_hybrid.py` (Stage
4.18 `HybridGeometry`/`hybrid_penalty_clearance`, Warp GJK on the Gate-A geometry), `mdp/warp_gjk.py`
(Warp kernel + torch zero-copy wrapper), `mdp/phys_proxy_reward.py` (independent SIMPLECOLL PhysX-
consistent B reward; only `RANGER-CR10-TELEOP-SIMPLECOLL`), `mdp/pose_command_teleop.py` (command term;
registers and updates the clearance/collision metrics). `scripts/ranger_cr10/warp_gjk.py` is a
162-line subset of `mdp/warp_gjk.py` (lacks `warp_gjk_torch`) — the only confirmed script duplicate.

**Confirmed metric bug.** `mdp/safety.py` `clearance_summary()` calls `penalty_clearance(env, asset,
cap)` once and returns the *same tensor object* for every key (`"self"`, `"sensor"`, `"hybrid"`, the
three `WATCHED_SELF` pairs and the three `WATCHED_SENSOR` groups).
`pose_command_teleop.py:_update_metrics()` assigns that object to `metrics["min_clearance"]`,
`metrics["clearance_self"]`, `metrics["clearance_sensor"]`, `metrics["clearance_Link3_Link5"]/…`,
`metrics["clearance_sensor_<group>"]`. `penalty_clearance` returns the tensor cached on
`env._hybrid_clearance_cache`. Isaac Lab `CommandManager` iterates `self.metrics` on reset: it logs
`mean(metric_value[env_ids])` then runs `metric_value[env_ids] = 0.0` **in place**. The first alias
encountered (`min_clearance`, registered before the eight component metrics) is logged while still
valid and is then zeroed, so all subsequent aliases read 0 — exactly the observed Stage 4.19 resume:
`min_clearance` valid, eight component series zero. `collision_self`/`collision_sensor` are fresh
tensors (`summary["self"] <= 0`), so they are not cleared by aliasing, but they are semantically
wrong: both compare the *global* minimum, so `collision_self` also fires on an arm-to-chassis
contact. (`collision` is the same global test on `min_clearance`.)
Reward is unaffected: `sensor_clearance_penalty` calls `penalty_clearance` during step before reset;
the cache is keyed on `common_step_counter`, and no reward reads it after reset. True per-pair
attribution requires `HybridGeometry.min_clearance` (currently one `result` vector per env, all
atomic GJK results reduced by `torch.minimum`) to return per-pair minima from the same GJK results;
copying the global minimum is not acceptable.

## 5. Config and PPO structure

Ranger CR10 env classes are a chain of `configclass` subclasses
(`RangerCr10TeleopEnvCfg` → `Full` → `Precision` → `Stage417*`/`Stage418*`), each stage config
duplicating `__post_init__` patches (soft limit, pool path, ranges, `replay_ratio=0`, etc.).
19 Ranger registrations (4.10 Teleop/WBC ×2, 4.14 HIGH, 4.15 FULL, 4.16 PRECISION, 4.17 ×4,
4.18 Gate0/S418 ×4, 4.19 S419, SIMPLECOLL, WBC-Play, Flat/Flat-Play). PPO runner configs:
`RangerCr10WBCPPORunnerCfg`, `Teleop`, `High`, `Full`, `Precision`, `Stage417`, `Stage418Gate0`,
`Stage418`, `Stage419`, `Flat`, `IKAux` (11 classes; most inherit only experiment name / LR /
iteration count). The other 7 platforms have 14 runner classes in 3 numeric combinations:
`(max_iter=5000, lr=1e-3, entropy=0.005)` ×8 (ago_z1, b1_z1, b2_z1, go2_arx5 × Flat/WBC),
`(5000, 1e-3, 0.01)` ×4 (go1_arx5, go1_wx250s), `(10000, 5e-4, 0.005)` ×2 (go2_piper).

## 6. MuJoCo deploy duplication

`deploy_mujoco/{ago_z1,b2_z1,go1_arx5,go1_wx250s,go2_arx5}/*.py` are byte-identical (301 lines,
sha256 prefix `052f40c589c10f06`); `go2_piper.py` differs in exactly one line (`time.sleep(sleep_time *
2)` vs `sleep_time`). Each imports `deploy_mujoco.keyboard_controller` and reads its own
`config*.yaml` + `../policy/<plat>/policy.pt`; the six `config.yaml`/`config_wbc.yaml` differ only in
paths/joint names (they must stay compatible). `ranger_cr10` is independent (own parser, TCP,
region-aware clamps, defaults block) and must not be merged into the common program.

## 7. Documentation inconsistencies found

- `AGENTS.md:77-78` says to expect 32 rows (34 on this branch); `scripts/list_envs.py` currently
  prints **47** rows (rows 1–47; 19 are `RANGER-CR10-*`).
- `docs/plans/RUNTIME_AND_TOOLS.md` covers only the early stage chain (STAGE 4.15); it has no
  Stage 4.16–4.19 entries and no `scripts/ranger_cr10` archive index.
- `models/ranger_cr10` has Stage 4.15/4.16 archives but no Stage 4.19 archive yet.
- `README.md`/`README_CN.md`, `docs/ENV_DETAILS*.md`, `docs/WBC_MIXED_FRAME*.md` paired files exist
  and are structurally aligned.

## 8. Proposed refactor sequence and risk

| phase | change | risk | verification |
|---|---|---|---|
| 0 | this audit (read-only) | none | list_envs baseline 47 rows; hashes below |
| 1 | Stage 4.19 archive (`models/ranger_cr10/stage419/`) + independent MuJoCo config + fixed-input regression baseline | low (additive) | SHA-256 match, env reset/obs/action/reward regression, MuJoCo headless |
| 2 | archive historical `scripts/ranger_cr10` into `archive/` by topic with thin index; keep compatibility paths | medium (import paths) | import/`--help`/smoke per active script; grep of references |
| 3 | move `workspace_limits`, kinematics and proxy helpers into a package (`LeggedManip_Lab/...` or `utils/`), target pools to `datasets/`; remove parent walks/sys.path.insert | medium-high | sampling-equivalence test, pool SHA, env cfg equality, smoke |
| 4 | clearance metric fix (independent storage + true per-pair measurement from HybridGeometry); collision flag semantics | medium | fixed-input before/after JSON equality (rewards identical, metrics nonzero/independent), 64-env 3-iter smoke |
| 5 | common PPO runner base for non-Ranger platforms; Ranger stage config cleanup; document collision module roles | medium | deep config equality (all 47 envs, nested dumps), PPO cfg equality, smoke |
| 6 | final acceptance: full commands, docs sync, metric table | low | all above |

Non-negotiables: do not touch `logs/`, `outputs/`, `models/` existing contents; `M MEMORY.md`,
`M PROGRESS.md`, `M agx` are user changes and must not be overwritten; no commits/pushes; no
FINAL-ONLY hold-out reads; no long training.

## 9. Appendix — per-script classification (`scripts/ranger_cr10`, 192 `.py`)

| file | lines | class | reason |
|---|---:|---|---|
| add_flat_collision_filters.py | 83 | HISTORICAL | historical stage/collision-research script; evidence retained |
| add_simple_collision_filters.py | 100 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_continuous.py | 242 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_top_motion.py | 236 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_top_yaw.py | 179 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_views.py | 112 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_windows.py | 216 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_d455_yaw_chain.py | 210 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_fixed_eval.py | 264 | REFERENCE | fixed-eval loss attribution |
| analyze_piece_overfill.py | 139 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_proxy_pairs.py | 231 | HISTORICAL | historical stage/collision-research script; evidence retained |
| analyze_safety_signal.py | 199 | REFERENCE | safety-signal diagnostic |
| analyze_simple_geometry.py | 203 | HISTORICAL | historical stage/collision-research script; evidence retained |
| apply_collision_filters.py | 226 | HISTORICAL | historical stage/collision-research script; evidence retained |
| audit_collision_geometry.py | 223 | HISTORICAL | historical stage/collision-research script; evidence retained |
| audit_intersection_methods.py | 160 | HISTORICAL | historical stage/collision-research script; evidence retained |
| audit_reference_assets.py | 134 | REFERENCE | reference mesh asset audit |
| base_command_filter.py | 94 | SHARED | deployment zero-velocity deadband filter; MuJoCo deploy + diagnostics |
| benchmark_reference.py | 160 | REFERENCE | reference cost benchmark |
| benchmark_stage418_narrowphase.py | 448 | REFERENCE | Stage 4.18 narrow-phase benchmark |
| build_collision_boxes.py | 437 | SHARED | generates safety.py box table; imported by Hybrid audit |
| build_full_target_pool.py | 103 | ACTIVE | Stage 4.15 pool builder (reproducibility) |
| build_local_replacement.py | 210 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_phys_proxy_model.py | 245 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_phys_targeted_set.py | 289 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_proxy_new_set.py | 251 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_radar_lidar_candidate.py | 107 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_radar_link2_candidate.py | 122 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_safe_z_table.py | 163 | HISTORICAL | historical stage/collision-research script; evidence retained |
| build_stage416_eval_sets.py | 120 | ACTIVE | builds Stage 4.16/4.19 selection/heldout/special plans |
| build_stage416_target_pool.py | 146 | ACTIVE | Stage 4.19 pool builder (screened 1760-row pool) |
| build_stage418_holdout.py | 145 | ACTIVE | builds Stage 4.18 FINAL-ONLY holdout plan (not for selection) |
| candidate_eval.py | 223 | SHARED | evaluation helper imported by 6 candidate/radar scripts |
| check_base_drift.py | 299 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_clearance_proxy.py | 281 | REFERENCE | distance proxy vs MuJoCo reference check |
| check_default_pose.py | 148 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_ee_attitude_reachability.py | 388 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_eval_fine.py | 151 | ACTIVE | fine-mesh check on eval trajectories (authority) |
| check_full_env_smoke.py | 120 | ACTIVE | Stage 4.15 env smoke check |
| check_full_isaac.py | 286 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_gripper_fixed.py | 105 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_high_env_smoke.py | 172 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_high_hold_isaac.py | 317 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_high_policy_baseline.py | 190 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_high_reach_080.py | 411 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_isaac_self_collision.py | 100 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_keyboard_teleop.py | 334 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_mujoco_interface.py | 359 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_new_default_isaac.py | 283 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_new_default_reach.py | 366 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_phys_proxy_contact_timing.py | 239 | REFERENCE | contact timing vs proxy |
| check_phys_proxy_failure.py | 182 | REFERENCE | fault injection for GJK failures |
| check_phys_proxy_reward.py | 82 | REFERENCE | unit checks for B-distance reward term |
| check_phys_proxy_union.py | 167 | REFERENCE | union regression |
| check_pose_sync.py | 180 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_position_reward.py | 91 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_ppo_arm_probe.py | 139 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_precision_env_smoke.py | 112 | ACTIVE | Stage 4.16/4.19 precision env smoke check |
| check_proxy_operating.py | 222 | REFERENCE | proxy firing rate on operating poses |
| check_safety_reward.py | 89 | REFERENCE | safety reward correctness check |
| check_self_collision.py | 614 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_collision_64env.py | 645 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_collision_blocking.py | 129 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_collision_blocking_v2.py | 280 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_collision_stability.py | 105 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_joint_motion_v2.py | 164 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_reset_base.py | 32 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_simple_reset_base_v2.py | 177 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_stage415_consistency.py | 129 | ACTIVE | single consistency check: YAML/defaults/manifest/weights |
| check_stage417_sampling.py | 41 | ACTIVE | Stage 4.17 sampling-equivalence check (untracked) |
| check_teleop_attitude_mismatch.py | 590 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_attitude_rootcause.py | 510 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_cmd_generalisation.py | 257 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_env.py | 298 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_handover.py | 322 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_ik_closedloop.py | 1188 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_teleop_stage45i.py | 367 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_training_health.py | 157 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_viewer_key_pinning.py | 125 | HISTORICAL | historical stage/collision-research script; evidence retained |
| check_workspace_reach.py | 457 | HISTORICAL | historical stage/collision-research script; evidence retained |
| collision_parts.py | 191 | SHARED | shared atomic-part list for collision tools; 12 importers |
| compare_d455_filter.py | 242 | HISTORICAL | historical stage/collision-research script; evidence retained |
| compare_decomposition.py | 222 | HISTORICAL | historical stage/collision-research script; evidence retained |
| compare_distance_proxy_patch.py | 328 | HISTORICAL | historical stage/collision-research script; evidence retained |
| compare_env_tracking.py | 285 | HISTORICAL | historical stage/collision-research script; evidence retained |
| compare_simple_distance_proxy.py | 298 | HISTORICAL | historical stage/collision-research script; evidence retained |
| compare_stage411.py | 121 | HISTORICAL | historical stage/collision-research script; evidence retained |
| convex_distance.py | 231 | SHARED | convex-distance/GJK helpers; 18 importers |
| d455_eval_common.py | 215 | SHARED | shared D455 evaluation helpers |
| debug_d455_frame.py | 247 | HISTORICAL | historical stage/collision-research script; evidence retained |
| decompose_coacd.py | 157 | HISTORICAL | historical stage/collision-research script; evidence retained |
| decompose_convex_parts.py | 229 | SHARED | convex decomposition helper; imported by Hybrid audit |
| demo_teleop.py | 250 | HISTORICAL | historical stage/collision-research script; evidence retained |
| diagnose_default_pose.py | 180 | HISTORICAL | historical stage/collision-research script; evidence retained |
| diagnose_simple_self_collision.py | 244 | HISTORICAL | historical stage/collision-research script; evidence retained |
| diagnose_stage418_reward.py | 227 | ACTIVE | read-only reward audit of the precision env |
| diagnose_value_blowup.py | 260 | HISTORICAL | historical stage/collision-research script; evidence retained |
| eval_common.py | 65 | SHARED | shared plan loader / pose-error helpers for both current evaluators |
| eval_contact_by_target.py | 209 | REFERENCE | contact/accuracy split by target reachability |
| eval_full_batched.py | 269 | ACTIVE | current batched fixed-eval runner (Stage 4.15/4.16/4.19) |
| eval_full_checkpoints.py | 281 | ACTIVE | serial fixed-eval reference (same protocol) |
| eval_high_checkpoints.py | 280 | REFERENCE | Stage 4.14 high-run checkpoint eval |
| eval_teleop_wbc.py | 262 | HISTORICAL | historical stage/collision-research script; evidence retained |
| eval_world_wbc.py | 361 | HISTORICAL | historical stage/collision-research script; evidence retained |
| evaluate_phys_proxy.py | 339 | REFERENCE | proxy accuracy evaluation |
| export_box_table_v2.py | 135 | HISTORICAL | historical stage/collision-research script; evidence retained |
| export_phys_proxy_shapes.py | 34 | HISTORICAL | historical stage/collision-research script; evidence retained |
| export_stage418_hybrid_geometry.py | 84 | SHARED | generates mdp/hybrid_geometry.json (Stage 4.19 reward geometry source) |
| export_training_metrics.py | 180 | REFERENCE | export TensorBoard metrics to CSV |
| find_simple_blocking_targets_v2.py | 189 | HISTORICAL | historical stage/collision-research script; evidence retained |
| fix_mimic_references.py | 116 | HISTORICAL | historical stage/collision-research script; evidence retained |
| flatten_simple_usd.py | 67 | HISTORICAL | historical stage/collision-research script; evidence retained |
| inspect_collider_geometry.py | 234 | HISTORICAL | historical stage/collision-research script; evidence retained |
| inspect_simple_usd.py | 188 | HISTORICAL | historical stage/collision-research script; evidence retained |
| make_ppo_init.py | 168 | HISTORICAL | historical stage/collision-research script; evidence retained |
| measure_hull_overfill.py | 107 | HISTORICAL | historical stage/collision-research script; evidence retained |
| mesh_distance.py | 160 | SHARED | point-to-mesh distance; 6 importers |
| monitor_high_training.py | 221 | HISTORICAL | historical stage/collision-research script; evidence retained |
| mujoco_full_workspace_test.py | 325 | ACTIVE | MuJoCo deploy-stack regression test (Stage 4.19 run recorded) |
| phys_proxy.py | 470 | SHARED | PhysX-consistent distance proxy used by mdp/phys_proxy_reward.py (reverse dep) |
| play_teleop_keyboard.py | 209 | HISTORICAL | historical stage/collision-research script; evidence retained |
| plot_ppo_training_curves.py | 1487 | REFERENCE | historical PPO training curves |
| plot_stage415.py | 288 | REFERENCE | Stage 4.15 paper figures (regenerable) |
| plot_stage416.py | 172 | REFERENCE | Stage 4.16 paper figures (regenerable) |
| plot_training.py | 280 | REFERENCE | Stage 4.14 paper figures |
| ppo_metrics_table.py | 204 | REFERENCE | per-500-iteration PPO table |
| preview_high_mujoco.py | 61 | ACTIVE | compatibility shim -> ranger_cr10_deploy.py |
| preview_initial_pose_xminus020.py | 583 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_2x2.py | 397 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_candidate_eval.py | 319 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_containment_regression.py | 118 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_mm_hm_mh_hh_attribution.py | 349 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_near_contact_eval.py | 519 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_near_contact_relabel.py | 234 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_near_contact_search.py | 497 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_near_failure_attribution.py | 251 | HISTORICAL | historical stage/collision-research script; evidence retained |
| radar_replay.py | 627 | REFERENCE | radar replay (Stage 4.13b) |
| radar_replay_reference_check.py | 188 | REFERENCE | radar reference recheck |
| rebase_checkpoint.py | 86 | HISTORICAL | historical stage/collision-research script; evidence retained |
| reevaluate_candidate.py | 319 | HISTORICAL | historical stage/collision-research script; evidence retained |
| reference_geometry.py | 457 | SHARED | fine-mesh MuJoCo triangle-mesh distance authority; 31 importers |
| reference_only.py | 159 | HISTORICAL | historical stage/collision-research script; evidence retained |
| render_simple_collision.py | 135 | HISTORICAL | historical stage/collision-research script; evidence retained |
| render_simple_collision_v2.py | 162 | HISTORICAL | historical stage/collision-research script; evidence retained |
| render_simple_geometry_v2.py | 262 | HISTORICAL | historical stage/collision-research script; evidence retained |
| replay_collision_attribution.py | 304 | REFERENCE | Stage 4.13b collision attribution replay |
| robust_intersect.py | 203 | SHARED | exact triangle-triangle intersection helper |
| rollout_phys_proxy_fixed_commands.py | 803 | HISTORICAL | historical stage/collision-research script; evidence retained |
| rollout_phys_proxy_policy.py | 352 | HISTORICAL | historical stage/collision-research script; evidence retained |
| rollout_phys_proxy_training_dist.py | 411 | HISTORICAL | historical stage/collision-research script; evidence retained |
| run_stage45j_validation.py | 249 | HISTORICAL | historical stage/collision-research script; evidence retained |
| seam_check.py | 113 | HISTORICAL | historical stage/collision-research script; evidence retained |
| search_high_route.py | 264 | HISTORICAL | historical stage/collision-research script; evidence retained |
| summarize_d455_three_views.py | 258 | REFERENCE | D455 three-view summary |
| summarize_fixed_commands.py | 132 | REFERENCE | fixed-command evaluation summary |
| summarize_full_ppo.py | 148 | ACTIVE | selection/summary for fixed eval |
| summarize_high_ppo.py | 269 | REFERENCE | Stage 4.14 summary |
| summarize_long_ppo.py | 213 | REFERENCE | long SIMPLECOLL PPO summary |
| summarize_lr_restore.py | 251 | REFERENCE | LR-restore experiment summary |
| summarize_phys_proxy.py | 283 | REFERENCE | proxy round summary |
| summarize_proxy_patch.py | 224 | REFERENCE | proxy patch round summary |
| summarize_short_ppo.py | 169 | REFERENCE | short PPO summary |
| summarize_simple_collision_v2.py | 268 | REFERENCE | simple-collision round summary |
| summarize_train_dist.py | 242 | REFERENCE | training-distribution rollout summary |
| summarize_weight_ablation.py | 208 | REFERENCE | simple-collision weight ablation summary |
| targeted_c_cluster.py | 279 | HISTORICAL | historical stage/collision-research script; evidence retained |
| targeted_path.py | 234 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_augment.py | 274 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_collect.py | 208 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_decorrelate.py | 236 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_mix.py | 635 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_pretrain.py | 136 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_residual.py | 135 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_ik_teacher.py | 297 | HISTORICAL | historical stage/collision-research script; evidence retained |
| teleop_kinematics.py | 364 | SHARED | CR10 FK/Jacobian/IK helpers; 34 script importers |
| test_overlap_detection.py | 139 | HISTORICAL | historical stage/collision-research script; evidence retained |
| test_reference_distance.py | 181 | HISTORICAL | historical stage/collision-research script; evidence retained |
| train_phys_proxy_short.py | 806 | HISTORICAL | historical stage/collision-research script; evidence retained |
| triangle_distance.py | 344 | SHARED | exact triangle-triangle distance primitive (reference_geometry) |
| validate_candidate_boundary.py | 1005 | REFERENCE | independent boundary validation (4.13b) |
| validate_d455_continuous.py | 599 | HISTORICAL | historical stage/collision-research script; evidence retained |
| validate_d455_views.py | 1022 | HISTORICAL | historical stage/collision-research script; evidence retained |
| validate_distance_reference.py | 219 | REFERENCE | distance reference validation |
| validate_full_target_pool.py | 170 | ACTIVE | fine-mesh target-pool validation; imported by pool builders |
| validate_piece_coverage.py | 168 | HISTORICAL | historical stage/collision-research script; evidence retained |
| validate_radar_lidar_candidate.py | 143 | HISTORICAL | historical stage/collision-research script; evidence retained |
| validate_simple_geometry_v2.py | 274 | HISTORICAL | historical stage/collision-research script; evidence retained |
| validate_stage418_gjk.py | 280 | REFERENCE | offline GJK vs fine-mesh validation |
| validate_stage418_hybrid_gate_a.py | 527 | SHARED | Hybrid Gate A validator; imported by geometry exporter |
| view_collision_geometry.py | 225 | HISTORICAL | historical stage/collision-research script; evidence retained |
| warp_gjk.py | 162 | DUPLICATE | same Warp GJK kernel as mdp/warp_gjk.py; local copy lacks warp_gjk_torch |
| workspace_limits.py | 471 | SHARED | single source of workspace/default constants; loaded by core env cfg and MuJoCo keyboard |

## Addendum (2026-12-20): Phase 2B batch 1 applied

19 historical scripts listed in §9 (12 D455, 3 workspace/pose-search, 3 collision
visualization, `plot_training.py`) now live under `scripts/ranger_cr10/archive/`; see
`docs/plans/RUNTIME_AND_TOOLS.md` → "Registry archive layout" for the mapping. `summarize_d455_three_views.py`
and `plot_training.py` were reclassified from REFERENCE to HISTORICAL (finished-experiment
reporting, not reference validation). Phase 2A added `mujoco/deploy/deploy_mujoco/locomotion_deploy.py`.
