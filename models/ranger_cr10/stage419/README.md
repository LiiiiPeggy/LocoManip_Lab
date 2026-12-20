# ranger_cr10 / Stage 4.19 — Hybrid clearance 20k candidate

**Candidate checkpoint set, not a formal release.** No tag has been created and the default
MuJoCo `config.yaml` (Stage 4.10, `models/ranger_cr10/model_9999.pt`) is unchanged. The
selected checkpoint is `model_19000.pt`; `model_20499.pt` is the final model and is not
recommended.

## Files

| role | file | iteration | SHA-256 | size |
|---|---|---:|---|---:|
| **selected** | `model_19000.pt` | 19000 | `755ae14bfcb944a07cb842c6804ce6a69907acf60938ee02ce411a664e2e175e` | 5,125,504 B |
| final (not recommended) | `model_20499.pt` | 20499 | `f26ded7d845afaf2842ac0aabcfd61dd3ebcb82c33f708ceb647d5f19b6176d3` | 5,125,504 B |

- Source run: `logs/rsl_rl/stage419_hybrid_precision_20k_seed42/2026-12-15_19-28-52_hybrid_20k_resume/`
  (resumed from `model_12250.pt` of `2026-12-13_19-35-39_hybrid_20k`; iterations 500–20499 total).
- `configs/agent.yaml` + `configs/env.yaml` are the resumed run's dumped configuration
  (`max_iterations 8249`, iterations 12251–20499). `configs/initial_run_*.yaml` are the
  first run's configuration (500–12249).
- `evaluation/` holds the summary CSVs, the special/steady raw JSONL and
  `mujoco_19000/` results. Large raw files (`eval_selection_scan*_raw.jsonl`,
  `training_metrics*.jsonl`, MuJoCo `frames/`) remain in `outputs/stage419/` and are
  hashed in `manifest.json`.
- `manifest.json` records SHA-256 of models, configs, geometry, target pool, assets and
  evaluation artifacts plus the run environment versions.

## Task and interface

Task `RANGER-CR10-TELEOP-S419`, env `RangerCr10TeleopPrecisionEnvCfg`, runner
`RangerCr10Stage419PPORunnerCfg`. 117-D observation (8 terms × 3 history frames), 8-D action
`[vx, wz, cr10_joint1..6]`, action scale 0.25, MLP 117-512-256-128-8 ELU Gaussian, 10 Hz
control / 200 Hz physics, `soft_joint_pos_limit_factor=1.0`. The reward, network and pool are
unchanged from Stage 4.16/4.18; the clearance proxy is the Stage 4.18 Hybrid geometry
(`mdp/hybrid_geometry.json`, 15 mm margin) and the target pool is
`outputs/stage416/target_pool/full_target_pool_stage416.npz` (1,760 rows, SHA
`208d904ce1e77a1713310c820273b2dff425a727f1bafdcb740d861dbd857858`, 320/480/320/480/160).

## Fixed evaluation (3 seeds, 10 settle + 30 measured)

| metric | value |
|---|---:|
| selection pos / rot | 55.13 mm / 3.29° |
| selection 50 mm/5° / 30 mm/2° | 76.5% / 74.2% |
| default 30-step mean | 16.87 mm / 1.23° (93.3% / 90.0%) |
| default 6 s steady hold | **6.53 mm / 0.32°**, 100% at both thresholds |
| high_60/pitch30 30-step mean | 83.21 mm / 3.71° (84.4% 50/5) |
| high_60/pitch30 6 s steady hold | 59.52 mm / 2.11° (93.9% 50/5) |
| fine-mesh selection check | min 24.77 mm (Link4-Link6), no intersection |
| MuJoCo default hold | 6.70 mm / 0.31°; lateral offset −2.98 mm from authored default |

Targets met: default ≤10 mm/1°, strict 30/2 ≥50%, high_60 preserved. Not met: full-space
position ≤30 mm, orientation ≤3°, 50/5 ≥85%. The FINAL-ONLY hold-out
(`scripts/ranger_cr10/stage418_holdout_FINAL_ONLY.json`) was not read.

**Known logging defect**: in the resumed training metrics, the eight component clearance
series are zero because `mdp/safety.py:clearance_summary()` returned the same cached
global-minimum tensor for every key and Isaac Lab's `CommandTerm.reset` zeroes the first
alias in place. `Metrics/ee_pose/min_clearance` is valid; the reward was not affected.
See `docs/plans/ARCHITECTURE_AUDIT_2026-12-20.md` §4 for the fix plan. Do not use the zero
component series as contact evidence.

## Loading

```python
from rsl_rl.runners import OnPolicyRunner
runner = OnPolicyRunner(wrapper, train_cfg, log_dir=None, device=dev)
runner.load("models/ranger_cr10/stage419/model_19000.pt")
policy = runner.get_inference_policy(device=dev)   # deterministic mean
```

`train_cfg` is `configs/agent.yaml`; `configs/` also documents the exact env dump.

## MuJoCo

An independent preview config was added without touching any previous config:

```bash
/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
  mujoco/deploy/deploy_mujoco/ranger_cr10/ranger_cr10_deploy.py \
  --config config_full_best_stage419.yaml --headless --duration 3
```

`config_full_best_stage419.yaml` points at `models/ranger_cr10/stage419/model_19000.pt`,
uses the same centered default pose and `4.15_full` region-aware keyboard profile as
`config_full_best_stage416.yaml`. The 4.10 `config.yaml`, Stage 4.15 `config_full_best.yaml`
and Stage 4.16 `config_full_best_stage416.yaml` are unchanged.

## Storage

`models/**/*.pt` are regular Git objects via `.gitattributes`; `check-added-large-files`
excludes `^models/`. Verify a download with:

```bash
sha256sum models/ranger_cr10/stage419/model_19000.pt
```
