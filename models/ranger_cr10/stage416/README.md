# ranger_cr10 / Stage 4.16 precision policy

Selected checkpoint **model_18000** for the full Stage 4.15 workspace, trained with the
Stage 4.16 precision env (soft joint limit aligned to hard/URDF; screened pool with a
default-neighbourhood quota). It is **not** the final model_19999.

| item | value |
|---|---|
| file | `models/ranger_cr10/stage416/model_18000.pt` |
| SHA-256 | `58d468a99a581696e99e3caf02121230148998dfd4bd72ee3f0e3cc2a8883cdc` |
| size | 5125504 bytes |
| source run | `logs/rsl_rl/stage416_precision_20k_seed42/2026-11-29_23-15-04_precision_20k_seed42/` |
| task | `RANGER-CR10-TELEOP-PRECISION` (117D/8D, action scale 0.25) |
| training | 20,000 new iterations, 4096 envs, seed 42, weights-only from Stage 4.15 model_9000 |

## Results (same precision env and targets)

| metric | model_18000 | Stage 4.15 model_9000 |
|---|---:|---:|
| held-out 50 mm/5° | 58.8% | 47.1% |
| held-out 30 mm/2° | 18.0% | 8.3% |
| held-out position / orientation | 60.9 mm / 6.17° | 64.6 mm / 7.32° |
| selection 50/5 | 38.1% | 31.6% |
| Z+0.60/Pitch+30 | 84.4% | — |
| default hold | 101.9 mm / 0% | 89 mm / 0% |

Fine trajectory check: 1,692 samples, 0 intersections, 0 <15 mm, minimum 24.77 mm
(Link4-Link6). The 20k run improved success/position/orientation versus Stage 4.15 but did
**not** meet the absolute precision targets (default <=10 mm, position <=30 mm,
orientation <=3°, 50/5 >=85%, 30/2 >=50%). The default hold remains the main failure;
high_60 is retained (84.4%).

MuJoCo: `config_full_best_stage416.yaml`; direct deploy and preview shim are identical.
Default 95.5 mm, high 14.5 mm, low 63.7 mm, chassis+arm 55.6 mm.

`params/agent.yaml` and `params/env.yaml` are the run's dumped configuration.
