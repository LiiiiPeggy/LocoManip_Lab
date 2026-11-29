# ranger_cr10 / Stage 4.15 — full low/mid/high workspace

Published Stage 4.15 policy for the body-relative teleoperation task on branch
`rangercr10-teleop`. The run adds the centered default pose, the four measured workspace
regions and the full-workspace MuJoCo keyboard path. The original 4.10 deployment, its
`models/ranger_cr10/model_9999.pt`, and all historical checkpoints are unchanged.

## Files

| role | file | iteration | SHA-256 | size |
|---|---|---:|---|---:|
| **recommended** (validation-selected) | `model_9000.pt` | 9000 | `999531dabdc67c96e5c37526671ca3b80242c105a41cb4e8496dd3f9aef56c94` | 5,125,429 B |
| high-precision alternative | `model_7000.pt` | 7000 | `58da1481b0531a642168ade1c17d9d8e38aca0b503ea4211c7e5ec95f6c9adeb` | 5,125,429 B |
| final training model (not recommended) | `model_9999.pt` | 9999 | `568d84b8e0aa9537492949d1f4bf644fcfc268ad40deae6fea0e7bdac9e8e7ba` | 5,125,429 B |

`params/agent.yaml` and `params/env.yaml` are the run's own dumped configuration. The
checkpoint stores actor, critic, optimizer, iteration and infos; inference uses the
deterministic actor mean.

- Source run: `logs/rsl_rl/stage415_centered_full_10k_seed42/2026-11-26_21-42-00_full_10k_seed42/`
- Task: `RANGER-CR10-TELEOP-FULL` (`RangerCr10TeleopFullEnvCfg`)
- Training: 4096 envs, 10,000 new PPO iterations, seed 42, weights-only from Stage 4.14
  `model_7000`; 61,928 s (17.2 h); 41 checkpoints; no NaN/Inf or severe event.
- Training target distribution: 1,600-row continuous-IK pool, 320/480/320/480 for
  low/mid/transition/high (20/30/20/30), offsets from the default TCP.
- Initial learning rate 1e-4 (the documented stability fix); adaptive schedule settled near
  3.4-5.1e-5.

## Default pose and interface

| item | value |
|---|---|
| default joint q | `[0.813893, 0.896194, -2.569049, -1.469314, -0.757107, 0.000329]` |
| default TCP in `base_link` | `(0.6998, -0.065, 0.4727)` m |
| default tool quaternion (wxyz) | `(0.499873, 0.500027, 0.500173, 0.499927)` |
| observation | 117 = 39 x 3 history frames: base_ang_vel(3), projected_gravity(3), joint_pos(6), joint_vel(6), actions(8), velocity_commands(3), pos_commands(7), base_lin_vel(3) |
| action | 8 = `[vx, wz, cr10_joint1..6]`; gripper is not an action channel |
| action scale | 0.25 rad about the default joint positions |
| actor | MLP 117-512-256-128-8, ELU, Gaussian output, no observation normalization |
| control | 10 Hz policy, 200 Hz physics (decimation 20) |
| TCP frame | `cr10_Link6` + 0.14389 m tool offset, expressed in `base_link` |

Y = 0 is kinematically infeasible with the required tool attitude: continuous IK stops at
q1's 0.94 upper limit; the selected -0.065 m is the closest safe posture (0.126 rad joint
slack, 24.8 mm fine clearance).

## Fixed evaluation (same protocol for all entries)

Selection set: 18 targets (4 per region + default + Z+0.60/Pitch+30), 3 seeds
(42/43/44), fixed base poses, 10 settle + 30 measured steps. Held-out: 40 targets (10 per
region), never used for training or checkpoint selection. Success is stepwise unless noted.

| model | held-out 50 mm/5° | held-out 30 mm/2° | held-out pos | held-out rot | high_60/pitch30 50/5 | high_60 pos |
|---|---:|---:|---:|---:|---:|---:|
| **9000 (recommended)** | 62.1% | 18.8% | 58.7 mm | 6.49° | **81.1%** | 92.8 mm |
| 7000 (alternative) | 63.9% | 23.1% | 58.8 mm | 6.32° | **83.3%** | 76.6 mm |
| 8000 | 62.5% | 26.0% | 58.5 mm | 6.25° | 6.7% | 94.8 mm |
| 9999 (final) | 64.7% | 23.2% | 57.9 mm | 6.13° | **5.6%** | 90.7 mm |

- Validation-set ranking (18 targets): 9000 balanced 0.1844, 7000 0.1726, 9999 0.1847 but
  high_60 collapsed; 9000 selected because it retains the high capability.
- model_9000 per-region held-out 50/5: low 67.0%, mid 60.0%, transition 77.1%, high 44.2%;
  per-region 30/2: 20.0/17.0/24.0/14.0%.
- Stepwise / steady / continuous (selection, 9000): 50/5 31.6 / 37.5 / 0%; 30/2
  5.3 / 6.3 / 0%. The 6 s steady hold gives 37.5% / 6.25%; high_60/pitch30 100% at 5°.
- Late high-capability regression: 8000 (6.7%) and 9999 (5.6%) lose Z+0.60/Pitch+30 after
  9000 recovered it; the final model is not the best.

### Fine geometry

- model_9000 actual fixed trajectories: 1,692 samples every 5 steps across selection, 6 s
  steady and held-out; **0 intersections, 0 <15 mm, minimum 24.77 mm** (Link4-Link6).
  Sampled check, not a continuous-time proof.
- The 1,600-row training pool was fine-checked afterwards: 1 intersection and 3 targets
  below 15 mm (endpoint Link3-Link5, pitch 26-27° near the low x/z edge), the rest ≥21.6 mm.
  The pool and the completed training were not modified; violations are listed in
  `outputs/stage415/pool_fine_violations.csv`.

## Known limitations

- **Default hold**: 0% at 50 mm/5°; steady error 89 mm (model_9000) / 93 mm (model_7000),
  actual TCP y -140/-145 mm from the centreline (authored -65 mm). The finite training pool
  did not contain the exact default/centreline.
- **Generalisation gap**: 93.7% training rollout versus 31.6% on the independent selection
  set and 62.1% on the held-out set at model_9000.
- **Strict 30 mm/2°** is 18.8% held-out, limited by 6-9° orientation error.
- **Low region** is the weakest (held-out 67%, 71 mm); MuJoCo low 69 mm.
- **Z+0.60/Pitch+30** is retained at 9000/7000 but lost at 8000/9999; select checkpoints with
  this target in the loop.

## Loading

```python
from rsl_rl.runners import OnPolicyRunner
runner = OnPolicyRunner(wrapper, train_cfg, log_dir=None, device=dev)
runner.load("models/ranger_cr10/stage415/model_9000.pt")
policy = runner.get_inference_policy(device=dev)   # deterministic mean
```

`train_cfg` is `params/agent.yaml`; the loader reads `params/` next to the checkpoint.

MuJoCo (from the repository root; requires a display for the viewer):

```bash
/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
  scripts/ranger_cr10/preview_high_mujoco.py --config config_full_best.yaml
```

The config `mujoco/deploy/deploy_mujoco/ranger_cr10/config_full_best.yaml` points at
`models/ranger_cr10/stage415/model_9000.pt`, uses the Stage 4.15 defaults and the
`4.15_full` region-aware keyboard profile. Headless load test:

```bash
/home/ubuntu/miniconda3/envs/env_isaaclab5/bin/python \
  scripts/ranger_cr10/preview_high_mujoco.py --config config_full_best.yaml \
  --headless --duration 3
```

For model_7000, add
`--policy models/ranger_cr10/stage415/model_7000.pt`.

## Storage

`.pt` is an LFS pattern by default, but `models/**/*.pt` is explicitly stored as a regular
Git object (the same documented mechanism as `models/ranger_cr10/model_9999.pt`); each file
is 5.1 MB, below GitHub's per-file limit, so no LFS fetch is required. The
`check-added-large-files` hook excludes `^models/` so the documented mechanism and the hook
agree. Verify a download with:

```bash
sha256sum models/ranger_cr10/stage415/model_9000.pt
```
