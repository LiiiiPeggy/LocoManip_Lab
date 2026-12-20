# PROCESS.md — Engineering History

Why the project ended up the way it is: background, what was tried, what failed, root cause, final
solution, verification.

Append-only in spirit — **keep old entries even when a later one supersedes them**, because the dead
ends are the value. Current state → [PROGRESS.md](PROGRESS.md) · reusable facts →
[MEMORY.md](MEMORY.md).

---

## 1. `scripts/list_envs.py` printed an empty table

**Date:** 2026-09-21 · **Status:** resolved, fix verified, not yet committed

### Background

`python scripts/list_envs.py` is the first command in the README — the quickest way to confirm the
extension is installed and its tasks are registered. It printed a table header and **zero rows**,
with no error. An empty result reads as "this repo registers nothing", which is exactly the wrong
conclusion for someone setting up the environment.

### Attempted solution

Keep the shape of the upstream filter but read the name from the right place: identify the extension
through `spec.kwargs["env_cfg_entry_point"]` instead of `spec.entry_point`, and wrap the printed
value in `str()`. The accompanying code comment blames `entry_point` being a callable under
gymnasium ≥ 1.0.

That comment is **true but incomplete** — it is not the dominant cause (see root cause).

### Investigation

Both predicates were evaluated over the same live `gym.registry`, in one
`AppLauncher(headless=True)` session, so the comparison cannot be distorted by environment
differences:

| filter | matches |
|---|---|
| `isinstance(ep, str) and "LeggedManip" in spec.entry_point` (old) | **0** |
| `"LeggedManip" in str(spec.kwargs.get("env_cfg_entry_point", ""))` (new) | **28** |

Registry composition: 263 specs — 244 with a `str` `entry_point`, 19 with a `function`.

### Root cause

Two independent defects in one line:

1. **The identity check looked at the wrong field.** This repo registers every task with the generic
   `entry_point="isaaclab.envs:ManagerBasedRLEnv"`. That string never contains `LeggedManip`, so the
   `continue` fired for *every* task in the registry — including this extension's own. The filter
   selected nothing, always, by construction.
2. **The comparison was not type-safe.** 19 of 263 specs carry a callable `entry_point`, so
   `"x" not in spec.entry_point` is a latent `TypeError` waiting on registry iteration order rather
   than a correct check.

The failure mode is what made this invisible: a predicate that fails *closed* looks like absent data,
not like broken code. Nothing crashed, so nothing was reported.

### Final solution

Keep the working-tree version of `scripts/list_envs.py`: match on
`spec.kwargs["env_cfg_entry_point"]` and `str()` the values that get printed.

### Verification

0 → 28 rows, matching the documented total of 7 platforms × Flat/WBC × normal/`-Play`.

### Lesson

Assert an expected count on any filter whose failure mode is an empty result.

---

## 2. A failing script exits 0 and prints no traceback

**Date:** 2026-09-21 · **Status:** resolved (behavior explained; documented as a rule)

### Background

Every script here ends with:

```python
try:
    main()
except Exception as e:
    raise e
finally:
    simulation_app.close()
```

This reads as if exceptions propagate. In practice a failing run can produce exit code 0 and no
output at all, which makes "the script did nothing" indistinguishable from "the script succeeded" —
and makes any verification based on exit status worthless.

### Experiment

A minimal script that starts `AppLauncher(headless=True)` and immediately raises
`RuntimeError("DELIBERATE_TEST_EXCEPTION_XYZ")` from `main()`, run with `python -u` and both streams
redirected to a file:

- exit code: **0**
- occurrences of the marker string: **0**
- occurrences of `Traceback`: **0**
- total output: 45 lines, all Isaac Sim startup noise

The marker was also absent from `~/.nvidia-omniverse/logs/omni.kit*.log`.

### Root cause

`SimulationApp.close()` — in
`site-packages/isaacsim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py` —
calls `self._app.shutdown_and_release_framework()`. That tears the process down from native code, so
the Python interpreter never unwinds the pending exception and never prints it; the C++ side exits 0.
The `raise e` in the `except` block is therefore decorative.

### Final solution / rule

Never use exit status or absence of error output as evidence. Every verification must assert on a
positive artifact — expected stdout, a written file, or a metric. Encoded in
[AGENTS.md](AGENTS.md) and [MEMORY.md](MEMORY.md).

### Correction of an earlier belief

An earlier session note claimed the traceback could be recovered from
`isaacsim/kit/logs/Kit/Isaac-Sim/5.1/kit_*.log`. That path **does not exist** on this machine: the
only Kit log directory is `~/.nvidia-omniverse/logs/Kit/Isaac-Sim/`, it contains only a `4.2` tree,
and its newest file predates today's runs. Isaac Sim 5.1 writes `~/.nvidia-omniverse/logs/omni.kit*.log`,
and the exception is not there either. Do not go looking for tracebacks in that path.

---

## 3. Repository trimmed to GO2-PIPER; upstream history dropped

**Date:** 2026-09-21 · **Status:** decision applied; intent not confirmed with the user

### Background

`.pre-commit-config.yaml` enforces `check-added-large-files --maxkb=5000`, while the seven robot USD
assets are 26–72 MB each (go2_piper at 32 MB is the smallest). They cannot pass the hook.

### What was done

`.gitignore` gained:

```gitignore
# 大型 USD 资产（只保留 go2_piper_base.usd 入库）
source/LeggedManip_Lab/LeggedManip_Lab/assets/*/configuration/*_base.usd
!source/LeggedManip_Lab/LeggedManip_Lab/assets/go2_piper/configuration/go2_piper_base.usd
```

The captured diff from the `logs/rsl_rl/go2_piper_wbc/2026-09-21_22-31-54/` run shows the six
`*_base.usd` files staged as deletions at the same time, so this and the training work happened in
one sitting.

### Trade-off accepted

The six ignored USDs remain **on disk**, so B1/B2/AGO/GO1 still run locally — they are only absent
from git. A fresh clone cannot run those six platforms.

### Consequence to be aware of

Local git history is now a single `first commit` (`7ca5f66`). The upstream commit that the
2026-09-21 training logs recorded (`8b817d7d23f0d23b7d70541a06862ce22b5fa9d7`) still exists as an
object but is reachable from no ref, so it will be garbage-collected and upstream
comparison/rebasing is no longer possible in this clone.

### Open

Whether the other six platforms should be dropped outright or restored (e.g. Git LFS) is undecided.
Tracked in [PROGRESS.md](PROGRESS.md) → Next steps.

## 4. Stage 4.10: why the default pose moved forward, and why the retrain had to start from a zeroed output layer

Recorded because the numbers that decided it are not visible from the code.

### The requirement arrived as a pose, and the pose did not exist where it was asked for

The task was "tool along `base_link` +X, D455 at 0.88 m, camera on top". Two measurements
reordered the work:

* the tool's default approach axis is the **TCP +z**, and at the old default it pointed *down*
  (`(0.234, -0.046, -0.971)` in the base frame). "Point forward" is therefore a ~77 deg change, not
  `rpy = 0`;
* with the tool horizontal at a fixed 0.473 m, the arm can only hold the pose **extended**. IK has
  no solution at the old TCP x = 0.55 m (10 cm of position error with the attitude already met);
  the smallest workable position is x ~= 0.74, and 0.80 was chosen because it had the largest
  motion envelope of the candidates (X -0.10/+0.44, Y -0.44/+0.08, Z +-0.44).

That position change is not cosmetic: the command box is expressed *relative* to the default, so
its X and Y ranges were re-trimmed (`-0.15..+0.40`, `-0.40..+0.10`) to what the new posture can
cover. It also moved the TCP in front of the lidar, which is why the position-dependent Z floor
suddenly had room to open up (`safe_z_table.json`: 96% of columns below the old flat -0.05).

### Rolling `cr10_joint6` was tried and rejected on measurement

First implementation put the camera on top by rotating the wrist -142.3 deg. It works, but: the
camera ends up *above* while its housing is rolled 142 deg (the image is tilted), the joint is left
with 0.66 rad of travel, and 180 deg is not even reachable (the joint limit is +-3.14 rad, so
+-179.9 deg). The camera is also 94 mm off the tool axis, so "camera up" is a 142 deg roll, not 180.
The mount was changed in the URDF instead, `cr10_joint6` went back to 0, and the USD was
regenerated from the edited URDF -- the one place where a "fixed" joint is still a number worth
getting right.

### The retrain, and the failure that made it work

Changing the default joint pose invalidates any policy trained on the old one: the action is
`q_target = default + 0.25 * a` and the observation contains raw joint positions, so the 4.9 policy
went to 885 mm / 134 deg. The first attempt -- a plain fine-tune from the 4.9 checkpoint -- looked
like a learning-rate problem for an hour: position error fell 0.55 -> 0.35 and then flattened,
surrogate loss went to zero, measured KL to zero. It was not a learning-rate problem. The policy was
holding the *old* posture and treating the new one as an error to correct.

Zeroing the last (8-D) layer of the actor -- keeping every hidden layer, changing nothing else --
removed that bias: the policy initialises holding the new default, and the advantage signal is then
about tracking rather than about undoing the pose. 100 iterations later it was at 0.29 m / 0.74 rad,
and 6000 iterations later at 0.056 m / 0.141 rad. This is recorded as an *initialisation* trick, not
supervision: no IK target, no auxiliary loss, the 8-D action and 117-D observation are untouched.

### What the run did not fix, and why more iterations would not

The end-of-run MuJoCo evaluation found 11% of the steps of random six-dimensional targets in
`cr10_Link3 <-> cr10_Link5` contact, while the reward's own collision metric reported 0.24% on the
same box. The proxy is not wrong in the direction it was validated for (it never *misses* a chassis
contact), but spheres along a link's axis do not cover the flat faces that graze past each other, so
this class of self-contact is invisible to the training signal. Extending the run to 10 000
iterations would improve tracking; it would not remove that contact. Fixing it needs a box-to-box
distance (or a finer sphere set for those pairs) and therefore a separate training run.

## 5. Stage 4.12: why no training was started, and what the geometry can and cannot do

Stage 4.11 failed for a reason that took a while to see properly: the safety penalty was firing on
nearly half of nominal operating steps, so the policy bought a two-point contact reduction with a
48-point accuracy loss. The user's 4.12 brief set a gate -- the proxy had to be validated before any
further safety training -- and the honest outcome is that **it did not pass, so nothing was trained**.

### What was measured, in the order it mattered

1. **The attribution was wrong first.** An ad-hoc script from 4.11 blamed `Link2 <-> lidar_link0` for
   the false alarms; it had used an `enumerate` index where a column index was meant, so every label
   was shifted. Written properly (`analyze_proxy_pairs.py`), the lidar still dominates, but through
   `Link6`, `Link5`, `Link4` rather than `Link2`. A number that will be attributed to a name has to be
   looked up by the id, and derived twice before it goes into a report.
2. **Four representations, one measurement harness.** Every candidate was scored on the same 1800
   configurations a real policy visits (`check_proxy_operating.py`), not on random samples: random
   configurations made slab-splitting look like a 28% -> 9.5% improvement that turned out to be
   55.4% -> 47.8% on the poses that matter.
3. **The best-looking candidate was unsound.** Six oriented-box clusters cut the false alarms to 33%
   and the near-contact error to -3.5 mm, and missed 6.3% of real contacts. The union of boxes covers
   the vertices but not the surface between clusters, so tightness and coverage trade directly against
   each other. Every variant that restored coverage (overlap, inflation) went back to 49-51% false
   alarms, i.e. no better than the single box it was meant to replace.

### The decision

No safety PPO run was started, `model_9999` stays deployed, and the next attempt should attack the
*distance* rather than the *bounding volume*: convex decomposition into 4-8 pieces per link plus an
exact convex-convex distance. That is a bigger piece of engineering than a better fit, and the
measurement harness is already in place to judge it.

### The critic blow-up, which is a separate matter

Both diagnostic arms (full restore and weights-only, 400 iterations each, from the checkpoint the
training side died on five times) ran **without reproducing it**: targets and predictions stayed at
8.6-9.7e1, pre-clipping gradients at or below 1.5e2, value loss at or below 9.7. Every condition that
can be restored matches, so the blow-up does not follow from the checkpoint -- it depends on the run's
data stream. What is established is one amplifier: the timeout bootstrap writes `gamma * V ~ 93` into a
single-step reward, so a divergent value estimate is immediately amplified. The practical fix is a
guard that skips the update and rolls back on a non-finite loss, instead of letting
`torch.normal(std < 0)` end the process; that was recommended and deliberately not implemented during
a measurement stage.

## 6. Stage 4.13b0: the reference was wrong in a way that flattered it

The 4.13 report said the box proxy was 17 mm from the truth and the hull 0.2 mm. Both numbers came
from a reference that could not see two of the three cases that matter: it took a minimum of
vertex-to-surface distances, so two boxes crossing at their centres read as 90 mm of clearance, and
it never asked whether the meshes intersect at all. A reference that cannot represent contact cannot
validate a contact proxy, however carefully the comparison is tabulated afterwards.

The rebuild is deliberately small and checkable rather than a library integration: python-fcl could
not be installed (the conda-forge channel is unreachable from this machine), so the exact primitive is
a 15-feature triangle-triangle distance with a separate Moller intersection test and a winding-number
containment test, and the independent check is brute-force enumeration over every triangle pair
(0.000000 mm over 20 random mesh pairs). The analytic cases from the brief are the regression test:
crossing boxes must be 0, the 25 mm offset must be exactly 5 mm, and the large-triangle case must be
1 mm where the old centroid KNN returned 118.

Two things this cost, worth recording. The STL assets are vertex soups, so a closedness test that
shares vertex indices calls a perfectly good mesh open; welding is an in-memory repair whose result
must be reported next to the original, not instead of it. And even welded, the gripper base and the
lidar are not closed -- their containment is genuinely unknown, and the query says so instead of
guessing, which is the behaviour the stage asked for.

The replay at the new reference is ~10 s per pair in pure Python, so the six anomaly poses were run
and the full 1800-step sweep was not finished in this stage; that is reported as incomplete rather
than summarised from a partial sample.

## 7. Stage 4.13b: the judge had to be fixed before the candidate could be judged

The first independent-boundary run said the convex candidate missed two real overlaps. The
temptation was to tune the decomposition until those two samples passed. That would have been
tuning to a wrong label: the reference's triangle-triangle intersection test was the defect.

The test compared intervals on the intersection line using an absolute `EPS = 1e-12`. For nearly
parallel triangles the line direction `cross(n1, n2)` is tiny, the projected coordinates are
ill-conditioned, and the comparison calls separated triangles intersecting. Re-deciding the
reported triangle pairs with exact rational arithmetic (the inputs are doubles, so `Fraction(float)`
is exact) found **47 of 360** rows were reference false positives and none the other way. The two
"misses" were in that set: their triangles are 1.81-2.25 mm apart by the exact feature distance,
while the candidate pieces are 0.27-0.35 mm apart, so the candidate was being conservative, not
missing. The old "pass" in section 27.10 and the 77-overlap denominator were both built on the same
false positives and were retracted.

The fix is deliberately narrow: `triangle_triangle_intersect` now calls the exact rational test;
parallel-but-distinct planes are rejected by their plane offset, and only exactly coplanar pairs go
to a 2-D SAT. The reference rerun has 0 disagreements over 346 rows, and the corrected set has 51
true overlaps, all 51 detected, no misses. The exact test costs little because it is only used on
ambiguous pairs.

With a trustworthy judge, the candidate's real limitation was visible and different: it is
*conservative* everywhere (no optimistic error, no missed contact), but its convex cover overfills.
The 3-5 mm bin's P95 error was 3.73 mm, driven by four B2_2 samples on `Link3_p3 | Link5_p8`.
The first attribution of that overfill was wrong. The sampling script used `contains(point) is True`
(inside) as the outside flag, so the reported "p8 42/300 outside at 5.876 mm" and "p3 174/300 up to
38.5 mm" were **inside** points. With `contains is False`, p8 has 353/400 outside points but only
to P95/max 1.13/1.32 mm, while p3 has 157/400 outside at 4.02/5.31 mm (24 >3 mm): the dominant
side is Link3 p3, not Link5 p8.

The local correction therefore replaced only Link3 p3, using 50 original-mesh pieces selected from
a 2 mm `merge=False` decomposition (4 old + 50 = 54 pieces; p3-region coverage max 0.078 mm;
whole-Link3 overfill P95 1.56 mm, max 2.40 mm). Link5 stayed at 13 pieces. The fixed set gives
3-5 mm P95 **1.64 mm**, B **1.54**, C 1.58, overall 1.54, 51/51 overlaps, 0 misses, 0 unknown,
A 0/0. The 2x2 isolation is decisive: Link5-only leaves B2_2 at -3.89 mm; Link3-only drops it to
-0.92 mm; both sides add 810 pairs and no benefit. Query cost 702 pairs, median 0.071 s.

The pre-fixed holdout (seed 20261106, 317 rows, 12 new C clusters, 8 B families) gives 3-5 mm P95
1.58, C/B 1.60/1.42, 26/26 overlaps, 0 misses, 0 unknown. Coverage is short: only two new C
clusters reach overlap, so the cumulative count is 9, not 10; the holdout also did not reproduce
the dev p3 overfill, so it confirms no regression rather than independently reproducing the gain.
The branch is "passes the measured accuracy/safety acceptance; add one independent shallow-overlap
C cluster before discussing lidar; no PPO".

Three process lessons: a measurement chain used as an oracle needs its own oracle, and exact
arithmetic is cheap enough to use on the ambiguous cases; a candidate that never reports a larger
gap than the reference can still fail an accuracy criterion, because "conservative" is not the
same as "within tolerance"; and a sign is a measurement: "outside" must be `contains == False`, and
every overfill number must say which side of the surface it is on.

## 8. Stage 4.13b close: the near-zero trigger and the lidar alarm were both measurement questions

Two loose ends remained after the local correction. The first was the 0.5 mm near-zero condition in
`closest_to_in_frame`: it calls the exact triangle predicate only on leaf pairs whose 15-feature
distance is below 0.5 mm. That is an acceleration heuristic, not a conservative trigger; a true
intersection can have a larger closest-feature distance, and the BVH leaf pair can contain it while
the feature distance misses it. The final reference replaces it with a conservative triangle-AABB
screen inside each visited leaf pair, followed by the exact predicate on every AABB-overlapping
pair. Re-running the development and holdout sets gives **no label and no distance changes**
(346 and 317 rows), with AABB/exact-test medians 9.5/7 and 56/56 and maxima 1572/1251; the reference
median rises from ~6.6/6.8 s to 7.26/8.49 s. The candidate results therefore did not need a
recompute, and the heuristic is no longer used for certification.

The second was the radar question. The old box proxy's lidar alarms over the 1800 recorded operating
poses are dominated by Link2 (298 steps at the 0.02 m reward margin) and Link3 (50) with the
deployed built-in safety table; the external 1-box/4-slab tables flag Link5/Link6 instead. These
are different proxy versions on the same poses and model, so the two are reported separately and
their percentages are not compared. The earlier five-pose table mixed cap values with exact
distances and mixed the 0 mm and 20 mm thresholds; it is marked superseded. The corrected cap
semantics: 1 exact (48.876 mm), 28 `certified_culled` at a 50 mm lower bound, 0 unknown; the lower
bound is valid for 0/20 mm classification but not for an exact median/P95 or a nearest point.

The 2x2 on 29 alarm rows (five poses plus four by a pre-fixed rule) compares arm box/hull x lidar
box/hull. Contact/margin false positives: A (box+box) 11/16, B (arm hull+radar box) 7/10,
C (arm box+radar hull) **0/0**, D (hull+hull) **0/0**. The lidar box is the dominant false-alarm
source; the arm box contributes less; replacing only the radar box with the radar hull removes the
original proxy's **11 contact and 16 margin false alarms in these 29 valid samples**. All 29
reference distances are at least ~48.9 mm, so this is far-distance attribution only, not
near-contact precision or miss detection. The earlier "arm-side box" conclusion is retracted.
Alarm-selected proportions are not run-distribution rates. A future C-cluster
search may start from any seed whose independent reference is separated even when the candidate is
already conservatively in contact at s=0; the previous candidate-separation gate was wrong.

The local seam check (857 boundary faces, 500 samples) found an observed maximum gap of 0.0745 mm
with none above the 0.10 mm contact tolerance; that is an observation, not a strict no-gap proof.
The targeted tenth C cluster was not found within the recorded budget: its top seeds had reference
distances 1.5-3.4 mm but the candidate was already in contact at s=0 and their Link3 witness was
~39 mm outside the old p3 hull (a new-piece boundary, not the old p3 region). The cumulative
true-overlap count stays at 9, so the stage-close coverage condition is explicitly not met; no dense
interpolation was used to manufacture a tenth cluster.

## 9. Stage 4.13b radar replay: the far-distance baseline did not survive near contact

The next step after the 2x2 was to test the radar hull on the full operating distribution and on a
pre-fixed near-contact set. Both were run before the choice; the near set's selection rule (seed
20261108, 50k joint-limit samples, MuJoCo proposal screen, 4 joint clusters, 6 screen bands,
0.03 m reference cap, 900-query budget) was written to `radar_near_contact_rule.json` before C/D
were evaluated.

The 1800-pose x 6-pair replay is complete (10800/10800, 0 missing). The independent reference has
37 exact rows (minimum 40.538 mm), 10763 certified_culled at 50 mm, 0 failed/unknown and 0
reference contacts, so the run-distribution miss rate is N/A. A has 192 contact / 379 margin false
alarms; C and D have 0/0. A->C and A->D remove all 192/379 with no new alarms. That is a real
far-distance benefit, but it cannot choose the baseline: no reference row is below 20 mm.

The pre-fixed near set has 342 reference rows (248 exact, 94 culled, 0 failed, 80 surface
overlaps). C/D are not sufficient. Contact false positives are C 114, D 20 (A 226); margin false
positives C 105, D 43 (A 139); exact-separated error P95 is C 25.11 mm, D 19.60 mm (A 26.71 mm).
D is accurate on most 0-5 mm rows and at 40-50 mm (0.71 mm P95 on the 37 far exact rows), but it
fails 5-20 mm: Link2 5-10/10-20 P95 9.25/12.44 mm, Link3 6.40/15.28 mm, and Link4/5/6 also exceed
3 mm. C fails even Link3 3-5 mm at 3.43 mm because its arm box is looser. All three detect 80/80
reference overlaps, so the intersection path is exercised; the failure is precision and false
contact, not missed overlap. Coverage gaps are recorded, not padded: Link2 has no 0-5 mm sample,
Link6 no 0-3 mm, Link1 no near sample.

The 16-row diagnostic side attribution was initially misleading because
`MeshRef.closest_to_in_frame` called `_containment` with the guest vertex in its own frame. For
Link3 this produced eight false `lidar_hull_only` contacts (the reference mesh-mesh distance was
0.7-12.5 mm). The fix transforms the guest vertex into the host frame before the winding-number
test. Auditing the fix: the 342 near-set labels changed **0** (all 80 contacts are surface
intersections, none containment); the 1800 replay has zero contacts, and a full reference-only recheck of all 10800 replay rows gives zero label changes; the candidate holdout has 26
surface contacts and zero containment. The candidate artifacts are therefore unaffected; only the
v1 hybrid attribution was invalid and is marked superseded. The corrected contact-side result is
4 `both_hulls` + 12 `arm_box_only`. D's residual distance error is mixed: on 12 separated rows, 6
are arm-hull-dominant (Link2 3.3-10.6 mm, Link3 4.3-5.7 mm), 3 are lidar-hull-dominant (Link3
1.3-2.7 mm), and 3 are small. The far-distance radar-box conclusion must not be extended to near
contact, and the near result must not be reduced to "not radar": both arm-box/hull and lidar-hull
over-approximations contribute.

Choice: **neither C nor D** meets the per-bin 3 mm near-contact requirement. D is better than C,
but not enough. The next minimal task is a local arm Link2/3 patch, plus a local lidar patch only
for the lidar-hull-dominant rows, validated on the same near set and replay; no global
decomposition, no box tightening, no PPO. The Link3<->Link5 candidate remains frozen.

## 10. Stage 4.13b radar round 2: attribution first, then one shared radar patch

The round started by freezing the inputs and separating four label classes: strict surface
intersection, complete containment, clearance <=0.10 mm, and clearance >0.10 mm. The development
near set has 80 strict surface overlaps, 0 observed complete containment, 1 clearance <=0.10 mm
and 261 >0.10 mm, so both 80 and 81 are kept as denominators. Raw STL hosts are not watertight;
their complete containment is unknown and is not reported as separation. The old shorthand
"0 mm contact" is not used for the 1e-4 m tolerance table.

All 111 exact separated rows with MM-D >3 mm were attributed, not a sampled subset. The four
representations use the same transform, atomic constituents, union-min and MeshRef query. Results:
Link2 45/45 arm-side, Link3 13 arm / 10 radar, Link4 12 radar / 2 arm, Link5 13 radar / 2 arm,
Link6 14/14 radar. The monotonic relations HH <= HM/MH <= MM hold on every row (0 violations), and
HH vs the stored D GJK value differs by at most 0.018 mm. The single-side gains are reported but
not summed: the interaction term is material on Link4.

The shared radar cause justified one candidate, not three patches: replace the single global lidar
hull with 95 per-component convex hulls. All 95 components are retained (54 watertight, 41
non-watertight, 48 degenerate); the old hull is not retained; the union is not the old hull. The
asset records the source hash, weld/split/hull settings, seed, versions, per-file hashes and
mapping. Sampled coverage max is 0.049 mm; sampled unsigned overfill is P95/max 2.16/22.15 mm with
inside/outside unknown, and watertight-component outside is P95/max 8.15/51.14 mm. This is an
observation, not a proof, and the candidate is not a deployment asset.

On the fixed set the candidate lowers strict/tolerance/margin false positives 12/20/43 -> 10/14/28
and exact-error P95 19.60 -> 16.69 mm, with 0 false negatives; all 80/81 positives remain. On the
new holdout (seed 20261109, 187/500 references, 36/36 positives) the false positives go 10/11/31 ->
8/9/17 and P95 17.29 -> 12.65 mm. Link6 passes 0-20 on dev and holdout; Link5 passes 0-20 on the
holdout and 10-20 on dev, but dev 3-5/5-10 are 3.11/3.94 mm (just over). Link2 is unchanged and
fails; Link3 and Link4 still fail 10-20. This is a local success, not an overall pass. The 1800
replay reference was rechecked component-aware with 0 changes; D min is 40.12 mm and the candidate
is a subset of D's lidar hull, so no new alarm can occur.

Two tooling defects were found and kept visible. The containment implementation only used the
first mesh vertex; it now uses one representative point per connected component, with deterministic
regression cases, and flags non-watertight hosts unknown. The holdout search writer also omitted
the contact reason string; the original file is kept and marked, and the relabeled file is used for
strict/tolerance tables. Both fixes changed 0 labels, but the historical artifacts are not
pretended to be the corrected ones.

## 11. Stage 4.13b simple boxes: local blocking is not global stability

The user allowed a simplified arm collision cover: a single box per link, cross-section between the
thin shaft and the thickest housing, slightly shorter along the link, and a solid box_link. The
arm boxes are in `assets/ranger_cr10_simple/ranger_cr10_simple.urdf` (full extents) and the matching
MuJoCo XML; the flat USD is the independent PhysX asset. box_link could not be one AABB: its mesh is
a thin shell with a left enclosure and a right mounting plate, and a single AABB puts Link1/Link2
inside it at the default pose (-274/-220 mm). Two boxes preserve the gap for the arm mount. The
default config, reward proxy and frozen assets are untouched.

The test config `RANGER-CR10-TELEOP-SIMPLECOLL` has self-collisions actually enabled on the imported
articulation (checked on the stage, not just the YAML). 77 filtered pairs exclude chassis/steering/
wheel, adjacent arm and AG95 closure pairs; arm-vs-box, arm-vs-lidar/d435 and non-adjacent arm pairs
remain enabled. Local blocking works in slow joint-target tests: the box left enclosure and the
non-adjacent Link3<->Link6 pair stop at contact (on pair distance -0.026 mm / +9.74 mm) while the
off comparison penetrates 24.3 mm / 21.7 mm. But the global behavior fails: self-on hold moves the
base 0.182 m (off 0.029), small sinusoidal motion produces ~189 kN and 0.193 m, and the plate target
stops 69.9 mm early. The plate result is confounded, not a clean pass. The cause still to isolate is
the remaining chassis/adjacent self-contacts or ineffective filtered-pair application; do not call
"self-collision enabled" a validation pass.

The simple distance proxy comparison shows the trade-off: on 1800 poses it removes all 379 old A
margin false alarms, but on the 342 near rows it misses four true Link3 path overlaps (P0021--P0024)
because the shortened Link3 box does not cover that surface region. It is therefore not a reward
proxy. Next work: isolate the global self-collision contacts/filters, restore coverage of those four
Link3 regions, then decide whether the simplified box length is acceptable.

## 12. Stage 4.13b v2: the self-collision "failure" was a filter and test-protocol artifact

The v1 stage-4.13b conclusion -- local blocking works but global self-collision is unstable -- was
reopened because three independent effects had been read as physics failure.

First, the test protocol did not hold the pose it claimed. Zero action with `use_default_offset`
left the joint targets at zero, so the arm moved to a zero pose (the 2.3--2.8 rad "drift" in the
first stability JSON). The 200-step hold also hit the 200-step time-out exactly: the last env step
reset the robot to the origin, so the final base position looked like a 0.18 m displacement. A
`base_contact` termination could additionally teleport the robot on the first large contact. The
v2 tests therefore disable `base_contact`, `bad_orientation` and `time_out`, use
`use_default_offset=False`, and hold the reset home joint targets.

Second, and decisive, the filtered pairs were not effective. The v1 writer looped over body pairs
and called `ClearTargets` for each pair, so a collider that appears in several pairs kept only the
last pair's targets; the 77 recorded pairs collapsed to 21 surviving pairs with one target each.
Accumulating all 78 pairs and 272 targets fixed that but still produced `base_link` vs front/rear
left/right wheels at 83.6/72.1/55.7 kN and gripper-link contacts at 2--5 kN. The contact points are
the wheel/steering positions and the minimum separations (-20.1/-18.5/-145.4 mm) match MuJoCo's
169--254 mm chassis-wheel/steering overlaps. **PhysX ignores collider-level `FilteredPairsAPI` in
this asset; the same pairs applied to rigid-body prims produce zero self-contacts.** The fix is
body-level filters with accumulated targets, not lower stiffness, higher damping, moving box_link
or changing the default pose.

Third, the reported "P0021--P0024 new distances 1.19/4.18/5.18/18.62 mm" were the global minimum
over every arm link and every protected collider, then compared with a reference label for the
Link3-lidar pair. Recomputing per pair: those numbers are Link5-vs-base (P0021--P0023) and
Link4-vs-base (P0024); the Link3 box to lidar is 52.93/51.94/51.60/42.29 mm in both v1 and v2.
The 20 mm global false-safe rows are D0106/D0109/D0157/D0264, not P0021--P0024. The old table is
kept as history; the v2 comparison exports per-row global and row-pair distances and shows both
confusion matrices, so a global true positive cannot be mistaken for pair detection.

The v2 geometry addresses the original joint-overlap concern with evidence rather than a uniform
scale. Link4's box is shortened to the central 48 mm between joint4 and joint5 (30 mm and 47 mm
end retreats); Link5's box is re-centred from the distal side to the central/proximal 80 mm
(55 mm before joint5, 83 mm before joint6); Link1's bottom is raised 10 mm; Link2/3/6 are
unchanged. Default adjacent box distances become 40.0/16.0/25.8/2.0/44.4 mm, and across the 1800
operating poses every adjacent, non-adjacent and protected pair is non-negative. The remaining
coverage gaps are deliberate joint-end retreats, not accidental overfill; the Link4/5 surface
coverage drop is recorded rather than hidden.

box_link was re-measured component-wise. The left enclosure shell/frame ends at a lid at z=0.2555;
the v1 box top of 0.3816 was there only to include small accessories (a bracket, two plates and a
connector). The v2 left box stops at the lid and a small 0.18x0.18x0.1261 m box covers the visible
top accessory (7.8% of the lid footprint); the right mounting plate collision was removed per user
request and is visual only. The freed volume is 0.0525 m3 gross, 0.0484 m3 net of the top box; 494
sampled accessory surface points (mostly p1/p2) remain outside. The free over-box test drives Link2
through the old upper slab (-91.5 mm against v1) and reaches the target with +18.6 mm against v2,
no contact. The old plate target no longer corresponds to a collision; it is recorded as
not_applicable rather than a plate pass.

Two smaller defects were fixed in the candidate build. The AG95 conversion left
`gripper_finger1_inner_knuckle_joint` and `gripper_finger1_finger_tip_joint` with an empty
`physxMimicJoint:rotY:referenceJoint`; all seven now target `gripper_finger1_joint` (gearing,
offset and limits unchanged). The old Link3-Link6 blocking target was also confounded: the
gripper fingers hit the box at steps 72/75 before the target pair at step 111, so the "9.74 mm"
stop was not the target pair. The clean target keeps every arm box in front of the box
(x > -0.02, Link6 x > 0.12) and contacts only Link3-Link6.

The chassis collision needed the same layer audit. The MuJoCo model used an AABB box of the
ranger_base_link mesh (0.4926 m3), while the URDF/PhysX chassis was already the mesh convex hull
(346 faces, 0.3331 m3). The box was an overfilling proxy, not the real collision. A trial scaled
the URDF chassis collision mesh by 0.98 and used the same scaled 346-face hull in MuJoCo (0.3135
m3); across the 1800 poses the arm-chassis minima were Link1 55.3 / Link2 62.2 / Link5 68.3 mm.
The tighter hull made the global simple proxy report a P0024 false-safe (Link5 box +10.6 mm while
the original Link5 mesh still penetrated the unscaled chassis by 66.4 mm). Per user request that
trial was reverted; the current candidate keeps the previous version: URDF/PhysX unscaled hull,
MuJoCo AABB box. The 1800-pose arm-chassis minima are Link1 52.05 / Link2 59.0 / Link5 24.14 mm,
all positive, and the global proxy is back to tolerance FN0/FP164, margin FN4
(D0106/D0109/D0157/D0264); row-pair metrics are corrected to 20/81 and 42/190 after the
atomic-geom union fix (the earlier 31/60 came from the last Link6 geom overwriting the main box).

The distance proxy still fails as a reward proxy even after the geometry: row-pair tolerance
misses 20/81, margin misses 42/190 after the union fix. All 20 Link3 tolerance misses localise
to the distal joint4 retreat (local x -0.574..-0.610, outside the box end -0.554); the earlier
"11 Link6 misses" was the last-geom overwrite (d455 instead of the Link6 main box), not a real
gap. Filling the joint gap to remove the Link3 misses would reintroduce adjacent overlap, so it
is not done.
Single-env self-collision stability and the three clean blocking tests pass. The 64-env test was
then completed under the fixed protocol (home, 10 Hz, explicit hold, no randomisation or
terminations) and passed hold/reset/partial-reset/motion/base/blocking with every env confirmed to
have self-collision and 23 body-filtered prims. That result is limited to the fixed protocol; it is
not a random-initialization, arbitrary-action or all-scale guarantee. No PPO and no reward-proxy
replacement were done.

## 13. Stage 4.13b v2: 64-env validation and the proxy aggregation bug

The single-env candidate was frozen and the 64-env test deliberately separated the action
semantics from the usual policy convention. With `use_default_offset=False`, a zero action drives
the arm joints to zero, so `hold` must be built explicitly (`zeros`, then `arm=current_q/scale`);
the gripper is not in the 8-D action. The test used the same 5 ms physics, 20x decimation
(10 Hz control) and fixed home pose as the single-env run, disabled reset/gain randomisation and
all terminations, and used the body net force sensor for all 64 envs plus exact body-pair views
for envs 0-3. It passed hold, all-reset, partial reset of 8 envs, small sinusoid, base motion and
the two blocking targets. Every env was confirmed at runtime to have self-collision enabled and
23 body-filtered prims. The final 64-env control step was 0.1689 s versus 0.1641 s for 1 env,
i.e. only 2.9% slower for 64x the envs; throughput was 379.0 env steps/s and 7,581 physics
steps/s, with about 11.98 GB total GPU memory used (RTX A6000; earlier run was 0.1775 s / 360.6
env steps/s, so treat the percentage as run-to-run varying at the few-percent level).

The proxy work then found an aggregation bug that invalidated the earlier per-pair misses. The
distance function stored one value per `(arm, protected)` pair, so each successive geom overwrote
the previous one; for Link6 the last geom was `d455_link_col`, and the Link6 main box was never
used. The apparent "11 Link6 wrist misses" were therefore the d455 distance, not the main box.
After storing `(distance, arm, geom, protected)` for every atomic geom and taking the union min,
the v2 row counts became 61/10/20/251 tolerance and 148/39/42/113 margin; all 20 remaining
tolerance misses are Link3 joint4-end points, and Link6 row tolerance FN is 0. The P0021--P0024
Link3-lidar distances remain 42.3--52.9 mm, while the global winner is Link5-vs-base.

The patch candidate was kept separate from the physical asset: the patch boxes live only in
`scene_simple_v2_proxy.xml` and are not in the URDF/USD. The Link3 wide box removes all 20 fixed
and 15 new row tolerance misses but adds 15 fixed/3 new tolerance false positives and 17 fixed
margin false positives; the tight box lowers the fixed tolerance FP to 7 and margin FP to 9 but
leaves 1 fixed/3 new tolerance misses. Adding a Link6 box gives no FN benefit and adds 5 fixed
tolerance FP and 1 margin FP, so it is rejected. The global margin still misses D0157/D0264.
The proxy is therefore an offline trade-off, not a reward replacement; no PPO was run.

## 14. PhysX-consistent proxy round: the collider frame, global labels and contact offsets

The previous round's global confusion matrix mixed two different objects. The 342/71 row
references are arm-lidar original-mesh queries; the global proxy is the minimum over all
arm/protected pairs. A row where arm-lidar is safe says nothing about arm-arm or arm-chassis, so
its global label is unknown, not TN. The corrected rule is: global unsafe if any confirmed
reference pair is unsafe; global safe only if every pair in the declared scope is validly safe;
otherwise unknown. A (original mesh) is retained per-pair only. D0106/D0157/D0264 looked like
"global margin FN" under the old A-only scope; under B they are global unsafe through other real
pairs (Link3-Link5, Link1-Link6, Link4-Link6), while D0109 is B-global safe. The 42 per-pair A
margin misses remain a separate A-vs-B difference.

The new proxy was built from the actual flat-USD collision prims rather than from the v2 MuJoCo
boxes. The first attempt composed the USD rigid-body frame; that produced a 90° arm-box rotation
and a 263 mm Link3-lidar distance where the actual collider is 48.5 mm. The reason is that the
instanceable `collisions` scope is authored in the URDF link frame (also the MuJoCo body frame),
while `/rangercr10lidar/<body>` uses a different but equivalent rigid-body convention. The fix was
to use the link-local xform chain from the body's `collisions` scope. The chassis also had to stop
using the old AABB: the actual PhysX shape is the unscaled `ranger_base_link` convex hull (175 hull
points). Fixed-joint merging maps box_link/cr10_base_link/lidar_link0/d435_link to base_link and
gripper_base_link/d455_link to cr10_Link6. The proxy keeps 22 relevant colliders; the 8 wheel/
steering colliders are listed out of scope rather than silently replaced.

The union regression now enforces the old bug's opposite: atomic entries, order-independent
minimum, adding a far component cannot remove the minimum, and the Link6 main/AG95/D455/fingers
are all present. Against the actual shapes B, the MuJoCo proxy has zero per-pair and global
confusion and distance error below 1e-8 m on the fixed, new and targeted rows. Against the
original mesh A, the fixed set still has 21 tolerance and 42 margin FN; these are simplification
differences, not proxy implementation errors.

Two reward-semantics decisions are recorded rather than hidden. Link1-vs-chassis/cr10_base is
excluded as the joint1 mount (the old collision_parts.STRUCTURAL), even though PhysX leaves
Link1-cr10_base active because cr10_base is merged into base_link. Non-adjacent arm pairs remain
active; on the 1800 operating poses B global margin flags 691 poses, all through Link4-Link6 at
2.56-20.00 mm. This is why a lens that only checks arm-lidar was misleading.

Contact timing was checked on the two blocking paths. The measured contact offsets are per
collider, 0.5-8.70 mm, with rest offset 0; they are not a uniform 20 mm. Actual first contact was
step 75/105, proxy contact-tolerance step 75/104, and the pair identity matched. PhysX can
generate contact points before geometric zero, so the offset was left untouched; the timing
comparison is not used to force numeric agreement. No PPO, `safety.py` replacement or default
deployment change was made.

## 15. Independent SIMPLECOLL reward integration and frozen-policy rollout

The B distance was wired into the independent task without touching the default safety module.
`mdp/phys_proxy_reward.py` loads a stable shape export (22 relevant actual colliders) and reuses
the existing `phys_proxy` union-min GJK query. The independent config replaces only
`arm_sensor_clearance`; the formula, weight 2.0 and 20 mm margin are the existing quadratic
margin penalty. The first interface check caught a failure-policy detail: an unknown or
max-iteration query must not be used as a safe distance, so it is converted to distance 0 and
counted, never silently passed through. A contact is 0 and the reward is -1; no negative
penetration is needed. The Link6 group still unions the main box, AG95, D455 and fingers.

The frozen `model_9999` rollout is 64 env, 200 control steps, seed 42, with the actual
terminations and startup/reset randomisation. Command resampling is frozen for the sequence and
policy observation corruption is disabled for inference; neither is a training-config rewrite.
The policy loads with observation 117 matching the actor input and 8 actions; no NaN/Inf and no
B query failures. The only terminations are 3 `base_contact` events in 12,800 env-steps. The
control step costs 1.425 s mean because the B query is CPU; this is the expected cost of the
first runnable version, not a reason to block the short training decision.

Link4-Link6 is the closest active pair in 99.97% of env-steps, but only 79/12,800 (0.62%) are
below 20 mm, with no contact. Its safety contribution is 79.6% of the safety term, while the
safety term itself is only 0.46% of negative reward magnitude. That is a real near-distance
signal, not a false positive, and the first-version 20 mm margin and weight stay. The result is
"short training can be prepared", with CPU reward throughput as the main operational cost.
No PPO was run; no default asset, `safety.py`, model, actor, observation or action was changed.

## 16. Budgeted short PPO fine-tune: real updates, no demonstrated benefit

The independent B-reward task was used for a real 50-update PPO fine-tune from model_9999, not
inference. The checkpoint's agent.yaml was used, so the horizon was the actual 24 steps/update and
the actor/critic/optimizer/iteration state loaded together; the runner reported 17 optimizer state
entries and the initial actor/critic weights matched the checkpoint elementwise. The training
sampling used the actual termination and reset randomisation, not the frozen evaluation command
sequence. The run completed in 1355 s, with 50 updates, 76,800 env-steps and a complete
model_10048.pt; actor and critic tensors changed, so gradients occurred.

The training losses fell, but the safety signal did not improve: B safety per env-step went from
-0.0171 to -0.0223 between the first and last ten updates, and Link4-Link6 stayed near 47% of
env-steps below 20 mm with no contact. The actual adaptive learning rate was 1e-5 while the
configured initial rate was 5e-4; the frozen eval also differs from the training command
distribution, so the short run cannot be read as a safety training success.

The same-protocol before/after evaluation (64 env, 200 steps, seed 42, same commands/reset/
inference) is the decision evidence: the candidate was slightly worse on EE position
(+2.17 mm mean), orientation (+0.00073 rad), safety (-0.265), Link4-Link6 <20mm (+2 env-steps)
and actual non-wheel PhysX contact (2/5 -> 4/9 env-steps/body-events). These counts are small and
the rollout is short, so the correct wording is "training chain passed, benefit not established";
the candidate is retained as an experiment, and the recommendation is to stop and keep
model_9999 rather than replace deployment. A future run should change one variable (the actual
adaptive LR or the safety-term weight) as a separate short comparison; this round did not
auto-extend or tune.

## Memory-document cleanup (2026-11-29)

PROGRESS.md had grown to 1,652 lines and MEMORY.md to 990, so both were exceeding their
roles. The verbatim pre-cleanup files are frozen at
`docs/plans/PROGRESS_ARCHIVE_2026-11-29.md` and `docs/plans/MEMORY_ARCHIVE_2026-11-29.md`;
the current PROGRESS.md is a short state snapshot and MEMORY.md is the durable-contract list.
No historical evidence was deleted. The runtime/tool index is
`docs/plans/RUNTIME_AND_TOOLS.md`.


## Stage 4.16: why the default pose was 89 mm off

The Stage 4.15 default q1 is 0.813893 rad. The USD's hard q1 limit is 0.94, matching the
URDF and MuJoCo, but its explicit soft limit is 0.697. With
`soft_joint_pos_limit_factor=0.9`, `reset_joints_by_scale(1.0)` clamped q1 at reset to
0.697; the reset TCP was 53.5 mm from the authored target. The MuJoCo deployment starts at
0.8139, so training and deployment began from different poses. MuJoCo FK matches the target
to 0.025 mm, and a zero-action hold sags only 8 mm, so this was not a TCP transform or a
gravity problem. The exact default was also absent from the finite target pool, so the actor
at the default observation emitted a large action. Stage 4.16 fixes the reset limit in its
own env with `soft_joint_pos_limit_factor=1.0` (verified q1=0.813893) and adds a 160-row
default neighbourhood to the screened pool; rewards and the network are unchanged.

## Stage 4.16: 20k precision run result

The run completed 20,000 new iterations in 129,275 s with 81 checkpoints. The reset-limit
fix and the 160-row default quota improved held-out metrics against Stage 4.15 in the same
precision env, but did not meet the absolute precision targets: default hold stayed around
95-102 mm, full-space position 60.9 mm, orientation 6.17°, 50/5 58.8%, 30/2 18.0%. The
high_60 capability was retained at 84.4% for model_18000 after dipping at 10000/15000. The
default problem is therefore not just reset clamping or coverage count; it needs a different
training mechanism. model_18000 is selected over the final model_19999.

## Stage 4.17: default-pose audit and short ablations

The Stage 4.16 q1 action report mixed the initial action (-2.08, delta -0.5206) with the
final 30-step action (-2.668, delta -0.6671); the final target 0.1468 matches the measured
q 0.14686 and there is no action clipping. The exact default + zero-base joint event was
only 0.014% of Stage 4.16 resamples, so the 160 default rows did not provide the joint
task. Stationary reward analysis showed the coarse position kernel has only ~0.9 reward/m
at 10 mm; orientation is linear -4/rad. Four 500-iteration, 1024-env ablations from
model_18000 were run: control, A (default_ratio 0.2 + standing 0.5), B (orientation -6),
C (fine weight 1.5). All completed; fixed 0/250/499 results are in PROGRESS.md. The next
gate is Stage 4.18 Gate 0: a stable weights-only resume whose first-update KL is <0.2 and
whose fixed selection/high_60 metrics do not collapse; no reward change before it passes.

## Stage 4.18 Gate 0: stable resume

The Stage 4.17 Control collapse was reproduced as a weights-only resume shock: 1024 envs and
LR 1e-4 gave a first-update KL of 11.1, dropping model_0 from 38.1% to 22.1%. Repeating from
model_18000 with 4096 envs and LR 3.3e-5 gave KL 0.0245, model_0 38.0%, 499 37.9% and
high_60 83.3% — Gate 0 passed. Gate 1 M1/M2/M3 use this stable setup; the final-only hold-out
is untouched.

## Stage 4.18 Gate 1: M1/M2/M3

With Gate 0's 4096-env / 3.3e-5 stable resume, three 500-iteration mechanisms were tested:
M1 default action L2 + narrow default position + default sampling; M2 position-orientation
product kernel; M3 both. M2 is the only near-candidate (38.4%/10.6%, high_60 83.3%,
default 95.4 mm/0%); M1/M3 lower default but degrade strict success, and M3's high_60 is
81.1%. No 20k run was started; the final-only hold-out remains untouched.

## Stage 4.18 Step 1: the default-hold reward audit stopped the second ablation

The 5-minute audit compared zero action and model_18000 on the exact default in the precision
env. Zero is geometrically at 7.23 mm/0.33 deg but receives a -2.0/step `arm_sensor_clearance`
penalty because the box proxy reports Link2-lidar 0.00 mm, Link2-base 7.49 mm,
Link3-Link5 6.70 mm and Link4-Link6 12.10 mm at the authored pose. The fine meshes at the
same q are 51.61/37.68/31.51/24.96 mm with no intersection, so the proxy is a false positive
at the default. The policy's total reward is 9.443/step vs zero 8.673/step; leaving the
default earns +1.81/step in clearance, more than the tracking/arm-deviation loss. This is why
the default hold plateaus near 95-102 mm and why the 0.5/step M1/M2/M3 terms cannot move it.
Per instruction, the reward-table pause condition was triggered and Step 2 (M2_1k,
M2_StrictDef, M2_ZoneFine) was not started; no 20k run and no hold-out read. The next
engineering step is to repair or re-justify the default clearance proxy, then re-baseline.

## Stage 4.18 region clearance audit: boxes cannot be both tight and cheap here

The policy's steady poses in low/mid/transition/high are all safe by the triangle-mesh
authority (minimum 24.8-38.4 mm), but the current box proxy reports 0-19.5 mm and applies the
clearance penalty everywhere. The default has fine distances 24.96-51.61 mm and a 0.00 mm
Link2-lidar box overlap, i.e. -2.0/step. OBB lidar, one OBB per collision geom, axis-aligned
slabs, and recursive convex-hull splits into 2-32 OBBs were tested offline. They remove the
Link2-lidar false positive but leave Link2-base at 7.48 mm and Link4-Link6 at 12.10 mm; the
default penalty bottoms out near -0.6/step. More pieces do not help because a box corner, not
a mesh point, owns the minimum. Gate A's false-positive elimination therefore fails, and the
clean Control_ProxyFixed run was not started. The next viable direction is an exact convex-hull
distance (batched GJK) or a mesh/SDF proxy, optionally with the box proxy as a broad phase.

## Stage 4.18 GJK feasibility: accurate but too slow in the first prototype

The NumPy GJK on the existing collision hulls reproduces MuJoCo's collision distance on the
400 pressure poses (0 misses, 0 false positives at 15 mm, max +0.31 mm) and makes the default
clearance term zero (24.96 mm). The arm-link box-corner false positives are therefore solved by
GJK, not by more boxes. The low-region Link5-base contact is a different artifact: the chassis
box is much larger than the visual `base_ranger_link` mesh (physics -35.0 mm vs fine 75.5 mm);
using the visual chassis hull gives 66.4 mm. The 4096-env benchmark of a vectorised 14-subset
GJK with a 3x3 solve each iteration costs 472 ms/step on the model_18000 distribution and
4.42 s/step on a random mixture, versus a 276.85 ms/env-step baseline (+172% / +1607%). The
prototype is not production code; standard simplex reduction and an analytic broad phase for
the common pairs are required before integration. No safety.py change and no training.

## Stage 4.18 hybrid audit: the protected set was incomplete

The base assembly is chassis + hollow top control box (`box_link`) + CR10 mount + lidar/d435 +
eight wheel/steering links. The current safety table only covers chassis/lidar/d435, so the
reward cannot see the top box, mount or wheels. A single convex hull of the hollow box fills
its cavity and reports Link2-box 0.0 mm vs fine 99.1 mm; a 12-piece convex decomposition gives
99.1 mm. The visual chassis hull gives Link5 low 32.8 mm (the collision box was -35.0 mm). The
full hybrid 400-sample fine Gate A remains open because the 106,920-triangle chassis exceeds
MeshRef's leaf budget. A flat tight broad phase with 266 pairs has more absolute candidates
than the 56-pair table; a hierarchical broad phase is needed. Fast GJK with a support-plane
early stop is +25% (model) / +209% (random) per env step, above the <10% target. No source
change and no training.

## Stage 4.18 outer-hull Warp and the Hybrid Gate A blocker

The Warp GJK support loop was dominated by hulls of 664-931 vertices. A 64-direction outer
polytope built from support planes moved outward by 0.5 mm (contains the original hull) cuts
the 4096-env model-distribution GJK to 13.9 ms + 1.9 ms transform = 15.7 ms extra (5.7%),
meeting the <10% target; random is 90.4 ms extra (32.7%). The broad phase still releases
24,906 random pairs, so a two-level filter is required. The hybrid default diagnostic shows
non-adjacent false contacts from arm collision-hull concavity: Link2-base 0.88 vs fine 40.84,
Link2-mount 0.00 vs 37.68, Link2-box 0.00 vs 150, Link5-gripper 3.17 vs 38.40. Fixed pairs
(Link6-gripper/d455, Link1-base/mount) can be exempted, but the Link2/Link5 cases need
multi-convex arm decomposition and tighter chassis/box proxies. The complete 400-sample
Gate A remains open; no safety.py change and no training.

## Stage 4.18 Hybrid Gate A closes; the performance gate does not

The visual arm hulls, 48-piece box and full entity set removed the default false contacts.
The 400-sample independent fine check gave 0 misses and 127/1,152 conservative near-pair
false positives (hull contains the non-convex mesh, so this direction is unavoidable without
decomposing every arm link), with default and all region steady poses at zero penalty.

Standalone GPU timings are misleading. AABB+OBB parent filtering plus Warp GJK costs 34 ms on
4096 model poses in isolation, but the same call inside the training step adds 63 ms/step
(6.43 s -> 7.95 s per iteration, +23.6%): the Warp launch waits for PhysX and the reward is on
the critical path. A Torch GJK variant removed the host sync but was both slower and failed
the 12.75 mm pair, so it was rejected.

The short-run gate was then relaxed to ≤30%, because the purpose was to measure the control
value of the proxy fix. Hybrid was integrated and run for 500 iterations against the existing
same-protocol Box Control. Selection 50/5 rose 37.9%→74.4%, 30/2 10.4%→36.7%, default 6 s
hold 96.8→81.2 mm, low 113.1→100.1 mm, high 50/5 43.3%→80.0%, while high_60 success was
preserved (92.8%→93.3%, pos +7.4 mm). Wall time was 3322→4259 s (+28.2%, throughput -22.0%).
This establishes the old box proxy as a material cause of the control degradation in one
seed; it does not prove the effect across seeds. No 20k and no FINAL-ONLY Hold-out.

The formal 20k continuation then had to solve one RSL-RL detail: `OnPolicyRunner.load` sets
`current_learning_iteration` to the checkpoint's saved `iter` and `learn(N)` runs
`range(start, start+N)`, so a full resume from `model_499.pt` replays iteration 499. A
`--resume_next_iteration` flag on `train.py` now starts at 500, giving the requested 20,000
new updates (500–20499) while still restoring actor, critic and optimizer moments. The 64-env
smoke wrote `model_500.pt`/`model_501.pt`, confirming the new files rather than an overwrite.
The first long run was launched as an agent background shell and was killed by session
teardown at iteration 12485; resuming used `setsid` so the process no longer depends on the
shell lifetime, from `model_12250.pt` with 8,249 iterations remaining (12251–20499).

## Architecture refactor Phase 0: how the audit was measured, and what it confirmed

The Phase 0 audit started as six parallel read-only subagents; all six failed on proxy
`ECONNRESET` before returning, so the measurements were redone inline with deterministic
scripts (no reliance on the failed agents). The audit doc records: 192 scripts / 50,751 lines
under `scripts/ranger_cr10` (16 ACTIVE, 17 SHARED, 38 REFERENCE, 120 HISTORICAL, 1 DUPLICATE);
91 files with `sys.path.insert`; 47 registered environments (19 Ranger CR10, 28 other);
five confirmed script-duplicate deploy files (plus go2_piper differing in one sleep multiplier)
and `scripts/ranger_cr10/warp_gjk.py` as a 162-line subset of `mdp/warp_gjk.py`; core reverse
dependencies on `workspace_limits.py`, `reach_table_48.json`, both target-pool files and
`phys_proxy.py`.

The Stage 4.19 clearance metric bug was reproduced without training by a fixed-input script:
the `CommandTerm.reset` extras show `min_clearance` = 0.024671 m and all eight component
clearance metrics 0, with `clearance_summary()` values all the same Python object. The baseline
was run three times and produced byte-identical JSON (SHA `a0b385e8…`), establishing that
refactor comparisons can use exact equality rather than an estimated noise band.

Phase 1 archived Stage 4.19 to `models/ranger_cr10/stage419/` (copies, hashes verified against
the required baseline) without touching any existing file; added the independent
`config_full_best_stage419.yaml` and verified it reproduces the recorded MuJoCo CSV exactly
plus `--headless --duration 3` (6.7 mm / 0.31°, clearance 19 mm). Existing `logs/`, `outputs/`,
`models/` and user-modified docs were preserved; no commits were made.

## Architecture refactor Phase 1.5/2A/2B: choices and checks

The Phase 1.5 rewrite replaced the loose comparator with pre-write validation and explicit
shape equality because the original script could overwrite its own reference and NumPy
broadcasting could turn a malformed array into a pass. The self-test builds 19 corrupted
reports (shape, empty, NaN/Inf, missing field/metric, SHA, seed, term names/weights, value
shift, missing phase) and four path-guard cases; all are rejected as intended. The three
original baselines were left untouched and the reruns remained byte-identical.

Phase 2A moved the verbatim loop into `locomotion_deploy.py` and parameterised only
`platform_dir` and `sleep_scale`. Verification uses a deterministic fake clock (0.003 s per
`time.time()` call), fake viewer counting 420 steps and a recording fake policy; old scripts
were loaded from `git show HEAD` as temporary copies in the same platform directory so their
`__file__`-based root resolution matched. Every platform's qpos/trajectory, ctrl, 210-D
history observation and sleep timing matched exactly. Real-viewer attempts segfaulted
identically on old and new in this display environment, so they are not evidence either way.

Phase 2B first batch was limited to self-contained finished experiments. `d455_eval_common`
travels with its two consumers; scripts that depended on `ROOT` had their parent index
adjusted from 2 to 4 (or 3 to 5 dirnames). Because moving historical scripts executes
side-effecting top-level code, verification used py_compile, AST evaluation of the ROOT
expression, resource/import existence checks and `--help` (argparse exits before computation)
rather than running them. Ruff found pre-existing debt in 12 moved files; these were not
auto-fixed to avoid removing side-effect imports; violation signatures match HEAD exactly.
