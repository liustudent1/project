# Region Autonomous Implementation Baseline (2026-07-16)

## Scope and status

This baseline keeps the existing `expert_tracking` environment unchanged. It adds:

- deterministic offline region/candidate planning;
- independent route and seam graphs;
- global thickness replay and residual repair task extraction;
- a six-dimensional autonomous action contract;
- JointDelta and LocalTaskDelta adapters;
- a CPU smoke environment and MLP policy for contract validation.

The CPU smoke environment is not an Isaac physics replacement. The manager-based
Isaac bridge now uses the same contracts, updates film before rewards, records
actual rollout state per `env_id`, and archives original/offline thickness layers.

## New implementation files

Planning:

- `planning/region_schema.py`
- `planning/region_graph.py`
- `planning/trajectory_candidate.py`
- `planning/boundary_signature.py`
- `planning/candidate_graph.py`
- `planning/thickness_replay.py`
- `planning/residual_repair_task.py`
- `planning/global_greedy_planner.py`
- `planning/global_beam_planner.py`
- `planning/global_milp_reference.py`
- `planning/synthetic_fixtures.py`
- `planning/graph_dataset.py`

Autonomous mode:

- `envs/region_autonomous/specs.py`
- `envs/region_autonomous/first_task.py`
- `envs/region_autonomous/paint_state.py`
- `envs/region_autonomous/observations.py`
- `envs/region_autonomous/rewards.py`
- `envs/region_autonomous/terminations.py`
- `envs/region_autonomous/action_adapter.py`
- `envs/region_autonomous/mlp_policy.py`
- `envs/region_autonomous/smoke_env.py`
- `scripts/smoke_region_autonomous.py`
- `envs/region_autonomous/isaac_actions.py`
- `envs/region_autonomous/isaac_paint_state.py`
- `envs/region_autonomous/isaac_rollout.py`
- `envs/region_autonomous/isaac_env.py`
- `envs/region_autonomous/isaac_global_replay.py`
- `scripts/smoke_region_autonomous_isaac.py`

Tests:

- `tests/test_planning_deterministic.py`
- `tests/test_region_autonomous_core.py`
- `tests/test_action_adapters.py`

## Minimal observation

The observation contains no expert waypoint, phase, action hint, look-ahead expert path, or spray plan.

Grid tensor, shape `6 x 16 x 16`:

1. target mask;
2. forbidden mask;
3. normalized current film;
4. normalized underpaint deficit;
5. normalized boundary distance;
6. reachability mask.

Robot/process vector, shape `38`:

- normalized five-joint position: 5;
- local TCP `(u, v, standoff)`: 3;
- orientation error: 2;
- conditioned scan direction: 2;
- two allowed exit descriptors: 10;
- two exit-valid flags: 2;
- normalized target/min/max film: 3;
- remaining episode fraction: 1;
- previous six-dimensional action: 6;
- spray state: 1;
- coverage/underpaint/overpaint statistics: 3.

## Minimal reward

The film state update is performed first by `apply_thickness_delta`. Reward reads the returned transition and does not mutate film state.

Default step reward:

```text
8.0 * normalized deficit reduction
+ 1.0 * normalized useful deposit
- 12.0 * normalized new overpaint
- 30.0 * forbidden deposit
- 0.002 * mean(action^2)
- 0.004 * mean((action - previous_action)^2)
- 2.0 * invalid action
+ 0.2 * exit progress, only after coating qualification
+ 25.0 * success
- 0.001 * time
```

There is no path tracking, phase tracking, expert imitation, scan-line index, or expert spray trigger reward.

## First training task

Fixed rectangular region on the built-in board:

- center: `(1.500, 1.975, 1.240) m`;
- normal: `+Y`;
- local `u`: `+X`;
- local `v`: `-Z`;
- half extents: `u=0.900 m`, `v=0.700 m`;
- standoff: `0.350 m`;
- conditioned scan direction: local `+u`.

Safe entry surface point:

- `(0.675, 1.975, 0.940) m`;
- nozzle point `(0.675, 1.625, 0.940) m`;
- joint candidate approximately `[-0.0940, 0.2869, 0.6535, -1.5708, 0.0000]`.

Allowed exit surface points:

- left: `(0.675, 1.975, 1.440) m`;
- right: `(2.325, 1.975, 1.440) m`.

Approximate joint candidates:

- left exit: `[-0.0940, 0.2869, 0.1535, -1.5708, 0.0000]`;
- right exit: `[-0.0940, -1.3632, 0.1535, -1.5708, 0.0000]`.

Film thresholds are fixed at `target=1.0`, `h_min=0.8`, `h_max=1.25`.
Success requires all conditions simultaneously:

- core coverage at or above configured threshold;
- core underpaint at or below configured threshold;
- overpaint and forbidden deposition below limits;
- spray gun off;
- TCP within `0.04 m` of either allowed exit.

Failure termination includes collision, joint limit violation, repeated IK failure, and timeout. No active finish action is present.

## Timing baseline

Current project control timing is:

- simulation step: `0.01 s`;
- decimation: `2`;
- policy/control frequency: `50 Hz`.

Observed expert course lengths:

- stable flat baseline: `1800` control steps, exactly `36.0 s`;
- current R3/R4 rows13 courses: about `2822-2823` control steps, about `56.4 s`.

The first autonomous task uses `2400` steps (`48.0 s`) as a conservative smoke-training cap. Increase only after progress and timeout distributions are measured.

## Action adapters and IK smoke checks

`JointDeltaAdapter` maps five normalized motion channels to bounded joint increments and keeps the sixth channel as spray command. It reports limit clipping as invalid instead of hiding it.

`LocalTaskDeltaAdapter` maps `(du, dv, dd, alpha, beta, spray)` into a local TCP target and normal, then calls an injected IK solver. Required checks are:

- zero local delta reproduces the seed pose;
- small `u/v/d` deltas remain on the continuous IK branch;
- interpolated joint path remains inside limits;
- joint velocity/acceleration/jerk checks pass after time parameterization;
- TCP clearance and full-link collision checks pass in Isaac;
- failed or discontinuous IK returns an invalid action without moving the robot.

## Fixed Home candidate

The first Home candidate remains joint zero:

```text
[0.0, 0.0, 0.0, 0.0, 0.0]
```

The analytical nozzle TCP is approximately `(1.1293, 1.5674, 1.5935) m`. Its distance to the fixed board plane at `y=1.975 m` is approximately `0.4076 m`, with spray off.

The current automated test samples the straight joint interpolation from Home to entry, verifies joint limits, and verifies TCP plane clearance above `0.20 m`. This is only a kinematic precheck. Final approval still requires Isaac full-link collision/contact validation for Home, Home-to-entry, both exit-to-Home paths, and emergency stop states.

## Deterministic planning rules

- `route_edges` contain kinematic/time/safety transfer cost and always have spray off.
- `seam_edges` contain only adjacent-candidate film compatibility cost.
- Home start and Home end are fixed and spray off.
- reverse candidates must use a distinct independent rollout; array reversal is rejected.
- ordinary region transfer never creates a seam pass.
- residual repair tasks come only from global film replay connected components.
- repair insertion uses minimum added route cost and both repair connections are spray off.

## Validation commands

```powershell
& "D:\miniconda\envs\env_isaaclab\python.exe" -m pytest tests\test_planning_deterministic.py tests\test_region_autonomous_core.py tests\test_action_adapters.py -q
& "D:\miniconda\envs\env_isaaclab\python.exe" scripts\smoke_region_autonomous.py --steps 32
```

The autonomous scene intentionally disables the legacy RayCaster. Actual TCP is
computed from Isaac's actual five-joint state with the calibrated gantry forward
kinematics. The expert environment retains its original RayCaster and behavior.
