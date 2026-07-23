# Isaac Sim 6.0.1 migration state (2026-07-23)

## Source of truth

- Active project root: `D:\arm_project_isaac601_migration`
- Preserved original project: `D:\arm_project` (read-only; do not import at runtime)
- Isaac Sim: `D:\isaacsim_6_0_1`
- Isaac Lab: `D:\IsaacLab_3_0_beta2_patch1`
- Git branch: `migration/isaac601-m5p`
- History base: `169ce43501ec2a04c01cdaf271772cafe427ce2b`

Run project commands through `D:\IsaacLab_3_0_beta2_patch1\isaaclab.bat -p`.
Each child process must clear `PYTHONPATH`, `PYTHONHOME`, old Conda variables,
and any old `ISAACSIM_PATH` value without changing system-wide environment
variables.

## Verified gates

- Isaac Sim 6.0.1 empty application: passed on RTX 5060 Ti / `sm_120`.
- Isaac Lab 3.0 local rigid body and local gantry articulation: passed.
- Gates M0-M3: passed, including the 2054-dimensional no-spray observation.
- Gates M4.4-M4.5: passed with a single canonical spray TCP contract.
- Gate M5P: passed: 125 files compiled, 89 tests passed, 10-step and
  50-step no-spray regressions passed, and the ten-pose TCP regression passed.

Training, deterministic spray-on paths, candidate physical replay, actuator
tuning, and RSL-RL `train`/`play` migration have not been authorized or run.

## Frozen runtime contracts

Canonical spray TCP:

- Schema: `spray_tcp_link5_A_v1`
- SHA-256 contract hash:
  `9b218a97583ba3522c122662043d83e95660860891298e6963734fac244f9e38`
- `T_Link5_spray_tcp.translation = (0.0655, 0.1019, 0.0)` m
- Rotation: identity
- Spray axis: local `+X`
- Status: simulation canonical; physical confirmation pending

Canonical deposition model:

- Schema: `hard_cone_uniform_v1`
- SHA-256 contract hash:
  `8a4cda10cd19c9493ebcfc266d4cb7356d97b620408cc99e4d394c497c77ede5`
- Implementation: canonical Torch float32 step kernel
- Accumulation: sequential per-step clamp, maximum thickness `2.0`

The legacy RayCaster sensor frame is separate and must never be used as the
physical spray TCP.

## Required local data and assets

- Robot USD: `source/arm_project/arm_project/robots/moxing2/PRO.usd`
- Isaac-compatible region fixture:
  `planning_data/parts/plane_fixture_001`
- Schema-only 4x4 fixture:
  `planning_data/parts/plane_fixture_001_schema_small`

The two mesh files and `PRO.usd` are intentionally tracked with Git LFS. The
formal 40x40 fixture contains 1600 surface cells. The schema-only fixture is not
Isaac compatible and must not be selected for smoke tests.

## Current verification commands

Pure tests and Isaac diagnostics must be run from the active project root. The
canonical evidence from Gate M5P is retained under `logs/gate_m5p_20260723/` as
a local, ignored artifact. Logs are evidence, not source files, and are not part
of commits.

Before any future spray-on work, re-check the clean Git state, project-root
resolution, TCP/deposition contract hashes, and no-spray regression.
