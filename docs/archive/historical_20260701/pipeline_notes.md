# Painting Pipeline Notes

## Surface Metadata

Dynamic `block_info.json` should expose these canonical fields:

- `surface_center`: reference point on the current local spray surface.
- `surface_outward_normal`: geometric outward normal estimated from local point
  normals when available.
- `surface_normal`: desired spray direction toward the surface. It is the
  opposite of `surface_outward_normal` for point-cloud blocks. It may point
  along any world/local direction after block placement; it is not assumed to be
  `+Y`.
- `tangent_u`, `tangent_v`: local 2D surface axes for observations and paint grids.
- `extent_u`, `extent_v`: local surface size used by the current plane paint model.
- `surface_mode`: currently `plane`; later can become `point_cells` or `mesh_cells`.
- `surface_normal_source` and `surface_normal_semantics`: optional explanatory
  fields for debugging how the normal was generated.

Legacy fields such as `board_x`, `board_y`, `board_w`, and `board_h` are still kept for compatibility, but new code should use `envs.surface_metadata`.

The reward and observation code treats `surface_normal` as the target spray
direction for the physical nozzle local `+X` axis. Therefore a point-cloud
surface whose geometric outward normal is near `+Z` should normally produce a
spray direction near `-Z`: the policy should learn to rotate the tool downward
if the joint limits and initial pose allow it.

## Kinematic Convention

The project uses a single analytical gantry model in `envs.gantry_kinematics`:

- `Link_5`/RayCaster is frame 6.
- the physical nozzle mouth is frame 8.
- frame 6 to frame 8 offset is rotated by the wrist pose before computing TCP.
- nozzle forward is local `+X`.
- Isaac/USD positive prismatic joint values currently move TCP along `-Y`,
  `-X`, and `-Z` for `move1`, `move2`, and `move3`.

Training rewards, observations, collision checks, diagnostics, expert
generation, and CSV export should all use this same model. Do not add a second
IK convention around `Link_5` unless it is explicitly being calibrated.

## Training Commands

Static quick test:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --max_iterations 10 --headless
```

Dynamic block quick test:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block test_part/sub_00_flat --max_iterations 10 --headless
```

First dynamic smoke training run:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block test_part/sub_00_flat --num_envs 32 --max_iterations 1 --headless
```

Run training from the activated `env_isaaclab` conda environment so RSL-RL
dependencies such as `tensordict` are available.

Convert a dynamic block OBJ to USD:

```powershell
D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py --block test_part/sub_00_flat --headless
```

Generate per-block nozzle waypoints and an RSI expert joint trajectory:

```powershell
python scripts\generate_block_waypoints.py --block test_part/sub_00_flat --total_steps 300
```

Smoke-test the dynamic block without PPO:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py --block test_part/sub_00_flat --num_envs 2 --steps 10 --headless
```

Run this smoke test before long training whenever a new point-cloud block is
generated. It checks the dynamic USD, surface metadata, waypoint tensor, expert
trajectory tensor, observations, and rewards without starting RSL-RL.

Resume latest checkpoint:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --train_mode latest --headless
```

Reduce parallel environments when GPU memory is tight:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --num_envs 1024 --max_iterations 10 --headless
```

## Play / Visualization

`scripts/play.py` is the only place where paint debug visualization is enabled.
Training does not draw spray footprints.

Static play:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py
```

Dynamic block play:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block test_part/sub_00_flat
```

Useful options:

- `--checkpoint <path>`: load a specific `model_*.pt`.
- `--log_dir <path>`: search a specific training directory.
- `--no_paint_vis`: disable debug spray drawing.
- `--paint_vis_interval 2`: draw every N simulation steps.

## Final CSV Export

Preferred global trajectory fields:

- `target_pos`: target nozzle or surface position.
- `target_normal`: desired spray direction.
- `spray_on`: optional spray switch.
- `joint_positions`: optional direct `[move1, move2, move3, rotate1, rotate2]`.
- `dt`: optional time step.

Export:

```powershell
python scripts\export_final_trajectory.py --part_name test_part --positions_are surface
```

The export script performs limit checks. If it warns about joint limits, do not use the CSV on hardware until the gantry kinematic offsets/signs are calibrated.

## Kinematic Calibration

Run in the activated Isaac Lab environment:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\diagnose_kinematics.py
```

This compares Isaac-reported nozzle pose with the analytical model in `envs.gantry_kinematics`.

Coordinate and surface diagnostic:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\diagnose_coordinates.py --headless --num_steps 1
D:\IsaacLab\isaaclab.bat -p scripts\diagnose_coordinates.py --block test_part/sub_00_flat --headless --num_steps 1
```

## Expert Trajectory Generation

`scripts/generate_expert_via_ik.py` is kept as a compatibility filename, but it
no longer uses Differential IK or `Link_5` as TCP. It reads waypoint tensors and
converts them through `envs.gantry_kinematics.surface_targets_to_joints()`.

Example:

```powershell
python scripts\generate_expert_via_ik.py --input data\optimized_aco_waypoints.pt --output data\expert_trajectory.pt --positions_are nozzle
```
