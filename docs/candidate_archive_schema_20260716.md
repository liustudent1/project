# Candidate and Global Plan Archive Schema (v1)

## Purpose

This schema separates lightweight global planning data from large rollout arrays.
All artifacts use SI units, `wxyz` quaternions, explicit coordinate-frame names,
`control_dt`, `config_hash`, and `schema_version=1`.

## Candidate archive layout

```text
candidate_archive/
  archive_manifest.json
  global_surface_cells.npz
  candidate_index.csv
  candidate_graph.json
  candidates/
    <region_id>/
      <candidate_id>/
        manifest.json
        trajectory.npz
        thickness_delta.npz
        boundary_signature.npz
        metrics.json
        validation.json
```

`global_surface_cells.npz` is authoritative for the whole workpiece. Region-local
grids must store a `local_to_global_surface_cell_id` map. Local grid indices are
never treated as global identifiers.

## Candidate trajectory

`trajectory.npz` stores:

- `raw_action [N,6]`;
- `absolute_joint_target [N,5]`;
- `actual_joint_state [N,5]`;
- `tcp_pose_base [N,7]`, encoded as `xyz+wxyz`;
- `tcp_pose_region [N,7]`, encoded as `xyz+wxyz`;
- `spray_state [N]`;
- `timestamps [N]`.
- `distance_to_surface [N]`;
- `normal_error [N]`;
- `joint_limit_margin [N]`;
- `collision_state [N]`;
- `feasibility_state [N]`.

Normal and reverse candidates are independent rollouts. A reverse candidate may
reference `reverse_variant_of`, but cannot be constructed by reversing arrays.

## Candidate thickness

`thickness_delta.npz` stores both representations:

- sparse global contribution:
  `global_surface_cell_id`, `global_delta_thickness`;
- dense local representation:
  `local_dense_region_grid`, `local_to_global_surface_cell_id`.

The file may contain three explicitly prefixed layers:

- `original_rollout_*`;
- `offline_recomputed_*`;
- `isaac_replayed_*`.

Offline recomputation reads actual TCP, timestamps and spray state and invokes
the independent deposition kernel; it never reuses the saved original delta.

Every normal candidate owns an independent delta. Repair candidates additionally
require `baseline_plan_id` and `baseline_thickness_hash`; loading or applying a
repair candidate against another baseline must be rejected.

## Lightweight planning

`candidate_index.csv` contains identifiers, paths, costs, metrics, candidate kind,
direction and baseline binding only. It never contains trajectory or thickness
arrays.

`CandidateLoader.load_candidate_graph()` reads:

- `candidate_index.csv`;
- candidate `manifest.json`;
- `metrics.json`;
- `boundary_signature.npz`;
- `candidate_graph.json`.

It does not read `trajectory.npz` or `thickness_delta.npz`. Beam Search and other
global ordering solvers should use this method. Full arrays are loaded only for
selected candidates through `CandidateLoader.load_full()`.

## Global plan layout

```text
global_plan/
  selected_candidates.json
  transitions.npz
  final_trajectory.npz
  final_thickness.npz
  final_metrics.json
```

`selected_candidates.json` records the fixed Home node, Home joint position,
candidate order, solver and separated node/route/seam/Home costs.

`transitions.npz` contains Home-to-first, candidate-to-candidate and last-to-Home
segments. All transition spray states must be off.

`final_trajectory.npz` contains the concatenated trajectory plus block offsets,
block kinds and block identifiers. It starts and ends at fixed Home.

`final_thickness.npz` stores base thickness, predicted final thickness, stable
global cell IDs, surface table hash and final thickness hash.

## Replay levels

Current deterministic archive replay:

1. load `final_trajectory.npz`;
2. verify fixed Home start/end;
3. verify transition blocks have spray off;
4. verify candidate blocks match `selected_candidates.json`;
5. reapply each selected candidate's independent sparse delta;
6. compare against `final_thickness.npz`.

This validates archive composition and graph export exactly. It is not a physical
spray recomputation.

Isaac replay backend:

1. drive the robot from Home using `absolute_joint_target`;
2. use actual simulated joint/TCP state and archived spray command;
3. recompute deposition using the simulator spray model;
4. compare physical replay thickness with the archived predicted thickness;
5. report global, region, boundary and seam errors;
6. save `isaac_replayed_trajectory.npz`,
   `isaac_replayed_thickness.npz`, and `isaac_replay_metrics.json`.

## Robot export

`RobotExporter` writes CSV columns:

```text
time,move1,move2,move3,rotate1,rotate2,spray
```

It also repeats schema version, SI marker, base frame, quaternion convention,
control period and config hash in each row so the CSV remains self-describing.

## Commands

Run archive and planning tests:

```powershell
& "D:\miniconda\envs\env_isaaclab\python.exe" -m pytest tests\test_candidate_archives.py tests\test_planning_deterministic.py tests\test_region_autonomous_core.py tests\test_action_adapters.py -q
```

Validate an exported global plan:

```powershell
& "D:\miniconda\envs\env_isaaclab\python.exe" scripts\play_global_plan.py `
  --plan <global_plan_directory> `
  --robot_csv <output.csv>
```

Physical absolute-position replay:

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab `
  "D:\IsaacLab\isaaclab.bat" -p scripts\play_global_plan.py `
  --backend isaac `
  --plan <global_plan_directory> `
  --block <data/blocks relative block name>
```
