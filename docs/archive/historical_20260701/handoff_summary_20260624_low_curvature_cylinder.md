# Low-Curvature Cylinder Handoff - 2026-06-24

## Protected flat baseline

Final flat policy:

```text
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt
SHA256: 37d5ad50f0af005af4ee9dbeb5fa58f175cc3455676c3433e4c7171e0a064ce3
```

Protected copy:

```text
D:\代码备份\arm_project_20260624_flat_baseline\model_1511_flat_final.pt
```

The matching `optimized_aco_waypoints.pt` and `expert_trajectory.pt` are stored
in the same backup directory. Do not use that directory as a training output.

## First curved course

Block:

```text
curved_surfaces/cylinder_r4_low
```

Geometry and process setup:

```text
surface mode: cylinder
radius: 4.0 m
principal curvature: 0.25 1/m
surface extents: 1.8 m axial x 1.4 m arc length
baseline normal tilt: 12 deg
normal tilt range: 1.97-22.03 deg
standoff: 0.35 m
rows: 14
trajectory: 3000 steps
spray-on: 2698 steps
mean planned spray speed: 0.415 m/s
```

The baseline tilt avoids the vertical-yaw singularity of the current 5-DOF
wrist. High-curvature and singular configurations remain a later reachability
study, not part of this first transfer course.

## Implementation

- `surface_metadata.py` now evaluates plane and cylindrical surfaces through a
  common `(u, v)` interface.
- Distance, ray intersection, local normal, tangent frame, curvature, boundary
  distance, heatmap placement, spray cone, safety checks and rewards use the
  same surface geometry.
- Optional `surface_geometry` observation adds 9 values: local normal,
  principal curvatures, future normal change per metre, boundary distance,
  target speed and region code.
- `--expand_observation_resume` copies the old 87-D actor/critic input weights
  into the new 96-D network and initializes the 9 new columns to zero.
- Spray Metrics now reports instantaneous TCP speed and local curvature.

## Validation completed

Expert trajectory diagnosis:

```text
spray-on angle max: 0.0000 deg
spray-on standoff: 0.3500 m
nozzle tracking error max: 0.0000 m
ray hit error max: 0.0000 m
spray footprint outside: 0.00%
joint-limit violations: none
```

Isaac Lab dynamic-block smoke test passed. The expanded policy observation is
`96` dimensions. The actor and critic first layers in the expansion smoke
checkpoint are both `(256, 96)`.

## Regeneration and diagnosis

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\generate_curved_surface_course.py --output curved_surfaces/cylinder_r4_low --radius 4.0 --extent_u 1.8 --extent_v 1.4 --apex_z 0.09 --center_tilt_deg 12 --rows 14 --margin 0.10 --standoff 0.35 --total_steps 3000 --entry_hold_steps 40 --turn_steps 14 --terminal_off_steps 80
```

```powershell
D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py --block curved_surfaces/cylinder_r4_low
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\diagnose_expert_trajectory.py --block curved_surfaces/cylinder_r4_low
```

## Stage-1 curved training

Run from an activated `env_isaaclab` terminal. This is a new output directory;
the protected flat checkpoint is read-only input.

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low --num_envs 8192 --max_iterations 40 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_stage1_v1 --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 6 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --paint_deposit_rate 0.058 --good_alignment_deg 2.0 --min_effective_alignment_deg 8.0 --spray_alignment_weight 1200 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 5e-6 --entropy_coef 0.0 --desired_kl 0.0008 --clip_param 0.04 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.015 --min_action_noise_std 0.003 --freeze_action_noise_std --reset_optimizer_state --headless
```

Expected final iteration is approximately `model_1550.pt`; use the actual last
checkpoint produced by the run.

## Stage-1 result and warm-start correction

The first curved transfer run reached `model_1550.pt`, but it should not be used
as the next resume point:

```text
Episode_Termination/invalid_spray: 1.0000
Mean episode length: 1494.90 / 3000
Painted: about 27%
Angle to normal during replay: about 4.8 deg
TCP speed during replay: about 0.04 m/s vs planned about 0.42 m/s
```

This means the policy was terminated before it could experience and learn the
second half of the curved course. The replay also showed a slow local spray
strip rather than a complete raster sweep.

The next correction is a curve warm-start phase:

- keep the protected flat checkpoint as the resume source;
- keep geometry observation enabled and expand the old 87-D checkpoint to 96-D;
- disable only the hard `invalid_spray` termination during warm-start, while
  keeping invalid spray penalties and metrics active;
- increase phase stall tolerance so the target phase does not run away from the
  robot during the first curve adaptation;
- enable the TCP speed tracking reward to discourage slow local over-deposition.

Warm-start command:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low --num_envs 8192 --max_iterations 50 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_warmstart_v2 --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 30 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --disable_invalid_spray_termination --tcp_speed_weight 350 --paint_deposit_rate 0.058 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 3e-6 --entropy_coef 0.0 --desired_kl 0.0006 --clip_param 0.03 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.01 --min_action_noise_std 0.003 --freeze_action_noise_std --reset_optimizer_state --headless
```

Warm-start replay:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low --checkpoint D:\arm_project\logs\curve_cylinder_r4_warmstart_v2\model_1560.pt --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 30 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --tcp_speed_weight 350 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

Use the actual last checkpoint if the iteration number differs from
`model_1560.pt`. After the policy can complete the whole curve, re-enable the
hard termination for a short safety fine-tune.

## Warm-start v2 result and teacher-forced correction

The warm-start run reached about `model_1560.pt` and completed the 3000-step
episode, but replay still showed a bad local optimum:

```text
Mean episode length: 3000 / 3000
Episode_Termination/time_out: 1.0000
Episode_Reward/invalid_spray: 0.0000
Replay trajectory phase: about 785 / 2999
Replay TCP speed: about 0.009 m/s
Painted: about 26%
Overpaint: about 7.5%
Angle to normal: about 3.2 deg
```

This means disabling hard termination fixed the early cutoff, but did not teach
the policy to execute the curve raster. The policy learned to keep spraying in
a locally valid strip at nearly zero speed. The next step is not more reward
tuning; it is a teacher-forced residual learning phase:

- `--expert_action_blend` mixes the expert relative action into the actually
  executed action, so the robot experiences the full curved trajectory;
- `env.policy_actions` remains the raw policy output, so
  `reward_expert_action_imitation` still trains the network toward the expert
  action rather than hiding the error;
- the blend is a curriculum aid only and must be reduced to zero before final
  evaluation.

Teacher-forced curve pass:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low --num_envs 8192 --max_iterations 25 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_teacher_v1 --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 8 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --disable_invalid_spray_termination --expert_action_blend 0.75 --expert_action_weight 5000 --tcp_speed_weight 450 --paint_deposit_rate 0.058 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 3e-6 --entropy_coef 0.0 --desired_kl 0.0006 --clip_param 0.03 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.008 --min_action_noise_std 0.003 --freeze_action_noise_std --reset_optimizer_state --headless
```

Teacher-assisted replay should be used only to verify the expert course and
paint model are reachable:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low --checkpoint D:\arm_project\logs\curve_cylinder_r4_teacher_v1\model_1535.pt --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 8 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_blend 0.75 --expert_action_weight 5000 --tcp_speed_weight 450 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

Policy-only replay of the same checkpoint is the real test:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low --checkpoint D:\arm_project\logs\curve_cylinder_r4_teacher_v1\model_1535.pt --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 8 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_weight 5000 --tcp_speed_weight 450 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

If the policy-only replay still stalls, continue from the teacher checkpoint
with a lower blend, for example `--expert_action_blend 0.35`, then finally run
one short pass with no blend.

## Curved expert course v2: reduce overlap before RL

The teacher-assisted replay of `curve_cylinder_r4_teacher_v1` completed the
trajectory, but the expert itself was not acceptable:

```text
Trajectory phase: 2999 / 2999
Angle to normal: about 0.27 deg
Standoff: about 0.348 m
Painted: about 86%
Overpaint: about 36%
Mean film: about 0.98
P90/P10: about 2.13
```

This shows the original 14-row cylindrical expert was too dense for the current
spray model. The row spacing was about `0.092 m` while the spray radius at
`0.35 m` standoff and `12 deg` half-angle is about `0.074 m`, creating excessive
overlap. The correct next step is to fix the expert course before training.

`scripts/generate_curved_surface_course.py` now supports
`--target_spray_speed`, which derives the trajectory length from the requested
spray-on speed instead of stretching fewer rows over the old episode length.

New course:

```text
curved_surfaces/cylinder_r4_low_rows10_v1
rows: 10
steps: 2146
spray-on steps: 1900
target spray speed: about 0.421 m/s
row spacing: about 0.133 m
```

Current pure-teacher replay on this course is better than the 14-row course but
still not final:

```text
Trajectory phase: about 2072 / 2145
Angle to normal: 0.00 deg
Standoff: about 0.350 m
TCP speed during spray: about 0.423 m/s
Painted: about 86%
Overpaint: about 0.6-0.7%
Mean film: about 0.75
Max film: about 1.48
Painted CV: about 0.22-0.23
P90/P10: about 1.64-1.80
Median band: about 75%
Edge missed: about 55%
```

Interpretation:

- The course is now geometrically and kinematically sane.
- Overpaint is mostly controlled, but film uniformity is not yet good enough.
- The major remaining defects are edge coverage and row-to-row thickness
  variation, not spray angle or standoff.
- Do not treat this as a final curved-surface policy target. It is a usable
  course for validating curve execution and for comparing row count/deposit
  tradeoffs.

Recommended pure-teacher comparisons before PPO:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --checkpoint D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 4 --speed_compensated_deposit --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.052 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

If edge missed remains high, regenerate 11 rows and reduce flow:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\generate_curved_surface_course.py --output curved_surfaces/cylinder_r4_low_rows11_v1 --radius 4.0 --extent_u 1.8 --extent_v 1.4 --apex_z 0.09 --center_tilt_deg 12 --rows 11 --margin 0.10 --standoff 0.35 --target_spray_speed 0.42 --entry_hold_steps 40 --turn_steps 14 --terminal_off_steps 80
```

```powershell
D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py --block curved_surfaces/cylinder_r4_low_rows11_v1
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows11_v1 --checkpoint D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --episode_length_s 47.0 --enable_phase_tracking --phase_max_stall_steps 4 --speed_compensated_deposit --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.048 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

Replay slowdown note:

The visible slowdown late in replay is mainly a visualization load issue. As the
paint grid fills, heatmap debug points increase and are redrawn repeatedly; the
metrics UI also computes film statistics on the accumulated grid. `play.py` now
applies `--paint_vis_max_points` to heatmap points as well. For inspection, use
`--paint_vis_interval 2`, `--paint_heatmap_interval 12` and
`--paint_vis_max_points 1800`. For timing-sensitive checks, use
`--no_paint_vis --no_spray_metrics`.

Irregular-part planning note:

Rectangular and regular cylindrical patches are only curriculum primitives. The
next geometry dataset must include clipped and non-parallel boundaries before
claiming planning generality:

- trapezoid and parallelogram flat patches;
- L-shaped / notched patches;
- rectangular and circular holes;
- circular cylinder patches with trimmed boundaries;
- stitched neighboring patches where overspray into the next patch is
  forbidden;
- low-reachability trimmed areas where IK must reject or split the region
  before RL execution.

The planner should treat these as boundary-aware subregions: body raster first,
then local boundary compensation, instead of one uniform rectangular snake pass.

Regenerate and convert:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\generate_curved_surface_course.py --output curved_surfaces/cylinder_r4_low_rows10_v1 --radius 4.0 --extent_u 1.8 --extent_v 1.4 --apex_z 0.09 --center_tilt_deg 12 --rows 10 --margin 0.10 --standoff 0.35 --target_spray_speed 0.42 --entry_hold_steps 40 --turn_steps 14 --terminal_off_steps 80
```

```powershell
D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py --block curved_surfaces/cylinder_r4_low_rows10_v1
```

Diagnosis result:

```text
expert angle spray-on max: 0.0000 deg
standoff spray-on: 0.3500 m
nozzle tracking error max: 0.0000 m
ray hit error max: 0.0000 m
spray center outside panel: 0.00%
footprint any outside panel: 0.00%
footprint sample outside mean: 0.00%
```

Before any PPO training, run a pure-teacher replay using the old flat checkpoint
only as a policy shell. The important flag is `--expert_action_blend 1.0`.

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --checkpoint D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 4 --speed_compensated_deposit --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

If pure-teacher replay still overpaints heavily, do not train. First compare
`--paint_deposit_rate 0.045` and 9/10/11 rows. If pure-teacher replay is
acceptable, train with teacher blend:

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --num_envs 8192 --max_iterations 35 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_rows10_teacher_v1 --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 6 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --disable_invalid_spray_termination --expert_action_blend 0.75 --expert_action_weight 5000 --tcp_speed_weight 450 --paint_deposit_rate 0.058 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 3e-6 --entropy_coef 0.0 --desired_kl 0.0006 --clip_param 0.03 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.008 --min_action_noise_std 0.003 --freeze_action_noise_std --reset_optimizer_state --headless
```

## Curved replay

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low --checkpoint D:\arm_project\logs\curve_cylinder_r4_stage1_v1\model_1550.pt --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 6 --speed_compensated_deposit --enable_surface_geometry_obs --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

## Flat regression replay

The geometry observation flag must remain enabled because the curved checkpoint
has a 96-D input layer.

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\curve_cylinder_r4_stage1_v1\model_1550.pt --episode_length_s 60.0 --enable_phase_tracking --phase_max_stall_steps 6 --speed_compensated_deposit --enable_surface_geometry_obs --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

Initial acceptance targets:

```text
curve: collision=0, invalid_spray=0, footprint outside <= 0.5%
curve: angle P90 <= 3 deg, standoff error P90 <= 0.03 m
curve: spray-on TCP speed remains close to the planned 0.415 m/s
flat regression: footprint outside remains 0%, angle remains near 1 deg
flat regression: painted coverage decreases by no more than 3 percentage points
```
