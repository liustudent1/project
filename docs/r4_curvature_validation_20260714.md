# R4 同工艺曲率验证（2026-07-14）

## 目标

保持 R3 H 的行数、速度、边界余量、转弯喷涂脉冲、沉积率和 cell-centered 评估不变，只把圆柱半径从 3.0 m 改为 4.0 m：

- R3 曲率：0.3333 1/m；
- R4 曲率：0.2500 1/m。

这用于判断冻结策略是否具备跨曲率迁移能力，不引入人工分区、边缘补喷或新 BC。必须先验证 R4 teacher 上限，再运行 policy。

## 1. Generate Course

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\generate_curved_surface_course.py --output curved_surfaces/cylinder_r4_low_rows13_turn_pulse75_v1 --radius 4.0 --rows 13 --margin_mode footprint --footprint_margin_clearance 0.001 --total_steps 2835 --target_spray_speed 0.4236 --line_profile uniform --entry_hold_steps 40 --turn_steps 14 --turn_spray_mode edge_pulse --terminal_off_steps 80 --turn_spray_fraction 0.75
```

## 2. Convert OBJ To USD

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p vision\convert_obj_to_usd.py --block curved_surfaces/cylinder_r4_low_rows13_turn_pulse75_v1 --headless
```

## 3. Pure Teacher Upper Bound

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows13_turn_pulse75_v1 --checkpoint "D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_pure_teacher.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_pure_teacher.csv --stage transfer_teacher --edge_decision_mode core
```

仅当 teacher 满足以下条件才运行 policy：

- painted >= 96.5%；
- global overpaint <= 0.6%；
- edge missed <= 15%；
- worst core edge missed <= 20%；
- edge/core overpaint <= 2%；
- 可视化无连续边缘厚涂带。

## 4. Frozen R3 Policy Transfer

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows13_turn_pulse75_v1 --checkpoint "D:\arm_project\logs\curve_cylinder_r3_ablation_H_sprayhead_bc_v1\model_bc_warmup.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_r3_frozen_policy.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_r3_frozen_policy.csv --stage transfer_policy --edge_decision_mode core
python scripts\summarize_replay_metrics.py --compare --csv logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_pure_teacher.csv logs\replay_metrics\r4_rows13_turn_pulse75_cellcenter_r3_frozen_policy.csv --stage auto --edge_decision_mode core
```

## Decision

- teacher 失败：先调整 R4 课程，不训练策略。
- teacher 通过、policy 与 teacher 的 painted 差距 <= 1 pp 且 edge missed 差距 <= 3 pp：判定冻结策略完成 R3 -> R4 迁移。
- teacher 通过但 policy 失败：只针对 R4 做最小 safe BC refresh，禁止修改已冻结 R3 checkpoint。
- R4 通过后，再进入真实多曲率零件与分区合并/接缝补喷验证。

## Teacher Result

R4 teacher 已通过上限门槛：

```text
painted=97.43%
global overpaint=0.10%
edge missed=10.32%
worst core missed=13.7%
edge overpaint peak=0.74%
edge core overpaint peak=0.85%
footprint_outside_on=0.00%
```

R4 与 R3 teacher 的 painted 和 edge missed 基本一致，说明 H 工艺对 0.2500-0.3333 1/m 曲率范围稳定。下一步直接执行第 4 节冻结 R3 policy transfer；不要在 R4 teacher 后运行 BC。

## Frozen Policy Transfer Result

R3 frozen spray-head BC policy 在 R4 上零训练迁移通过：

```text
teacher -> policy
painted: 97.43% -> 96.74%       gap=0.69 pp
edge missed: 10.32% -> 13.10%   gap=2.78 pp
worst core missed: 13.7% -> 17.9%
global overpaint: 0.10% -> 0.15%
edge/core overpaint: 0.74/0.85% -> 0.00/0.00%
footprint_outside_on: 0.00% -> 0.00%
```

该结果满足预设迁移门槛（painted gap <= 1 pp、edge missed gap <= 3 pp、worst core <= 20%、真实边缘过喷 <= 2%）。截图无连续厚涂带。R3 -> R4 零训练迁移成功，不运行 R4 BC 或 PPO。

冻结策略仍为：

```text
logs/curve_cylinder_r3_ablation_H_sprayhead_bc_v1/model_bc_warmup.pt
```

下一研究阶段进入具有真实曲率变化的复合表面。只有曲率变化超过分区阈值时才建立区域与接缝，不再把单一曲率完整板人为拆成两块。

该阶段已在 `docs/r3_r4_continuous_transition_validation_20260715.md` 启动。候选是一块位置和切向连续、局部半径由 R3 变为 R4 的真实复合曲面；R4 不再追加 BC/PPO。
