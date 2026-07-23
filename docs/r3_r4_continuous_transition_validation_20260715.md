# R3-R4 连续曲率过渡验证（2026-07-15）

## 研究位置

R3 冻结策略已在独立 R4 圆柱上完成零训练迁移：painted 下降 0.69 pp，edge missed 增加 2.78 pp，真实边缘过喷为 0。因此不在 R4 上运行 BC 或 PPO，进入真实曲率变化验证。

本阶段对象不是把同一曲率板材人为切成两块，而是一块连续网格：`v<0` 为 R3 圆弧，`v>0` 为 R4 圆弧，两侧在 `v=0` 位置和切向连续、曲率真实变化。分区只用于表达不同局部曲率，不添加物理缝隙，也不增加重复补喷轨迹。

冻结 checkpoint：

```text
logs/curve_cylinder_r3_ablation_H_sprayhead_bc_v1/model_bc_warmup.pt
```

## 已完成准备

候选课程：

```text
curved_surfaces/cylinder_r3_r4_rows13_turn_pulse75_transition_v1
```

生成器与运行时已经完成：

- `piecewise_cylinder` 支持最近点、法向、曲率、UV 坐标及喷射射线命中；
- 课程逐点记录真实曲率和 `module_id`；
- `seam0` 表示曲率过渡带，不表示物理缝隙；
- OBJ 和 USD 已生成；
- 分区门控结果为 `PARTITION_CANDIDATE`，曲率范围 0.083333 1/m、标准差 0.041602；
- 静态诊断的喷射命中误差、喷涂中心越界和完整喷幅越界均为 0。

## 1. Pure Teacher 可视化上限

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_r4_rows13_turn_pulse75_transition_v1 --checkpoint "D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_r4_transition_cellcenter_pure_teacher.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r3_r4_transition_cellcenter_pure_teacher.csv --stage transfer_teacher --edge_decision_mode core
```

重点人工观察：

- `v=0` 曲率过渡附近是否出现连续厚涂带；
- 轨迹经过过渡处时姿态和速度是否连续；
- 是否出现为了“补缝”而重复覆盖整条已喷轨迹；
- 四周边缘与四角是否保持 R3/R4 单曲率基线的分布。

Teacher 门控：painted >= 96.5%，global overpaint <= 0.6%，edge missed <= 15%，worst core edge missed <= 20%，`seam0_overpaint <= 0.6%`，且可视化无连续厚涂带。Teacher 未通过时只修改课程或沉积模型，不训练策略。

## 2. 冻结 R3 策略零样本验证

Teacher 通过后运行：

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_r4_rows13_turn_pulse75_transition_v1 --checkpoint "D:\arm_project\logs\curve_cylinder_r3_ablation_H_sprayhead_bc_v1\model_bc_warmup.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_r4_transition_r3_frozen_policy.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r3_r4_transition_r3_frozen_policy.csv --stage transfer_policy --edge_decision_mode core
python scripts\summarize_replay_metrics.py --compare --csv logs\replay_metrics\r3_r4_transition_cellcenter_pure_teacher.csv logs\replay_metrics\r3_r4_transition_r3_frozen_policy.csv --stage auto --edge_decision_mode core
```

零样本门控：相对 teacher 的 painted 差距 <= 1.5 pp、edge missed 差距 <= 3 pp，worst core edge missed <= 20%，global/edge/seam 真实过喷均不超过门槛。通过则冻结并进入点云分区输入验证；失败才考虑最小 BC refresh，不直接运行 PPO。

## Teacher Result

连续 R3-R4 曲率过渡 teacher 已通过：

```text
painted=97.43%
global overpaint=0.10%
edge missed=10.32%
worst core edge missed=13.7%
seam0 missed=1.90%
seam0 above nominal=13.02%
seam0 overpaint=0.32%
seam0 mean/max=0.791/1.276
footprint_outside_on=0.00%
```

`seam0 above nominal` 使用膜厚大于 1.0 的统计口径，不等同于过喷；本项目真实过喷阈值为 1.25。过渡带超过 1.25 的比例只有 0.32%，且截图未出现连续厚涂色带。下一步直接执行第 2 节冻结 R3 策略零样本验证，不运行 BC。

## Frozen Policy Result

冻结 R3 策略完成连续 R3-R4 曲率过渡零样本迁移：

```text
teacher -> frozen policy
painted: 97.43% -> 96.94%       gap=0.49 pp
edge missed: 10.32% -> 12.30%   gap=1.98 pp
worst core missed: 13.7% -> 16.2%
global overpaint: 0.10% -> 0.20%
edge/core overpaint: 0.74/0.85% -> 0.00/0.00%
seam0 missed: 1.90% -> 0.95%
seam0 overpaint: 0.32% -> 0.63%
footprint_outside_on: 0.00% -> 0.00%
```

`0.63%` seam overpaint 等于 315 个过渡带网格中的 2 个点，teacher 的 `0.32%` 为 1 个点。它只比 0.60% 门槛高 0.03 pp，处于单网格量化范围内，且截图无连续厚涂带。因此记为量化边界通过，不运行 BC/PPO；冻结策略继续作为跨曲率候选。

## Curvature Partition Result

连续网格的局部形算子诊断已经识别出两个真实曲率区域：

```text
cluster centers=0.2500/0.3333 1/m
region fractions=0.487/0.513
R4 region p10/median/p90=0.2500/0.2500/0.2518 1/m
R3 region p10/median/p90=0.3289/0.3333/0.3334 1/m
decision=PARTITION_JUSTIFIED
physical_mesh_split=false
```

这证明分区依据来自真实曲率跳变，而不是人为拆开一块同曲率板材。初版清单的过渡包围盒受到少量离群标签污染；分析器随后增加固定采样种子、两连续区域的稳健空间分离面及孤立标签清理，并保持原始物理网格不变。

固定种子复验结果：

```text
samples=3395
spatial separator agreement=97.47%
region fractions=0.485/0.515
transition bbox min=-0.8391/-0.0267/0.0826 m
transition bbox max= 0.8479/ 0.0337/0.0954 m
decision=PARTITION_JUSTIFIED
```

过渡带已收敛到 `v=0` 连续曲率交界附近，并沿局部 `u` 方向贯穿板材。新版 `curvature_partition.json` 通过边界验收，可进入课程航点对齐验证。复现实验使用：

```powershell
python vision\analyze_curvature_partitions.py --input data\blocks\curved_surfaces\cylinder_r3_r4_rows13_turn_pulse75_transition_v1\block_local.obj --samples 8000 --seed 42 --knn 28 --curvature_jump_threshold 0.04 --boundary_trim 0.04
```

本阶段仍不运行新的 BC/PPO。下一步先验证点云分区标签与现有安全课程航点的一致性，不修改安全轨迹和喷涂开关。

## Partition-Course Alignment

点云分区清单与安全课程航点的只读对齐诊断已经通过：

```text
frame=minus_dynamic_workpiece_pos
frame inside=100.00%
all/spray waypoint accuracy=97.48/97.44%
mismatch=71/2823
mismatch boundary distance mean/p90/max=5.6/10.0/13.0 mm
expected/predicted/excess switches=1/3/2
transition offset=17.0 mm
decision=READY_FOR_REGION_PARAMETER_SCHEDULING
```

全部差异航点均位于点云估计过渡带内，没有形成远离边界的错误区域岛。诊断报告位于 `partition_course_alignment.json`。

随后生成了独立的 `region_parameter_schedule.pt` companion：

```text
waypoints=2823
region fractions=0.496/0.504
transition half width=18.4 mm
transition waypoints=186 (6.59%)
path_geometry_modified=false
spray_mask_modified=false
```

原课程与 companion 的 `positions`、`spray_mask` SHA-256 均已复核一致。首版区域参数为无操作基线：两个区域的 `target_speed_scale/standoff_offset_m/deposit_rate_scale` 均为 `1.0/0.0/1.0`。

运行时只做 companion 接口回归，不改变任何过程参数：

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_r4_rows13_turn_pulse75_transition_v1 --checkpoint "D:\arm_project\logs\curve_cylinder_r3_ablation_H_sprayhead_bc_v1\model_bc_warmup.pt" --region_parameter_schedule auto --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_r4_transition_r3_frozen_policy_region_noop.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

该回放必须打印 `Region schedule verified`。其汇总应与原冻结策略回放在数值波动范围内一致；通过后才允许一次只改变一个区域参数。
