# R3 边缘网格诊断（2026-07-14）

## 当前结论

- 保留策略：`logs/curve_cylinder_r3_ablation_H_sprayhead_bc_v1/model_bc_warmup.pt`。
- H spray-head BC 的最终结果为 painted 90.17%、overpaint 0.15%、edge missed 39.48%、max film 1.429。
- 轨迹跟踪误差并不支持继续做单侧运动补偿：
  - u- mean/MAE/p90 = -0.3/8.9/13.8 mm
  - u+ mean/MAE/p90 = -1.8/8.0/12.7 mm
  - v- mean/MAE/p90 = 0.6/2.9/3.9 mm
  - v+ mean/MAE/p90 = -4.7/6.5/11.0 mm
- `umin_move2` 候选使 u- core missed 从 41.0% 恶化到 41.9%，已淘汰。
- H teacher 的四侧 core missed 为 35.0/34.2/33.3/34.2%。约 33.3% 的共同下限与三层边缘带中的最外层网格点一致。

旧网格通过 `linspace(min, max, res)` 把精确几何边界端点作为一个完整面积单元。完整足迹约束又要求喷幅圆完全位于区域内，因此中心轨迹距离边界约为喷幅半径加安全余量，精确边界端点理论上无法被圆盘覆盖。这会人为制造约一层网格的边缘漏喷。

新增的 `--cell_centered_paint_grid` 使用有限面积单元中心采样，默认关闭，历史实验口径不变。该开关同时作用于沉积、指标与热力图坐标。

## 受控复现实验

只运行以下 teacher 与 retained policy replay，不生成新轨迹、不做 BC、不做 PPO。两组必须同时使用 `--cell_centered_paint_grid`，不得把新口径的绝对值直接与旧 CSV 混合比较。

### H teacher

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_mid_rows13_ablation_H_turn_pulse_75_v1 --checkpoint "D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_edge_ablation_H_cellcenter_pure_teacher.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

### H retained policy

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_mid_rows13_ablation_H_turn_pulse_75_v1 --checkpoint "D:\arm_project\logs\curve_cylinder_r3_ablation_H_sprayhead_bc_v1\model_bc_warmup.pt" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_edge_ablation_H_cellcenter_sprayhead_bc_policy.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

### 汇总与对比

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_pure_teacher.csv --stage teacher --edge_decision_mode core
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_sprayhead_bc_policy.csv --stage bc --edge_decision_mode core
python scripts\summarize_replay_metrics.py --compare --csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_pure_teacher.csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_sprayhead_bc_policy.csv --stage auto --edge_decision_mode core
```

## 决策规则

- 若 teacher 与 policy 的四侧 core missed 同时明显下降，尤其 33.3% 下限消失，则确认旧判据主要受边界离散方式污染。
- 若 teacher 改善而 policy 的 u- 仍明显偏差，再针对策略跟踪误差设计局部校正。
- 若两者都没有改善，则撤销该实验方向，重新检查喷幅半径、边缘带定义与覆盖阈值。
- 在这组对照完成前，不继续 BC 或 PPO。

## 对照结果

单元中心网格确认旧边界端点采样造成了主要漏喷假象：

| 指标 | H teacher | H spray-head policy |
|---|---:|---:|
| painted | 97.43% | 96.99% |
| global overpaint (>1.25) | 0.05% | 0.20% |
| edge missed | 10.32% | 12.10% |
| worst core missed | 14.5% | 15.4% |
| max film | 1.261 | 1.434 |
| edge above nominal (>1.0) | 6.67% | 9.63% |

teacher 与 policy 的边缘漏喷都大幅下降，且差距很小，因此 33.3% 下限已经确认是旧网格口径导致，不应继续用动作头训练修复。

旧 `edge_high` 表示 `film > 1.0`，但项目的合格目标带是 0.75-1.25。它适合作为均匀性提示，不应默认等同于危险过喷。汇总器现改为：

- 保留 `edge_high`，在输出中标记为 `edge_above_nominal`；
- 新增并默认检查 `edge_overpaint` 与 `edge_core_overpaint`，阈值对应 `film > 1.25`；
- 默认允许最多 2% 的局部边缘过喷面积；
- 需要复现旧严格判据时，显式传入 `--max_peak_edge_high 4 --max_peak_edge_core_high 4`。

当前保留 H spray-head policy。截图未见连续厚涂带，且真实全局过喷仅 0.20%。下一阶段从该 checkpoint 做一次保护性短 PPO，不再进行 BC 或单边运动补偿。

## Cell-Centered Short PPO

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\train.py --block curved_surfaces/cylinder_r3_mid_rows13_ablation_H_turn_pulse_75_v1 --num_envs 8192 --max_iterations 35 --save_interval 5 --resume_path "D:\arm_project\logs\curve_cylinder_r3_ablation_H_sprayhead_bc_v1\model_bc_warmup.pt" --log_dir logs\curve_cylinder_r3_ablation_H_cellcenter_short_ppo_v1 --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --cell_centered_paint_grid --require_contained_footprint --footprint_containment_margin 0.000 --expert_action_weight 8000 --expert_rotary_action_weight 4.0 --expert_spray_action_weight 8.0 --expert_action_error_penalty 0.70 --tcp_speed_weight 450 --paint_deposit_rate 0.0408 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 2e-7 --entropy_coef 0.0 --desired_kl 0.0002 --clip_param 0.01 --num_learning_epochs 1 --num_mini_batches 32 --reset_action_noise_std 0.001 --min_action_noise_std 0.0005 --freeze_action_noise_std --reset_optimizer_state --headless
```

训练会每 5 代保存一次 checkpoint。先用该目录中最新的 `model_*.pt` 做可视化 policy replay；replay 必须继续使用 `--cell_centered_paint_grid`。

```powershell
& "D:\miniconda\Scripts\conda.exe" run --no-capture-output -n env_isaaclab "D:\IsaacLab\isaaclab.bat" -p scripts\play.py --block curved_surfaces/cylinder_r3_mid_rows13_ablation_H_turn_pulse_75_v1 --log_dir "D:\arm_project\logs\curve_cylinder_r3_ablation_H_cellcenter_short_ppo_v1" --episode_length_s 64.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --paint_deposit_rate 0.0408 --require_contained_footprint --footprint_containment_margin 0.000 --cell_centered_paint_grid --edge_metric_band_fraction 0.080 --metrics_export_path logs\replay_metrics\r3_edge_ablation_H_cellcenter_short_ppo_policy.csv --metrics_export_interval 10 --progress_interval 100 --smooth_paint_vis --stop_on_phase_complete --phase_complete_hold_steps 80 --hold_final_frame
```

```powershell
python scripts\summarize_replay_metrics.py --csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_short_ppo_policy.csv --stage ppo --edge_decision_mode core
python scripts\summarize_replay_metrics.py --compare --csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_pure_teacher.csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_sprayhead_bc_policy.csv logs\replay_metrics\r3_edge_ablation_H_cellcenter_short_ppo_policy.csv --stage auto --edge_decision_mode core
```

CSV 文件为：

```text
logs/replay_metrics/r3_edge_ablation_H_cellcenter_short_ppo_policy.csv
```

验收重点：painted 不低于 96.5%，global overpaint 不高于 0.6%，edge missed 不高于 15%，任一 core edge missed 不高于 20%，edge/core overpaint 不高于 2%，并且最终热力图无连续厚涂色带。

## Short PPO Result And Freeze Decision

短 PPO 通过安全门，但没有优于输入 BC checkpoint：

| 指标 | H spray-head BC | H short PPO | 变化 |
|---|---:|---:|---:|
| painted | 96.99% | 96.89% | -0.10 pp |
| global overpaint | 0.20% | 0.15% | -0.05 pp |
| edge missed | 12.10% | 12.50% | +0.40 pp |
| worst full edge missed | 23.7% | 25.2% | +1.5 pp |
| worst core missed | 15.4% | 15.4% | 0.0 pp |
| corner missed | 58.3% | 63.9% | +5.6 pp |
| max film | 1.434 | 1.442 | +0.008 |
| CMD_INVALID rows | 3 | 5 | +2 |

`overpaint` 的 0.05 pp 改善约为一个网格单元，不能抵消覆盖、边缘、角点和无效喷涂的共同退化。因此：

- R3 canonical checkpoint 冻结为 `logs/curve_cylinder_r3_ablation_H_sprayhead_bc_v1/model_bc_warmup.pt`；
- `logs/curve_cylinder_r3_ablation_H_cellcenter_short_ppo_v1` 保留为“安全通过但无显著收益”的 PPO 消融；
- 不继续增加 R3 PPO 代数；
- 下一步进入 R4 同工艺曲率迁移验证。
