# Handoff Summary - Curve Behavior-Cloning Transition - 2026-06-29

## 0. 新对话开场提示

建议在新对话中直接粘贴下面这段：

```text
当前项目路径：D:\arm_project
当前分支：exp/flat-shape-planning
当前 Git 提交：6e293b1 docs: add large plate criteria addendum
请先读取交接文件：
- docs/handoff_summary_20260629_curve_bc_transition.md
- docs/handoff_summary_20260624_low_curvature_cylinder.md
- docs/handoff_summary_20260618_large_plate_terminal.md
- docs/patent_technical_evidence_audit.md 如需专利证据背景

当前阶段：从大平面稳定策略转入低曲率圆柱面课程。平面保护模型为：
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt

当前曲面 block：
curved_surfaces/cylinder_r4_low_rows10_v1

当前重点：不要继续盲训坏的 curve policy-only 分支。先处理 teacher-forced 曲面迁移中 policy-only 学不到专家动作的问题。

最近一次结果：
1. 使用 flat baseline + expert_action_blend=1.0 进行纯教师曲面展示，效果较好：
   Painted≈86.0%，Overpaint≈0.2%，Angle≈0 deg，Footprint outside=0.0%。
2. 使用 blend=0.75 训练得到：
   logs\curve_cylinder_r4_rows10_teacher_v1\model_1545.pt
   训练日志 reward 看似正常，但 policy-only 展示失败：
   只喷涂约一半，Trajectory phase≈943-1000/2145，Angle≈12-13 deg，Spray OFF，覆盖约37%。
3. 判断原因：
   expert_action_blend=0.75 时实际执行动作为 0.25*policy + 0.75*expert，专家替策略完成了大部分轨迹；raw policy 没有真正学会曲面动作。

已做代码修改：
- envs/custom_rewards.py：加强 reward_expert_action_imitation，对 raw policy 偏离专家动作直接扣分，并提高旋转关节与喷枪开关误差权重。
- scripts/train.py / scripts/play.py：新增命令行参数
  --expert_rotary_action_weight
  --expert_spray_action_weight
  --expert_action_error_penalty
语法检查已通过：
python -m py_compile envs\custom_rewards.py scripts\train.py scripts\play.py

下一步建议先从 flat baseline 重新训练，不从 curve_cylinder_r4_rows10_teacher_v1/model_1545.pt 继续。
优先执行 docs/handoff_summary_20260629_curve_bc_transition.md 中的 bc095_v1 训练命令，然后观察 teacher-assisted 和 policy-only 展示。
请用中文回答。能改代码就直接改代码。每次修改后给出训练命令和展示命令。
```

## 1. 当前项目状态

- 项目路径：`D:\arm_project`
- 当前分支：`exp/flat-shape-planning`
- 当前 Git 提交：`6e293b1 docs: add large plate criteria addendum`
- 当前工作区存在未提交修改和未跟踪文件。

当前 `git status --short` 摘要：

```text
 M envs/custom_actions.py
 M envs/custom_events.py
 M envs/custom_observations.py
 M envs/custom_rewards.py
 M envs/env_cfg.py
 M envs/gantry_kinematics.py
 M envs/surface_metadata.py
 M scripts/generate_block_waypoints.py
 M scripts/play.py
 M scripts/train.py
?? data/blocks/curved_surfaces/
?? docs/handoff_summary_20260618_large_plate_terminal.md
?? docs/handoff_summary_20260624_low_curvature_cylinder.md
?? docs/patent_technical_evidence_audit.md
?? docs/report_figure_commands_20260618.md
?? docs/research_training_roadmap_20260623_region_curriculum.md
?? scripts/diagnose_expert_trajectory.py
?? scripts/generate_curved_surface_course.py
```

注意：这些修改并非全部来自最后一次对话。不要回滚，不要覆盖。后续应继续在当前工作区上增量处理。

## 2. 保护模型与当前基线

当前平面阶段建议保护的最新基线：

```text
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt
```

该模型来自大平板阶段，展示结果大致：

- Angle to normal 约 `0.74 deg`
- Standoff 约 `0.341 m`
- Painted 约 `70.7%`
- Overpaint `0.0%`
- Footprint outside `0.0%`
- Max film 约 `0.94`

它是当前进入低曲率圆柱面迁移的 resume 源，不建议覆盖。

历史更早保护点：

```text
D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt
D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt
```

这些旧模型不能完整追溯原始训练配置；详见 `docs/patent_technical_evidence_audit.md`。

## 3. 当前曲面任务

当前曲面 block：

```text
curved_surfaces/cylinder_r4_low_rows10_v1
```

该任务是低曲率圆柱面 rows10 版本，目标是减少原 rows14 课程中过密行距导致的过喷。

目前纯教师展示命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --checkpoint D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 4 --speed_compensated_deposit --disable_invalid_spray_termination --expert_action_blend 1.0 --paint_deposit_rate 0.052 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

观察结果较好：

```text
Angle to normal: 0.00 deg
Standoff: 0.350 m
TCP speed: 0.000 m/s at final stop
Curvature: 0.250 1/m
Trajectory phase: 2073/2145
Painted: 86.0 %
Overpaint: 0.2 %
Footprint outside: 0.0 %
Mean film: 0.67
Max film: 1.32
Missed/Thin: 14.0/3.9 %
Edge missed: 54.8 %
Painted CV: 0.23
P90/P10: 1.80
Film P10/P50/P90: 0.52/0.83/0.94
```

结论：曲面 rows10 专家几何和沉积参数基本可用，但边缘仍有 missed，均匀性仍可优化。

## 4. 最近失败分支

训练命令曾使用：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --num_envs 8192 --max_iterations 35 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_rows10_teacher_v1 --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 6 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --disable_invalid_spray_termination --expert_action_blend 0.75 --expert_action_weight 5000 --tcp_speed_weight 450 --paint_deposit_rate 0.052 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 3e-6 --entropy_coef 0.0 --desired_kl 0.0006 --clip_param 0.03 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.008 --min_action_noise_std 0.003 --freeze_action_noise_std --reset_optimizer_state --headless
```

实际保存 checkpoint：

```text
D:\arm_project\logs\curve_cylinder_r4_rows10_teacher_v1\model_1545.pt
```

注意不是 `model_1546.pt`。

训练末尾日志：

```text
Learning iteration 1545/1546
Mean reward: 1398188.03
Mean episode length: 2150.00
Episode_Reward/path_tracking: 6394.5361
Episode_Reward/joint_trajectory_tracking: 6752.2598
Episode_Reward/rotary_trajectory_tracking: 4772.2529
Episode_Reward/expert_action_imitation: 4213.4878
Episode_Reward/paint_coverage: 9.8939
Episode_Reward/process_execution: 4993.3154
Episode_Reward/standoff_stability: 119.1885
Episode_Reward/spray_alignment: 1555.3199
Episode_Reward/tcp_speed_tracking: 338.7420
Episode_Reward/film_uniformity: 33.7970
Episode_Reward/spray_trigger_guidance: 3337.9155
Episode_Termination/time_out: 1.0000
Episode_Termination/collision: 0.0000
```

展示结果：

- 教师辅助 `expert_action_blend=0.75` 能基本走完，但轨迹不平滑，端口乱晃。
- policy-only 失败：
  - 只喷一半左右；
  - `Trajectory phase≈943-1000/2145`；
  - `Angle to normal≈11.9-13.5 deg`；
  - `Spray OFF`；
  - `Painted≈37.4%`；
  - `Overpaint≈0.8%`；
  - `TCP speed` 很低或不稳定。

## 5. 当前判断

不要把这个现象理解为“曲面专家轨迹不可行”。因为纯教师 `blend=1.0` 已经显示轨迹可行。

真正的问题是：

```text
expert_action_blend=0.75 时，实际执行动作为：
control_action = 0.25 * raw_policy_action + 0.75 * expert_action
```

因此路径跟踪、覆盖、法向等高分很大程度来自专家动作替策略完成任务，而 raw policy 并没有学到足以独立完成曲面轨迹的动作。

这解释了为什么：

- 训练 reward 很高；
- teacher-assisted replay 看起来还能走；
- policy-only replay 立刻失败。

## 6. 已完成代码修改

### 6.1 `envs/custom_rewards.py`

修改 `reward_expert_action_imitation`：

- 原来主要是正奖励：raw action 接近 expert action 才多给分，但偏离不直接强罚；
- 现在加入 weighted action error；
- 旋转关节误差权重可通过环境变量控制；
- 喷枪开关误差权重可通过环境变量控制；
- raw policy 偏离专家动作会直接扣分。

新增环境变量：

```text
PAINTING_EXPERT_ROTARY_ACTION_WEIGHT
PAINTING_EXPERT_SPRAY_ACTION_WEIGHT
PAINTING_EXPERT_ACTION_ERROR_PENALTY
```

默认值：

```text
PAINTING_EXPERT_ROTARY_ACTION_WEIGHT=2.0
PAINTING_EXPERT_SPRAY_ACTION_WEIGHT=3.0
PAINTING_EXPERT_ACTION_ERROR_PENALTY=0.35
```

### 6.2 `scripts/train.py`

新增命令行参数：

```text
--expert_rotary_action_weight
--expert_spray_action_weight
--expert_action_error_penalty
```

### 6.3 `scripts/play.py`

同样新增命令行参数，便于 replay 时和训练环境变量保持一致：

```text
--expert_rotary_action_weight
--expert_spray_action_weight
--expert_action_error_penalty
```

### 6.4 验证

已通过语法检查：

```powershell
python -m py_compile envs\custom_rewards.py scripts\train.py scripts\play.py
```

## 7. 下一步推荐训练

不要从失败的曲面 checkpoint 继续：

```text
不要从 logs\curve_cylinder_r4_rows10_teacher_v1\model_1545.pt 继续
```

建议从平面保护模型重新出发，并使用更高教师比例 `0.95` 做行为克隆式曲面适配：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --num_envs 8192 --max_iterations 45 --resume_path D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt --log_dir logs\curve_cylinder_r4_rows10_bc095_v1 --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --expand_observation_resume --disable_invalid_spray_termination --expert_action_blend 0.95 --expert_action_weight 8000 --expert_rotary_action_weight 4.0 --expert_spray_action_weight 5.0 --expert_action_error_penalty 0.70 --tcp_speed_weight 450 --paint_deposit_rate 0.052 --good_alignment_deg 2.0 --min_effective_alignment_deg 10.0 --spray_alignment_weight 1300 --forbidden_overspray_penalty 8.0 --edge_low_reward_band_fraction 0.5 --edge_reward_scale 0.1 --learning_rate 3e-6 --entropy_coef 0.0 --desired_kl 0.0006 --clip_param 0.03 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.006 --min_action_noise_std 0.001 --freeze_action_noise_std --reset_optimizer_state --headless
```

预期最后模型号大约为 `model_1555.pt`，但以目录实际输出为准。

## 8. 展示命令

### 8.1 教师辅助展示

如果最后模型为 `model_1555.pt`：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --checkpoint D:\arm_project\logs\curve_cylinder_r4_rows10_bc095_v1\model_1555.pt --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_blend 0.95 --expert_action_weight 8000 --expert_rotary_action_weight 4.0 --expert_spray_action_weight 5.0 --expert_action_error_penalty 0.70 --tcp_speed_weight 450 --paint_deposit_rate 0.052 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

### 8.2 策略独立展示

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --checkpoint D:\arm_project\logs\curve_cylinder_r4_rows10_bc095_v1\model_1555.pt --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_weight 8000 --expert_rotary_action_weight 4.0 --expert_spray_action_weight 5.0 --expert_action_error_penalty 0.70 --tcp_speed_weight 450 --paint_deposit_rate 0.052 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

也可以使用 `--log_dir` 自动找最新模型：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block curved_surfaces/cylinder_r4_low_rows10_v1 --log_dir logs\curve_cylinder_r4_rows10_bc095_v1 --episode_length_s 43.0 --enable_phase_tracking --phase_max_stall_steps 12 --speed_compensated_deposit --enable_surface_geometry_obs --disable_invalid_spray_termination --expert_action_weight 8000 --expert_rotary_action_weight 4.0 --expert_spray_action_weight 5.0 --expert_action_error_penalty 0.70 --tcp_speed_weight 450 --paint_deposit_rate 0.052 --paint_vis_mode heatmap --paint_vis_interval 2 --paint_heatmap_interval 12 --paint_vis_max_points 1800 --spray_cone_rays 12 --spray_cone_rings 1 --show_spray_metrics
```

## 9. 观察标准

这轮不要只看 teacher-assisted。

核心看 policy-only：

- `Trajectory phase` 是否明显超过 `1500/2145`；
- `Angle to normal` 是否不再到 `10 deg` 以上；
- 是否中途关枪停喷；
- `Painted` 是否能超过 `60%`；
- `TCP speed` 是否不再长期接近 `0`；
- 轨迹是否仍然端口乱晃。

如果 policy-only 有明显改善，再进入退火：

```text
expert_action_blend=0.95 -> 0.75 -> 0.50 -> 0.25 -> 0.0
```

如果 policy-only 仍然没有明显改善，则说明 PPO reward 下的 online 学习仍然不够，需要考虑新增离线行为克隆预训练，而不是继续堆 reward。

## 10. 后续可能需要的代码方向

若 `bc095_v1` 仍失败，优先考虑：

1. 增加独立的离线 BC 预训练脚本，从 `expert_trajectory.pt` 和 `optimized_aco_waypoints.pt` 直接训练 actor 输出专家相对动作；
2. 将 BC 后的 actor 权重再交给 PPO 微调；
3. 对 phase tracking 加入更稳定的曲面相位诊断输出；
4. 加入 action RMSE 指标：raw policy vs expert action，单独记录平移、旋转、喷枪开关误差；
5. 在 play 中显示 policy action 与 expert action 差值，用于定位到底是旋转关节、平移关节还是开关枪学坏。

