# Best State Registry - 2026-06-16

## 当前应保护的最好 checkpoint

```text
D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt
```

该模型是当前 `flat_shapes/var_00_wide` 宽平板任务中最值得保护的稳定点。

历史基准表现：

```text
Mean episode length: 1800
Episode_Termination/time_out: 1.0000
Episode_Termination/invalid_spray: 0.0000
```

## 当前较好展示设置

当前最好视觉效果来自：

```text
model_1277.pt
tail_spray_off_steps=12
paint_deposit_rate=0.058
```

展示命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

观测结果：

```text
Angle to normal: 1.32 deg
Standoff: 0.341 m
Spray: OFF
Painted: 77.6 %
Overpaint: 1.3 %
Mean film: 0.68
Max film: 1.44
```

注意：`0.058` 不应被视为最终真实喷枪参数，只是说明当前过喷问题主要来自喷枪沉积模型和轨迹重叠耦合。

## 当前 active 专家轨迹命令

```powershell
python scripts\generate_block_waypoints.py --block flat_shapes/var_00_wide --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12
```

该轨迹保持 `model_1277.pt` 历史配套 9 行路径，只把末端最后 12 个采样点设为计划关枪。

## 已确认坏分支

不要继续从以下分支续训：

```text
logs\shape_00_wide_process_obs_gaussian_v1
logs\shape_00_wide_deposit_random_robust_v1（如出现 invalid_spray=1 则停止）
logs\shape_00_wide_restore1277_baseline_v1
logs\shape_00_wide_symmetric_lead_v1
logs\shape_00_wide_rows8_fast_spray_v1
logs\shape_00_wide_final_exit_v1
logs\shape_00_wide_rows8_final_exit
logs\shape_00_wide_rows8_entryhold_v1
logs\shape_00_wide_spacing_v1
logs\shape_00_wide_soft_angle
logs\shape_00_wide_film_soft_tail
```

典型坏信号：

```text
Episode_Termination/invalid_spray: 1.0000
Mean episode length 很短
play 中 Spray OFF、不覆盖板材、只喷很小一段
```

## Git 保存规则

Git 保存：

```text
envs/
scripts/
docs/
.gitignore
关键小型 json / 配置文件
```

Git 不保存：

```text
logs/
*.pt
*.pth
*.onnx
*.usd
*.obj
data/blocks/**/_waypoint_backups/
```

模型和轨迹文件用文档记录路径、命令和指标。以后如果需要版本化大文件，再考虑 Git LFS 或 DVC。
