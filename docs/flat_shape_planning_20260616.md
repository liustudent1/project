# Flat Shape Planning Experiment - 2026-06-16

## 目标

从单一宽平板 `flat_shapes/var_00_wide` 扩展到不同尺寸平板：

```text
flat_shapes/var_00_wide
flat_shapes/var_01_tall
flat_shapes/var_02_small
flat_shapes/var_03_large
```

重点不再只调宽平板沉积率，而是让专家轨迹根据板材尺寸自动选择更合理的横扫方向。

## 当前分支

```text
exp/flat-shape-planning
```

`master` 已保存基线提交：

```text
6071d2e baseline: preserve spray project state
```

## 轨迹规划修改

`scripts/generate_block_waypoints.py` 新增：

```text
--sweep_axis metadata|long_axis
```

含义：

- `metadata`：沿原始 `tangent_u` 横扫，沿 `tangent_v` 分行。
- `long_axis`：自动比较 `extent_u` 和 `extent_v`，沿较长边横扫，沿较短边分行。

这样对高板 `var_01_tall` 不再沿短边来回扫，而是沿长边扫，减少换行次数并让工艺路径更自然。

## 当前统一生成命令

```powershell
python scripts\generate_block_waypoints.py --block flat_shapes/var_00_wide --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12 --sweep_axis long_axis
python scripts\generate_block_waypoints.py --block flat_shapes/var_01_tall --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12 --sweep_axis long_axis
python scripts\generate_block_waypoints.py --block flat_shapes/var_02_small --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12 --sweep_axis long_axis
python scripts\generate_block_waypoints.py --block flat_shapes/var_03_large --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12 --sweep_axis long_axis
```

## 生成结果摘要

```text
var_00_wide:
  rows=9
  path_length=19.219 m
  sweep_swapped=False
  raster_extent=(2.200, 1.150)

var_01_tall:
  rows=9
  path_length=20.569 m
  sweep_swapped=True
  raster_extent=(2.350, 1.150)

var_02_small:
  rows=11
  path_length=15.257 m
  sweep_swapped=False
  raster_extent=(1.450, 1.350)

var_03_large:
  rows=19
  path_length=38.709 m
  sweep_swapped=False
  raster_extent=(2.100, 2.100)
```

`var_03_large` 路径明显更长，在固定 1800 步 episode 下喷枪平均速度会更高。后续如果 large square 表现差，优先考虑：

- 增大 row spacing；
- 给大板更长 episode；
- 或把大板分块训练。

## 已验证

语法检查通过：

```powershell
python -m py_compile scripts\generate_block_waypoints.py
```

Smoke test 通过：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py --block flat_shapes/var_01_tall --num_envs 2 --steps 3 --headless
D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py --block flat_shapes/var_03_large --num_envs 2 --steps 3 --headless
```

## 下一步建议

先展示 `var_01_tall`，确认长边横扫轨迹的视觉效果：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_01_tall --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

如果没有明显崩坏，再做多平板 curriculum 训练：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block flat_shapes --num_envs 8192 --max_iterations 40 --resume_path D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --log_dir logs\flat_shapes_long_axis_curriculum_v1 --paint_deposit_rate 0.058 --learning_rate 1e-5 --entropy_coef 0.0 --desired_kl 0.001 --clip_param 0.05 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.01 --reset_optimizer_state --headless
```

注意：这个命令会按 `global_meta.json` 依次训练四个子块，每个子块 40 iteration。
