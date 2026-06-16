# Project Handoff Summary - 2026-06-12

## 当前目标

继续优化 `flat_shapes/var_00_wide` 宽平板喷涂策略。当前策略已经可以完整覆盖大部分板面，但仍有三个主要问题：

- 相邻两行喷涂轨迹之间重叠偏多，导致 `Overpaint` 偏高。
- 末端喷枪姿态仍可能出现明显偏转，截图中末端 `Angle to normal` 可到约 `9 deg`。
- 最后两行存在未完全走到头的情况，边缘覆盖不足。

当前不建议继续单纯加大奖励惩罚。前几次实验表明，过强角度或尾段惩罚容易导致 `invalid_spray=1.0`、episode 很短、策略崩成只喷一小段。

## 当前最好存档

优先从下面两个存档继续：

- `D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt`
- 备选稳定点：`D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt`

最近较好训练结果：

```text
Learning iteration 1277/1278
Mean reward: 904400.63
Mean episode length: 1800.00
Episode_Reward/path_tracking: 5557.3101
Episode_Reward/joint_trajectory_tracking: 6204.1060
Episode_Reward/rotary_trajectory_tracking: 4677.7842
Episode_Reward/expert_action_imitation: 1006.5584
Episode_Reward/paint_coverage: -662.4289
Episode_Reward/process_execution: 4443.7651
Episode_Reward/standoff_stability: 117.9708
Episode_Reward/spray_alignment: 312.1723
Episode_Reward/film_uniformity: 34.7785
Episode_Reward/spray_trigger_guidance: 3430.9050
Episode_Termination/time_out: 1.0000
Episode_Termination/collision: 0.0000
Episode_Termination/invalid_spray: 0.0000
```

该结果说明主体策略健康：能完整执行、无碰撞、无无效喷涂早停。问题主要在轨迹工艺细节，而不是基础能力。

## 已完成修改

### 1. 回退失败的尾段强角度惩罚

文件：`envs/custom_rewards.py`

保留当前稳定参数：

```python
PAINT_DEPOSIT_RATE = 0.075
MIN_EFFECTIVE_ALIGNMENT_COS = 0.985  # about 10 deg
GOOD_ALIGNMENT_COS = 0.992           # about 7 deg
```

已移除之前导致崩溃的尾段额外角度目标：

- 不再使用 `TAIL_TARGET_ALIGNMENT_COS`
- 不再使用 `tail_angle_error`
- 不再额外叠加尾段 5 度强惩罚

### 2. 新增最后关枪退出段参数

文件：`scripts/generate_block_waypoints.py`

新增参数：

```text
--final_exit
```

用途：最后一条喷涂线结束后，增加一段关枪退出轨迹。这样最后一个采样点不再停留在喷涂段上，策略可以学习“末端收枪和稳定退出”，减少末端姿态偏转和最后两行走不满的问题。

语法检查已通过：

```powershell
python -m py_compile scripts\generate_block_waypoints.py envs\custom_rewards.py
```

## 不建议继续使用的坏分支

这些分支已经表现出策略崩溃或明显退化，不建议继续训练：

- `logs\shape_00_wide_spacing_v1`
- `logs\shape_00_wide_soft_angle`
- `logs\shape_00_wide_film_soft_tail`

典型坏信号：

- `Episode_Termination/invalid_spray: 1.0000`
- episode length 只有几十或几百步
- play 中喷枪关枪、不朝向板材、只喷很小一段

## 下一步建议

下一轮不要继续改奖励，先做轨迹侧实验：

1. 重新生成专家轨迹。
2. 使用 8 行减少行间重叠。
3. 增加最后关枪退出段，修正末端无后续目标的问题。
4. 从 `shape_00_wide_safe_continue\model_1277.pt` 或 `shape_00_wide_angle_recover\model_1248.pt` 小轮次继续训练。

推荐先从 `model_1277.pt` 继续。如果该文件不存在，就退回 `model_1248.pt`。

## 下一次运行命令

先生成新专家轨迹：

```powershell
python scripts\generate_block_waypoints.py --block flat_shapes/var_00_wide --margin 0.15 --overscan 0.08 --spray_lead 0.05 --reverse_spray_lead_extra 0.05 --row_spacing 0.12 --rows 8 --total_steps 1800 --tool_y_alignment reverse_sweep --final_exit 0.08
```

然后训练：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block flat_shapes/var_00_wide --num_envs 8192 --max_iterations 40 --resume_path D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --log_dir logs\shape_00_wide_rows8_final_exit --headless
```

如果 `model_1277.pt` 不存在，使用这个：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block flat_shapes/var_00_wide --num_envs 8192 --max_iterations 40 --resume_path D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt --log_dir logs\shape_00_wide_rows8_final_exit --headless
```

展示训练结果：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --log_dir logs\shape_00_wide_rows8_final_exit --paint_vis_mode heatmap --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

## 观察重点

下一次 play 时重点观察：

- `Overpaint` 是否低于上一轮约 `25.9%`。
- 末端 `Angle to normal` 是否保持在 `2 deg` 内，至少不要再到 `8-9 deg`。
- 最后两行是否能走到头。
- 是否因 8 行导致新的漏喷。如果出现明显漏喷，再考虑回到 9 行但降低沉积量或使用非均匀喷涂模型。

## 当前判断

当前策略已经具备稳定覆盖能力，不能再用过强惩罚硬压。下一阶段应优先把专家轨迹表达得更像真实工艺：合理行距、明确末端关枪退出、稳定姿态目标。等宽平板稳定后，再进入不同形状板材和小扰动泛化。
