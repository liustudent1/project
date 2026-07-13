# Project Handoff Summary - 2026-06-15

## 当前目标

继续优化 `flat_shapes/var_00_wide` 宽平板喷涂策略。

当前核心问题：

- 主体覆盖能力已有，但相邻行重叠仍偏多，`Overpaint` 偏高。
- 最后几行/末端轨迹仍可能不完整，边缘覆盖不足。
- 部分训练分支在展示中只喷很小一段，不能继续作为好分支。
- 每行起点/终点需要更整齐，避免后续分块拼接时产生漏喷边界。

## 重要认知修正

`play.py` 展示旧 checkpoint 时，也会加载当前 block 目录下的：

- `optimized_aco_waypoints.pt`
- `expert_trajectory.pt`

这些文件参与观测项，例如 `spray_plan`、`tracking_error`、`expert_action`、`look_ahead`。因此，如果重新生成专家轨迹覆盖了这两个文件，再用旧的 `model_1277.pt` 展示，已经不是当初好结果的完全相同输入条件。

这解释了为什么同一个 checkpoint 在不同对话/不同轨迹文件状态下可能看起来变差。后续必须同时记录：

- checkpoint 路径；
- 与它匹配的专家轨迹生成命令；
- 展示命令；
- 关键截图和指标。

## 当前可靠 checkpoint

优先保护：

- `D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt`

备选：

- `D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt`

不要继续使用的坏分支包括：

- `logs\shape_00_wide_rows8_fast_spray_v1`
- `logs\shape_00_wide_final_exit_v1`
- `logs\shape_00_wide_rows8_final_exit`
- `logs\shape_00_wide_rows8_entryhold_v1`
- `logs\shape_00_wide_spacing_v1`
- `logs\shape_00_wide_soft_angle`
- `logs\shape_00_wide_film_soft_tail`

坏分支典型表现：

- `Episode_Termination/invalid_spray: 1.0000`
- episode 很短；
- play 中只喷很小一段或关枪不喷。

## 当前代码状态

### 展示

`scripts/play.py` 默认展示已改为喷锥和热力图分频刷新：

```text
paint_vis_interval=1
paint_heatmap_interval=4
paint_vis_max_points=4000
```

含义：

- 喷锥/实时姿态线每步刷新，便于观察喷枪连续运动；
- 漆膜热力图每 4 步刷新并缓存，避免每帧重算和重画大量点导致卡顿。

不要再使用下面这组观察命令参数作为常规展示，因为会明显卡顿或跳帧：

```text
--paint_vis_interval 8 --paint_vis_max_points 2500
```

如需姿态调试，可额外加：

```text
--show_tool_axes
```

`scripts/play.py` 和 `scripts/train.py` 支持：

```text
--paint_deposit_rate
--paint_deposit_rate_randomization MIN MAX
--spray_profile_sigma_factor
--spray_profile_sigma_randomization MIN MAX
--enable_process_obs
--expand_observation_resume
```

`--paint_deposit_rate` 用于单个固定喷枪流量的展示/对比。默认仍为历史稳定值 `0.075`，不会悄悄改变旧基准。

`--paint_deposit_rate_randomization MIN MAX` 用于每个 episode 随机喷涂沉积率，让策略在喷枪参数分布下训练，而不是适配一个手工常数。

`--spray_profile_sigma_factor` 用于启用归一化高斯喷幅。`0` 或不设置时使用旧的均匀圆盘沉积；正数表示 `sigma/radius`。高斯喷幅已按圆盘平均值归一化，因此它改变的是喷幅形状，不是偷偷改变总流量。

`--spray_profile_sigma_randomization MIN MAX` 用于每个 episode 随机喷幅形状。

`--enable_process_obs` 会把喷枪工艺参数加入观测。当前新增观测包括：

- deposit rate
- cone half angle
- target standoff
- spray profile sigma factor

该模式观测维度从 `87` 变为 `91`。

`--expand_observation_resume` 用于把旧 87 维 checkpoint 迁移到 91 维网络：旧的 `actor.0.weight` / `critic.0.weight` 前 87 列原样复制，新增 4 列置零。这样初始行为等价于旧 `model_1277.pt`，但后续训练可以逐渐学会使用喷枪参数。

已验证：

```text
默认兼容模式 observation shape = 87
启用 PAINTING_ENABLE_PROCESS_OBS=1 后 observation shape = 91
新增观测项 process_params shape = (4,)
```

### 训练

`scripts/train.py` 新增小步续训参数：

- `--learning_rate`
- `--entropy_coef`
- `--desired_kl`
- `--reset_action_noise_std`
- `--clip_param`
- `--num_learning_epochs`
- `--num_mini_batches`
- `--reset_optimizer_state`

原因：当前不是从零学习，而是在好 checkpoint 上对小幅专家轨迹修改做局部微调。常规 PPO 学习率和动作噪声容易把 `model_1277.pt` 已学好的路径跟踪破坏掉。

2026-06-16 追加结论：

一次 80 轮保守续训仍然漂移，训练日志出现：

```text
Mean episode length: 1458.48
Episode_Termination/invalid_spray: 1.0000
path_tracking: 1147.7489
joint_trajectory_tracking: 1235.0717
```

该结果说明策略已经明显偏离历史好路径，不要继续从这个分支续训。后续训练必须从 `model_1277.pt` 原始 checkpoint 重新开始，并使用更短轮次、更小 PPO clip、更少 learning epoch、清空优化器动量。

### 专家轨迹生成

`scripts/generate_block_waypoints.py` 已新增保护性备份：

每次覆盖 active 专家文件前，会把旧的：

- `optimized_aco_waypoints.pt`
- `expert_trajectory.pt`

复制到：

```text
data/blocks/<block>/_waypoint_backups/<timestamp>/
```

这用于保护专家输入条件，避免再次覆盖好轨迹却无法回退。

2026-06-16 新增：

```text
--tail_spray_off_steps
```

该参数只把最后 N 个采样点的计划喷枪状态改为关枪，不改变几何路径和关节轨迹。用途是避免末端姿态偏转时仍继续喷涂。它比 `final_exit` 更保守，因为不会重新拉伸或替换整条轨迹。

当前 active 宽平板轨迹参数是在 `model_1277.pt` 历史配套轨迹基础上，只增加末端计划关枪：

```powershell
python scripts\generate_block_waypoints.py --block flat_shapes/var_00_wide --margin 0.15 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --row_spacing 0.10 --total_steps 1800 --tool_y_alignment reverse_sweep --tail_spray_off_steps 12
```

生成结果：

```text
rows=9
steps=1800
path_length=19.219 m
row_spacing≈0.106 m
spray_on_steps=1688/1800
surface_center=[1.5, 2.0, 1.105]
spray_direction=[0.0, 0.0, -1.0]
nozzle x=[0.470, 2.530]
nozzle y=[1.575, 2.425]
nozzle z=[1.455, 1.455]
```

注意：

- 几何路径仍是历史配套版本；
- 末端最后 12 个样本只改计划关枪；
- `tail_spray_off_steps=18` 已验证 Overpaint 可降到约 5.5%-5.8%，但可能略早停枪；
- 当前改成 12 步，用于补一点末端边缘覆盖；
- `--paint_deposit_rate 0.058` 展示结果很好，但它只应作为诊断/评估点，不应作为最终手工定值方案。

`0.058` 展示结果：

```text
Angle to normal: 1.32 deg
Standoff: 0.341 m
Spray: OFF
Painted: 77.6 %
Overpaint: 1.3 %
Mean film: 0.68
Max film: 1.44
```

这说明过喷问题主要来自喷枪沉积模型和路径重叠耦合，而不是策略已经坏掉。后续应转为喷枪参数随机化/工艺参数观测训练，而不是继续寻找单个“最好沉积率”。

## 已验证

语法检查通过：

```powershell
python -m py_compile scripts\generate_block_waypoints.py scripts\play.py scripts\train.py envs\env_cfg.py
```

动态 block smoke test 通过：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py --block flat_shapes/var_00_wide --num_envs 2 --steps 5 --headless
```

smoke 输出确认：

```text
Observation shape=(87,)
Reward terms=14
waypoints=(1800, 3)
expert trajectory=(1800, 5)
Smoke test completed for 5 steps
```

## 下一步建议

先展示当前 active 历史配套轨迹对 `model_1277.pt` 的效果：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

如果展示重新接近历史好状态，再考虑从这里重新做局部实验。不要继续使用 `shape_00_wide_symmetric_lead_v1` 或本轮 `invalid_spray=1.0` 的坏结果。

注意：12 轮超保守探针不足以完成一个 1800 步 episode，因此 Episode_Reward/Termination 全 0 只是没有完整回合统计，不代表策略改善。

当前推荐先做显式喷枪参数观测训练，使用 `--expand_observation_resume` 从 `model_1277.pt` 迁移，而不是从零训练：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block flat_shapes/var_00_wide --num_envs 8192 --max_iterations 96 --resume_path D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --log_dir logs\shape_00_wide_process_obs_gaussian_v1 --enable_process_obs --expand_observation_resume --paint_deposit_rate_randomization 0.055 0.075 --spray_profile_sigma_randomization 0.45 0.70 --learning_rate 1e-5 --entropy_coef 0.0 --desired_kl 0.001 --clip_param 0.05 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.01 --reset_optimizer_state --headless
```

训练后展示时必须带 `--enable_process_obs`，并分别检查多个喷枪参数点：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --log_dir logs\shape_00_wide_process_obs_gaussian_v1 --enable_process_obs --paint_deposit_rate 0.055 --spray_profile_sigma_factor 0.45 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --log_dir logs\shape_00_wide_process_obs_gaussian_v1 --enable_process_obs --paint_deposit_rate 0.065 --spray_profile_sigma_factor 0.55 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --log_dir logs\shape_00_wide_process_obs_gaussian_v1 --enable_process_obs --paint_deposit_rate 0.075 --spray_profile_sigma_factor 0.70 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

只有当随机化训练仍满足下面条件时，才允许继续扩大轮次：

- `Episode_Termination/invalid_spray: 0.0000`
- `Episode_Termination/time_out` 接近 `1.0000`
- `Mean episode length` 接近 `1800`
- `path_tracking` 和 `joint_trajectory_tracking` 不应从历史 5000-6000 级别断崖式下降

观察重点：

- 每行起点/终点是否比之前整齐；
- 最后两行是否走到头；
- `Angle to normal` 是否稳定在约 `0-2 deg`；
- `Overpaint` 是否不再继续升高；
- 是否因去掉反向额外 lead 导致边缘漏喷。

## 仍需旧对话补充的信息

如果要彻底恢复“之前最后好结果”的上下文，需要旧对话补充：

- `model_1277.pt` 训练时对应的专家轨迹生成命令；
- 当时的 `optimized_aco_waypoints.pt` / `expert_trajectory.pt` 是否有备份；
- 哪一版首次采用 `tool_y_alignment reverse_sweep`；
- 当时最好的展示截图和指标，包括 `Painted`、`Overpaint`、`Angle to normal`、`Mean/Max film`；
- 是否使用过非对称 `reverse_spray_lead_extra`，以及具体数值；
- `model_1248.pt` 和 `model_1277.pt` 分别对应的轨迹参数。

没有这些信息时，旧 checkpoint 的展示只能算“在当前专家轨迹条件下的展示”，不能严格等价于历史最佳状态。
