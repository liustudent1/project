# Project Handoff Summary - 2026-06-16

## 新对话优先读取

当前项目路径：

```text
D:\arm_project
```

新对话开始后建议先读取：

```text
docs/handoff_summary_20260616_flat_shapes_git.md
docs/handoff_summary_20260612_shape_wide.md
```

如需要更早背景，再读：

```text
docs/handoff_summary_20260608.md
```

沟通要求保持不变：

- 用中文回答。
- 能改代码就直接改代码，不只给方案。
- 每次修改后，直接给出需要运行的训练命令和展示命令。
- 训练/展示由用户本机运行，用户会把日志和截图发回继续分析。
- 优先保护已经训练出的好结果，不要随意从坏分支继续训练。

## 当前判断

当前对话已经经历较多实验和一次自动上下文压缩，继续在同一对话中推进训练容易出现继承偏差。建议更换新对话，并以本文件作为新的交接入口。

当前研究重心已经从单一宽平板 `flat_shapes/var_00_wide`，转向：

```text
不同平板的轨迹规划喷涂
```

重点不是继续盲目调整喷涂流量，而是让专家轨迹和训练流程更适应不同尺寸、不同长宽比的平板。

## Git 保存状态

已在 `D:\arm_project` 建立 Git，并保存当前状态。

当前分支：

```text
exp/flat-shape-planning
```

当前已知提交：

```text
d237069 experiment: add long-axis raster planning for flat shapes
6071d2e baseline: preserve spray project state
```

含义：

- `6071d2e` 是建立 Git 后的基础保护点，用于保留当前项目整体状态。
- `d237069` 是多平板长轴扫描规划实验点。

当前工作区在创建本交接文件前是干净的。

`.gitignore` 已排除日志、模型、大型仿真资产和缓存，主要包括：

```text
logs/
*.pt
*.pth
*.onnx
*.usd
*.usda
*.usdc
*.usdz
*.obj
*.stl
*.ply
data/blocks/**/_waypoint_backups/
__pycache__/
```

注意：模型和训练日志没有进入 Git，需要继续依赖原路径保存。

## 必须保护的好 checkpoint

优先：

```text
D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt
```

备选：

```text
D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt
```

原始平板保护点：

```text
D:\arm_project\logs\protected_checkpoints\flat_panel_success_20260610_110154.pt
```

不要从下列坏分支继续：

```text
logs\shape_00_wide_spacing_v1
logs\shape_00_wide_soft_angle
logs\shape_00_wide_film_soft_tail
logs\shape_00_wide_process_obs_gaussian_v1
```

典型坏表现：

```text
Episode_Termination/invalid_spray: 1.0000
Mean episode length 很短
play 中喷枪关枪、不朝向板材、只喷很小一段
```

## 当前最好展示命令

宽平板稳定展示命令使用如下参数，用户反馈该展示最流畅：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

说明：

- `paint_deposit_rate=0.058` 只是当前可视化/对照参数，不应被理解成真实喷枪最终参数。
- 用户明确指出，不能依赖调喷涂流量来掩盖轨迹规划问题。
- 后续应优先改进轨迹规划、喷幅模型、工艺参数观测和泛化训练。

## 当前代码要点

喷枪/坐标系关键点：

- 喷枪物理喷射方向是 local `+X`。
- `Link_5` / RayCaster 是 frame 6。
- 真实 nozzle TCP 是 frame 8。
- 奖励、观测、碰撞、play 应使用 nozzle TCP。
- `reverse_sweep` 姿态是历史上较成功的喷枪姿态方向。

奖励稳定参数：

```python
PAINT_DEPOSIT_RATE = 0.075
MIN_EFFECTIVE_ALIGNMENT_COS = 0.985  # about 10 deg
GOOD_ALIGNMENT_COS = 0.992           # about 7 deg
```

不要重新加入失败过的强尾段角度惩罚：

```text
TAIL_TARGET_ALIGNMENT_COS
tail_angle_error
```

## 最近新增功能

### scripts/play.py

新增或稳定使用：

```text
--paint_deposit_rate
--spray_profile_sigma_factor
--enable_process_obs
--paint_heatmap_interval
--paint_vis_max_points
```

当前推荐展示流畅参数：

```text
--paint_vis_interval 1
--paint_heatmap_interval 4
--paint_vis_max_points 4000
```

### scripts/train.py

新增保护性 PPO 微调参数：

```text
--learning_rate
--entropy_coef
--desired_kl
--clip_param
--num_learning_epochs
--num_mini_batches
--reset_optimizer_state
```

新增工艺参数：

```text
--paint_deposit_rate
--paint_deposit_rate_randomization MIN MAX
--spray_profile_sigma_factor
--spray_profile_sigma_randomization MIN MAX
--enable_process_obs
--expand_observation_resume
```

注意：

- 旧 checkpoint 默认 87 维观测。
- 开启 `--enable_process_obs` 后观测变为 91 维。
- `--expand_observation_resume` 用于把旧 checkpoint 第一层权重扩展到新观测维度。
- 但最近 `shape_00_wide_process_obs_gaussian_v1` 训练结果很差，不建议继续。

### envs/custom_rewards.py

支持：

```text
PAINT_DEPOSIT_RATE 环境变量覆盖
per-env paint_deposit_rate
SPRAY_PROFILE_SIGMA_FACTOR
```

`SPRAY_PROFILE_SIGMA_FACTOR > 0` 表示归一化高斯喷幅；`0` 表示旧均匀圆盘模型。

### envs/custom_events.py

reset 时支持随机：

```text
PAINT_DEPOSIT_RATE_MIN/MAX
SPRAY_PROFILE_SIGMA_FACTOR_MIN/MAX
```

### envs/custom_observations.py / envs/env_cfg.py

支持可选工艺参数观测：

```text
deposit rate
cone half angle
target standoff
spray profile sigma factor
```

默认保持旧观测兼容；只有设置 `PAINTING_ENABLE_PROCESS_OBS=1` 或使用相关训练参数时才启用。

## 轨迹生成器最新重点

文件：

```text
scripts/generate_block_waypoints.py
```

新增并已提交：

```text
--sweep_axis metadata|long_axis
```

含义：

- `metadata`：沿原始 `tangent_u` 横扫。
- `long_axis`：自动沿平板较长边横扫，较短边分行。

当前这一步是为“不同平板轨迹规划喷涂”服务的关键改动。

还新增或已存在的重要参数：

```text
--entry_hold_steps
--entry_home_steps
--auto_row_spacing
--target_overlap
--cone_half_angle_deg
--spray_time_scale
--final_exit_steps
--tail_spray_off_steps
```

生成轨迹时会自动备份旧文件到：

```text
data/blocks/<block>/_waypoint_backups/<timestamp>/
```

## 已生成的多平板轨迹

当前四个 `flat_shapes` 子块已经重新生成长轴扫描专家轨迹：

### var_00_wide

```text
rows=9
path_length=19.219m
sweep_swapped=False
raster_extent=(2.200, 1.150)
spray_on_steps=1688/1800
```

### var_01_tall

```text
rows=9
path_length=20.569m
sweep_swapped=True
raster_extent=(2.350, 1.150)
spray_on_steps=1693/1800
```

### var_02_small

```text
rows=11
path_length=15.257m
sweep_swapped=False
raster_extent=(1.450, 1.350)
spray_on_steps=1632/1800
```

### var_03_large

```text
rows=19
path_length=38.709m
sweep_swapped=False
raster_extent=(2.100, 2.100)
spray_on_steps=1687/1800
```

注意：

- `var_03_large` 在 1800 步内路径长达 38.7m，速度压力明显更大。
- 如果大板表现差，应优先考虑大板单独策略、延长 episode、分块喷涂、或重新规划行数/速度，而不是硬训。

## 当前推荐下一步

### 1. 新对话先展示 var_01_tall

先不要直接训练，先确认长轴扫描方向、姿态、覆盖是否明显合理：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_01_tall --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

观察重点：

- 是否沿长边扫描。
- 是否只覆盖一小段。
- 第二行开始是否明显偏移。
- 最后一两行是否仍然出现路径失灵。
- `Angle to normal` 是否能大多数时间维持在 2 deg 附近。

### 2. 如果 var_01_tall 展示合理，再做多平板 curriculum

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block flat_shapes --num_envs 8192 --max_iterations 40 --resume_path D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --log_dir logs\flat_shapes_long_axis_curriculum_v1 --paint_deposit_rate 0.058 --learning_rate 1e-5 --entropy_coef 0.0 --desired_kl 0.001 --clip_param 0.05 --num_learning_epochs 1 --num_mini_batches 16 --reset_action_noise_std 0.01 --reset_optimizer_state --headless
```

说明：

- 这个命令是保守微调，不是大幅 PPO 改策略。
- 目的是让已有好策略适应多种平板轨迹，而不是从坏分支继续探索。
- 如果出现 `invalid_spray=1.0` 或 episode 很短，应立即停止，不要继续训练该分支。

### 3. 训练后展示命令

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --log_dir logs\flat_shapes_long_axis_curriculum_v1\var_00_wide --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_01_tall --log_dir logs\flat_shapes_long_axis_curriculum_v1\var_01_tall --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_02_small --log_dir logs\flat_shapes_long_axis_curriculum_v1\var_02_small --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --log_dir logs\flat_shapes_long_axis_curriculum_v1\var_03_large --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

## 当前需要避免的方向

不要急着：

- 上曲面。
- 上孔洞。
- 做复杂分块拼图。
- 强化尾段角度惩罚。
- 单纯调 `paint_deposit_rate` 追求截图更好看。
- 从已经表现为 `invalid_spray=1.0` 的坏分支继续训练。

当前更合理的研究顺序：

1. 多种平板的专家轨迹方向、行数、速度、末端退出稳定。
2. 平板小扰动泛化。
3. 梯形、三角形等不同形状平板。
4. 曲面板材。
5. 孔洞/复杂边缘。
6. 分块边缘喷涂和整体拼图整合。

## 给下一个对话的提醒

如果用户发来截图和日志，优先判断：

- 是否从 `model_1277.pt` 或健康分支继续。
- `Episode_Termination/invalid_spray` 是否为 0。
- `Mean episode length` 是否接近 1800。
- 是专家轨迹问题，还是策略跟踪问题。
- 是否只是可视化参数导致观感变化。
- 不要把 `paint_deposit_rate=0.058` 当成最终真实喷枪参数。

当前主要矛盾仍然是轨迹工艺路径和不同平板泛化，不是单一奖励项不足。
