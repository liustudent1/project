# 5-DOF Spray Painting Project Handoff - 2026-06-08

## 当前目标

本项目正在搭建一个 5-DOF 无视觉喷涂系统，当前重点是先把单块动态平板 `test_part/sub_00_flat` 的 Isaac Lab 强化学习训练流程跑通。

当前阶段的具体目标：

- 喷枪局部 `+X` 作为真实喷涂方向。
- 使用真实 nozzle TCP，而不是 RayCaster 原点，进行奖励、观测、碰撞和可视化计算。
- 在平板上执行完整、连续、均匀的栅格喷涂轨迹。
- 喷枪保持接近垂直板面和稳定靶距。
- 喷枪开关符合工艺：板内喷涂段开枪，边缘外换行/掉头段关枪。
- play 展示使用漆膜热力图，能直观看到漏喷、过喷和覆盖不均。
- 后续再扩展到真实点云、多块分割、局部专家库、全局缝合和实机轨迹导出。

## 已完成

### 坐标和运动学

- 统一了项目坐标和 TCP 约定：
  - `Link_5` / RayCaster 视为坐标系 6。
  - 真实喷枪口为坐标系 8。
  - 喷枪局部 `+X` 是喷涂方向。
  - `surface_normal` 表示期望喷涂方向。
  - `surface_outward_normal` 表示几何外法向。
- 统一了 5-DOF 龙门机械臂运动学：
  - 三个移动副：`move1/move2/move3`。
  - 两个转动副：`rotate1/rotate2`。
  - 当前 Isaac/USD 正向移动与用户设想方向存在符号映射，已在 `gantry_kinematics.py` 中集中处理。
- 奖励、观测、碰撞和 play 可视化尽量统一使用 nozzle TCP。

### 动态块和资产

- 动态块 `test_part/sub_00_flat` 已迁移到统一 `block_info.json` 字段结构。
- 原 Poisson 重建造成的破碎板材已替换为 clean slab。
- 当前 clean slab 显示厚度约 `0.05m`。
- 已重新生成：
  - `block_local.obj`
  - `block_local.usd`
  - `optimized_aco_waypoints.pt`
  - `expert_trajectory.pt`

### 航点和专家轨迹

当前专家轨迹为平板双向平行扫描：

- `scan_mode=bidirectional`
- `rows=18`
- `steps=1800`
- `row_spacing≈0.100m`
- `spray_on_steps=1604/1800`
- `path_length≈34.308m`

专家轨迹检查结果：

- `expert_trajectory.pt` shape 为 `(1800, 5)`。
- 所有关节均在当前限制内。
- 当前专家轨迹没有关节超限警告。

### 训练和展示

- 默认训练并行环境数已改为 `8192`。
- 用户机器在 `8192` 下 GPU 利用率约 80%，性能较合适。
- 不建议继续上 `16384`，因为峰值资源使用可能不稳定。
- play 脚本支持自动选择最新动态块和最新模型。
- play 默认显示漆膜热力图：
  - 蓝/青偏薄；
  - 黄接近目标；
  - 红偏厚。

### 权限

以下 Isaac Lab 命令前缀已授权，后续可直接运行：

- `D:\IsaacLab\isaaclab.bat -p scripts\train.py`
- `D:\IsaacLab\isaaclab.bat -p scripts\play.py`
- `D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py`
- `D:\IsaacLab\isaaclab.bat -p scripts\diagnose_coordinates.py`
- `D:\IsaacLab\isaaclab.bat -p scripts\diagnose_kinematics.py`
- `D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py`

项目外写文件、系统级操作、安装依赖和危险操作仍需用户确认。

## 修改文件

主要修改过的文件：

- `envs/gantry_kinematics.py`
  - 统一 5-DOF 运动学、TCP、关节正负号、专家轨迹反解。
- `envs/surface_metadata.py`
  - 统一静态/动态表面元数据、表面中心、法向、切向、投影计算。
- `envs/env_cfg.py`
  - 场景、观测、奖励、终止条件、动态块加载、episode 时长、Reward Manager 配置。
- `envs/custom_rewards.py`
  - 覆盖、靶距、姿态、路径、关节轨迹、动作模仿、工艺执行、无效喷涂惩罚。
- `envs/custom_observations.py`
  - `spray_plan`、`expert_action`、轨迹误差、look-ahead 等观测。
- `envs/custom_events.py`
  - reset 到专家轨迹、碰撞终止、无效喷涂终止和 grace steps。
- `envs/custom_actions.py`
  - 6 维动作：前 5 维关节增量，第 6 维喷枪开关；保存 `policy_actions` 给奖励使用。
- `scripts/train.py`
  - 默认 `num_envs=8192`；关闭随机 episode 时间初始化；支持动态块训练、续训、日志选择。
- `scripts/play.py`
  - 自动选择最新动态块和最新模型；默认热力图展示；play 回合正常 reset。
- `scripts/generate_block_waypoints.py`
  - 生成动态块栅格航点、`spray_mask`、`expert_trajectory.pt`。
- `scripts/generate_clean_block_mesh.py`
  - 从 `block_info.json` 生成干净薄板 OBJ。
- `scripts/smoke_dynamic_block.py`
  - 动态块 smoke test，加载 USD、waypoints、expert trajectory、奖励项。
- `vision/convert_obj_to_usd.py`
  - OBJ 转 USD，使用 Isaac Lab MeshConverter。

主要数据文件：

- `data/blocks/test_part/sub_00_flat/block_info.json`
- `data/blocks/test_part/sub_00_flat/block_local.obj`
- `data/blocks/test_part/sub_00_flat/block_local.usd`
- `data/blocks/test_part/sub_00_flat/optimized_aco_waypoints.pt`
- `data/blocks/test_part/sub_00_flat/expert_trajectory.pt`

## 当前问题

当前程序可以训练和展示，但策略质量仍未达标。

最近一轮问题：

- 策略只在最开始喷一点，然后关枪或横扫。
- 板材大面积未覆盖。
- 出现明显骗分：
  - `expert_action_imitation` 曾经很高；
  - 但 `paint_coverage`、`joint_trajectory_tracking`、`path_tracking` 很低。
- 策略学会了“安全地不喷”或“动作局部像专家”，但没有稳定完成完整喷涂任务。

最近一轮训练日志关键指标：

```text
path_tracking: 33.3764
joint_trajectory_tracking: 2.9236
expert_action_imitation: 552.4780
paint_coverage: 2.3218
film_uniformity: -2.7583
spray_trigger_guidance: 15.6778
invalid_spray: -10.0299
time_out: 0.8867
invalid_spray termination: 0.1133
```

基于该结果，已做最新修正：

- `expert_action_imitation` 不再包含喷枪开关部分，只保留低权重关节动作辅助。
- `expert_action_imitation` 权重从 `600` 降到 `150`。
- 新增 `process_execution` 奖励。
- `path_tracking`、`joint_trajectory_tracking`、`paint_coverage`、`spray_trigger_guidance` 权重提高。
- `standoff_stability` 和 `spray_alignment` 权重降低，避免“垂直但不喷”骗分。

当前 Reward Manager 为 13 项：

```text
path_tracking             weight=2500
joint_trajectory_tracking weight=1500
expert_action_imitation   weight=150
paint_coverage            weight=400
process_execution         weight=800
standoff_stability        weight=80
spray_alignment           weight=100
film_uniformity           weight=300
spray_trigger_guidance    weight=600
energy_penalty            weight=0.5
collision_death           weight=1
invalid_spray             weight=1
action_smoothing          weight=-0.02
```

当前观测维度：

```text
policy shape = 87
```

常见 warning：

- `Warp CUDA error: Failed to get driver entry point 'cuDeviceGetUuid'`
- `omni.isaac.dynamic_control is deprecated`
- `PCIe link width current and maximum don't match`

这些目前不阻断训练。

## 下一步

### 立即下一步

重新 fresh 训练 300 轮，验证最新奖励结构是否修复骗分。

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block test_part/sub_00_flat --num_envs 8192 --max_iterations 300 --headless
```

不要只看总 reward，重点看：

```text
Episode_Reward/paint_coverage
Episode_Reward/process_execution
Episode_Reward/path_tracking
Episode_Reward/joint_trajectory_tracking
Episode_Reward/spray_trigger_guidance
Episode_Reward/film_uniformity
Episode_Termination/invalid_spray
```

play 检查：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py
```

观察是否从“只喷一点”变成多行栅格覆盖。

### 如果仍然失败

不要继续单纯增加训练轮数，优先考虑：

- 引入更强的行为克隆/监督预训练。
- 把专家轨迹作为低层控制器，PPO 只学习局部修正。
- 做 curriculum：
  - 小板材；
  - 短轨迹；
  - 少行扫描；
  - 再逐步扩大到完整板材。
- 分阶段训练：
  1. 只训练轨迹/关节跟踪；
  2. 再训练喷枪开关；
  3. 最后加入漆膜覆盖和均匀度。
- 检查 `expert_action` 观测与 `policy_actions` 的尺度是否仍然造成可骗分。

## 重要决策

- `surface_normal` 统一表示期望喷涂方向，不表示几何外法向。
- 喷枪真实喷涂方向是局部 `+X`。
- 奖励、观测、碰撞和可视化尽量用 nozzle TCP。
- RayCaster 只作为传感器和距离辅助，不应再直接当喷枪口。
- 平板测试阶段使用 clean slab，不使用破碎 Poisson 网格。
- 平板轨迹使用 `bidirectional`，板内喷涂，边缘外换行/掉头。
- 训练正式配置使用 `8192` envs。
- 不建议继续增加到 `16384`。
- 当前 episode 长度为 `36s`，对应约 `1800` 环境步。
- 旧模型是否可续训取决于是否改变观测维度：
  - 如果观测维度变化，必须 fresh。
  - 当前观测维度为 `87`。
- 目前最大瓶颈不是程序链路，而是策略利用奖励漏洞，没有完成完整喷涂工艺。

## 常用命令

重新生成薄板：

```powershell
python scripts\generate_clean_block_mesh.py --block test_part/sub_00_flat --thickness 0.05
```

OBJ 转 USD：

```powershell
D:\IsaacLab\isaaclab.bat -p vision\convert_obj_to_usd.py --block test_part/sub_00_flat --headless
```

重新生成航点和专家轨迹：

```powershell
python scripts\generate_block_waypoints.py --block test_part/sub_00_flat
```

短 smoke test：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\smoke_dynamic_block.py --block test_part/sub_00_flat --num_envs 2 --steps 3 --headless
```

训练：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\train.py --block test_part/sub_00_flat --num_envs 8192 --max_iterations 300 --headless
```

展示：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py
```

## 备份

早期完整项目备份：

```text
D:\代码备份\arm_project_before_codex_20260604_105949.zip
```

