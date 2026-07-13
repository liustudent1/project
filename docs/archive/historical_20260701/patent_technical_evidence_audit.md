# 专利技术证据审计报告

审计日期：2026-06-29  
当前 Git 提交：`6e293b1 docs: add large plate criteria addendum`  
当前工作区状态：存在未提交修改和未跟踪文件，本报告基于当前工作区只读快照形成。  
专利初稿题目：《一种基于多通道专家引导与喷涂质量反馈的机器人强化学习控制方法及系统》

## 1. 执行摘要

【代码确认】项目已经实现基于 Isaac Lab / rsl_rl PPO 的喷涂机器人强化学习环境，包含 5 个关节增量控制量和 1 个喷枪开关动作量。喷枪开关不是单纯显示变量，而是第 6 维策略动作，阈值为 `> 0.0`，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:22) 和 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:136)。

【代码确认】项目已经实现多通道专家引导：末端 waypoint、表面法向、喷枪开关 mask、关节专家轨迹、专家相对动作 hint、路径误差观测、look-ahead 轨迹观测，见 [scripts/train.py](D:/arm_project/scripts/train.py:239)、[scripts/train.py](D:/arm_project/scripts/train.py:263)、[envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:43)、[envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:98)。

【代码确认】项目已经实现喷涂质量反馈，包括覆盖、重复喷涂/过喷、漆膜均匀性、法向夹角、靶距、喷幅越界、开关枪时机、速度和平滑性等。奖励函数集中在 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:276)，可视化指标集中在 [scripts/play.py](D:/arm_project/scripts/play.py:497)。

【日志/模型确认】两个稳定模型 `model_1248.pt` 和 `model_1277.pt` 存在，checkpoint 内仅确认包含 `model_state_dict`、`optimizer_state_dict`、`iter`、`infos`，其中 `infos=None`。日志目录仅见 TensorBoard event 文件和 checkpoint，未见完整训练命令、环境配置、轨迹文件哈希或 reward 权重快照。因此这两个旧模型目前无法完整复现。

【尚未实现或无法确认】未发现自动训练阶段切换、根据质量指标自动调整奖励权重、失稳后自动进入 recovery mode 的代码机制。`recover`、`safe_continue` 更像人工实验命名或人工从 checkpoint 继续训练，不能作为自动恢复机制宣称。

## 2. 已实现技术清单

【代码确认】

- PPO 喷涂机器人训练入口：[scripts/train.py](D:/arm_project/scripts/train.py:179)。
- Isaac Lab ManagerBasedRLEnv 环境配置：[envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:451)。
- 6 维动作空间：5 维关节增量 + 1 维喷枪开关：[envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:22)。
- 喷枪开关独立策略输出，阈值 `control_actions[:, 5] > 0.0`：[envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:136)。
- 末端路径专家、法向、喷枪 mask 加载：[scripts/train.py](D:/arm_project/scripts/train.py:239)。
- 关节专家轨迹加载：[scripts/train.py](D:/arm_project/scripts/train.py:263)。
- 喷枪开关计划观测：[envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:43)。
- 专家相对动作观测，含喷枪开关期望值：[envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:98)。
- 漆膜网格、覆盖、过喷、均匀性奖励：[envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:404)。
- Spray Metrics UI：[scripts/play.py](D:/arm_project/scripts/play.py:543)。
- 平面和低曲率圆柱面统一表面元数据接口：[envs/surface_metadata.py](D:/arm_project/envs/surface_metadata.py:190)。
- 低曲率圆柱面课程生成脚本：[scripts/generate_curved_surface_course.py](D:/arm_project/scripts/generate_curved_surface_course.py:67)。

## 3. 部分实现技术清单

【代码确认】

- 曲面迁移：已实现圆柱面参数化课程、局部法向、曲率、边界距离和目标速度数据，但当前仅确认低曲率圆柱面实验性课程，不等于任意复杂曲面或实际点云零件规划完成，见 [scripts/generate_curved_surface_course.py](D:/arm_project/scripts/generate_curved_surface_course.py:29) 和 [envs/surface_metadata.py](D:/arm_project/envs/surface_metadata.py:117)。
- 工艺参数观测：`spray_process_parameters` 可选启用，会改变观测维度，见 [envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:59)。
- 几何状态观测：`surface_geometry_state` 可选启用，包含法向、曲率、边界距离、目标速度和区域类型，见 [envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:141)。
- TCP 速度奖励已实现，但默认权重为 `0.0`，只有命令行设置 `--tcp_speed_weight` 才参与训练，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:203)。
- 专家动作 blend 已实现为课程辅助，但不是最终策略自主输出的证据；配置为 `PAINTING_EXPERT_ACTION_BLEND`，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:84)。
- Spray Metrics 目前是 UI 展示数据，未确认存在批量 CSV/JSON 导出接口。

## 4. 尚未实现技术清单

【尚未实现或无法确认】

- 未确认自动 reward schedule、reward annealing、adaptive reward weight。
- 未确认根据覆盖率、过喷率、法向夹角或靶距自动进入恢复状态。
- 未确认真实工业喷枪标定；`paint_deposit_rate=0.058/0.075` 属于当前仿真参数或展示参数。
- 未确认实物机器人实验。
- 未确认任意复杂零件、孔洞、折边、点云输入的完整规划链路。
- 未确认批量 play 后自动导出 CSV/JSON 指标。
- 未确认 `model_1248.pt` 和 `model_1277.pt` 的完整原始训练命令、轨迹哈希、代码版本和随机种子快照。

## 5. 奖励函数明细表

配置优先级：【代码确认】当前项目的优先级可概括为：代码默认值和 `env_cfg.py` 默认配置 -> block/动态工件配置 -> `scripts/train.py` 命令行参数写入环境变量或覆盖 `env_cfg` -> checkpoint 只提供策略/优化器状态，不保存当前确认到的完整环境配置。play 回放同样会加载当前 block 目录下的 waypoint 和 expert trajectory。

| 中文名称 | 代码函数 | 配置项 | 默认权重 | 公式/伪公式 | 输入物理含义 | 性质 | 启用条件 | 证据 |
|---|---|---|---:|---|---|---|---|---|
| 末端路径跟踪 | `reward_path_tracking` | `path_tracking` | 4500.0 | `exp(-8*d) * late_weight - tail*relu(d-0.14)*1.2` | 当前喷枪 TCP 与专家末端位置距离 `d` | 正奖励兼尾段惩罚 | 存在 `expert_positions` | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:276), [env_cfg.py](D:/arm_project/envs/env_cfg.py:149) |
| 关节轨迹跟踪 | `reward_joint_trajectory_tracking` | `joint_trajectory_tracking` | 4500.0 | 关节误差按容差归一，`exp(-mse)*late_weight` | 5 关节当前位置与专家关节目标 | 正奖励兼尾段惩罚 | 存在 `trajectory_tensor` | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:293), [env_cfg.py](D:/arm_project/envs/env_cfg.py:154) |
| 专家姿态/腕部跟踪 | `reward_rotary_trajectory_tracking` | `rotary_trajectory_tracking` | 3000.0 | rotate1/rotate2 误差归一，`exp(-mse)*late_weight` | 末端两旋转关节姿态 | 正奖励兼尾段惩罚 | 存在 `trajectory_tensor` | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:316), [env_cfg.py](D:/arm_project/envs/env_cfg.py:159) |
| 专家动作模仿 | `reward_expert_action_imitation` | `expert_action_imitation` | 1200.0，可由 `PAINTING_EXPERT_ACTION_WEIGHT` 覆盖 | `0.75*joint_score + 0.25*spray_score` | 策略动作与下一步专家相对关节动作、专家开关动作 | 正奖励 | 存在 `policy_actions` 和专家轨迹 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:338), [env_cfg.py](D:/arm_project/envs/env_cfg.py:164) |
| 工艺执行 | `reward_process_execution` | `process_execution` | 1000.0 | 按 desired_on、near_path、effective_on、安全靶距、对齐加分；错误开枪/无效/尾段偏差扣分 | 专家开关、喷枪命令、有效喷涂、靶距、法向对齐 | 混合 | 存在专家位置、mask 和喷枪状态 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:363), [env_cfg.py](D:/arm_project/envs/env_cfg.py:180) |
| 覆盖率/沉积反馈 | `reward_paint_coverage` | `paint_coverage` | 150.0 | 更新 `paint_grid`；fresh_gain 加分，overpaint/hotspot/repaint/越界扣分，局部奖励截断 `[-6,18]` | 喷幅投影、漆膜厚度、靶距、速度、边界距离 | 混合 | 有喷枪动作；有效喷涂才沉积 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:404), [env_cfg.py](D:/arm_project/envs/env_cfg.py:175) |
| 喷枪轴线与法向对齐 | `reward_spray_alignment` | `spray_alignment` | 250.0，可由 `PAINTING_SPRAY_ALIGNMENT_WEIGHT` 覆盖 | 垂直 bonus，角度误差平方惩罚，严重误差和背向惩罚 | 喷枪轴线与局部表面法向余弦 | 混合 | 总是可计算 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:535), [env_cfg.py](D:/arm_project/envs/env_cfg.py:198) |
| 漆膜均匀性 | `reward_film_uniformity` | `film_uniformity` | 180.0 | `coverage -0.28*std -0.12*underpaint -0.75*overpaint -0.55*heavy_overpaint`，截断 `[-0.5,1]` | 全局漆膜网格 | 混合 | 存在 `paint_grid` | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:560), [env_cfg.py](D:/arm_project/envs/env_cfg.py:208) |
| 喷枪开关引导 | `reward_spray_trigger_guidance` | `spray_trigger_guidance` | 1600.0 | desired_on 时开枪/有效喷涂加分，漏开/无效/该关时开枪扣分 | 专家 `spray_mask` 与策略开关命令 | 混合 | 存在 `expert_spray_mask` | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:576), [env_cfg.py](D:/arm_project/envs/env_cfg.py:212) |
| 靶距稳定 | `reward_standoff` | `standoff_stability` | 120.0 | `exp(-(dist-0.35)^2/(2*0.1^2)) - hot_wall - danger_wall` | 喷枪到表面有符号距离 | 混合 | RayCaster/表面距离可用 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:617), [env_cfg.py](D:/arm_project/envs/env_cfg.py:189) |
| TCP 速度跟踪 | `reward_tcp_speed_tracking` | `tcp_speed_tracking` | 0.0，可由 `PAINTING_TCP_SPEED_WEIGHT` 覆盖 | 对实际速度与目标速度相对误差给 `exp` 分，过慢/过快扣分 | 喷枪 TCP 速度与专家目标速度 | 混合 | 权重非零且专家位置存在 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:647), [env_cfg.py](D:/arm_project/envs/env_cfg.py:203) |
| 能耗惩罚 | `penalty_energy` | `energy_penalty` | 0.5，函数本身返回负值 | `-sum(joint_vel^2)` | 关节速度平方和 | 惩罚 | 总是 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:694), [env_cfg.py](D:/arm_project/envs/env_cfg.py:221) |
| 碰撞/近板惩罚 | `penalty_collision_death` | `collision_death` | 1.0 | 距离 `<0.02m` 强扣，`<0.18m` 近距离扣分 | 喷枪到表面距离 | 惩罚 | 总是 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:703), [env_cfg.py](D:/arm_project/envs/env_cfg.py:231) |
| 无效喷涂惩罚 | `penalty_invalid_spray` | `invalid_spray` | 1.0 | 开枪但投影无效：`-(80+30*far_factor)` | 喷枪开关、投影是否落在有效工件范围 | 惩罚 | 有喷枪动作 | [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:712), [env_cfg.py](D:/arm_project/envs/env_cfg.py:236) |
| 动作平滑 | Isaac Lab `mdp.action_rate_l2` | `action_smoothing` | -0.02 | 动作变化 L2 惩罚 | 相邻动作变化 | 惩罚 | 总是 | [env_cfg.py](D:/arm_project/envs/env_cfg.py:244) |

【配置确认】喷涂沉积常量包括 `TARGET_PAINT_THICKNESS=1.0`、`OVERPAINT_START=0.85`、默认 `PAINT_DEPOSIT_RATE=0.075`，可由环境变量/命令行覆盖，见 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:20) 和 [scripts/train.py](D:/arm_project/scripts/train.py:115)。

## 6. 两个稳定模型的参数追溯

| 模型 | checkpoint 路径 | 日志目录 | checkpoint 内容 | iter | 可确认配置 | 无法确认项 | 复现判断 |
|---|---|---|---|---:|---|---|---|
| `model_1248.pt` | `D:\arm_project\logs\shape_00_wide_angle_recover\model_1248.pt` | `logs\shape_00_wide_angle_recover` | `model_state_dict`、`optimizer_state_dict`、`iter`、`infos=None` | 1248 | 日志目录含 TensorBoard event、`model_1200.pt`、`model_1248.pt` | 原始命令、reward 权重快照、轨迹生成命令、轨迹哈希、随机种子、代码 dirty 状态 | 无法完整复现 |
| `model_1277.pt` | `D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt` | `logs\shape_00_wide_safe_continue` | `model_state_dict`、`optimizer_state_dict`、`iter`、`infos=None` | 1277 | 日志目录含 TensorBoard event、`model_1250.pt`、`model_1277.pt` | 原始命令、reward 权重快照、轨迹生成命令、轨迹哈希、随机种子、代码 dirty 状态 | 无法完整复现 |

【日志/模型确认】两个 checkpoint 均真实存在。读取结果显示 `infos=None`，因此 checkpoint 本身未保存可审计的训练参数快照。

【代码确认】play/train 运行时会按 block 加载当前 `optimized_aco_waypoints.pt` 和 `expert_trajectory.pt`，见 [scripts/train.py](D:/arm_project/scripts/train.py:231)、[scripts/train.py](D:/arm_project/scripts/train.py:268)。因此旧 checkpoint 与当前轨迹文件不是强绑定保存；当前轨迹文件变化会改变旧模型回放输入。

【配置确认】当前 `data\blocks\flat_shapes\var_00_wide` 存在 `optimized_aco_waypoints.pt`，形状为 `positions/normals/surface_points=(1800,3)`、`spray_mask=(1800,)`，`expert_trajectory.pt=(1800,5)`。但这只是当前文件状态，不能证明它就是 `model_1248.pt` 或 `model_1277.pt` 原始训练时的文件。

## 7. 失败实验及修复记录

| 问题 | 证据来源 | 失败现象 | 参数/原因 | 修复或后续处理 | 状态 |
|---|---|---|---|---|---|
| 过强尾段角度惩罚 | [docs/handoff_summary_20260612_shape_wide.md](D:/arm_project/docs/handoff_summary_20260612_shape_wide.md:45) | `invalid_spray=1.0`、episode 很短、只喷小段 | 尾段额外角度目标过强 | 移除 `TAIL_TARGET_ALIGNMENT_COS`、`tail_angle_error`，回到稳定参数 | 文档确认 |
| 坏分支退化 | [docs/handoff_summary_20260615_shape_wide.md](D:/arm_project/docs/handoff_summary_20260615_shape_wide.md:40) | 只喷小段、关枪不喷、episode 很短 | 多个 rows/final_exit/soft_angle 分支 | 不再续训坏分支，回到 `model_1277.pt` 或 `model_1248.pt` | 文档确认 |
| checkpoint 与专家轨迹不匹配 | [docs/handoff_summary_20260615_shape_wide.md](D:/arm_project/docs/handoff_summary_20260615_shape_wide.md:16) | 同一 checkpoint 在不同轨迹文件下表现变化 | play 会加载当前 block 下 waypoint 和 expert trajectory | 后续要求同时记录 checkpoint、轨迹命令、展示命令、截图指标 | 文档确认 |
| 大板专家轨迹 4 度偏角 | [docs/handoff_summary_20260618_large_plate_terminal.md](D:/arm_project/docs/handoff_summary_20260618_large_plate_terminal.md:52) | 法向夹角约 4 度 | `normal_to_rotary_joints()` 在近竖直法向时替换 yaw | 修正 yaw 奇异处理；诊断显示专家角度 0 度 | 文档确认 |
| 行端/末端局部堆漆 | [docs/handoff_summary_20260618_large_plate_terminal.md](D:/arm_project/docs/handoff_summary_20260618_large_plate_terminal.md:175) | 最后一行和倒数几行黄斑，`Max film≈1.08` | 策略执行局部低速，沉积按 step 积累 | 建议速度归一沉积、端点速度诊断、边界 pass | 部分处理 |
| 曲面 stage-1 早停 | [docs/handoff_summary_20260624_low_curvature_cylinder.md](D:/arm_project/docs/handoff_summary_20260624_low_curvature_cylinder.md:112) | `invalid_spray=1.0`，平均长度约 1494/3000，覆盖约 27% | 直接曲面迁移导致提前终止 | 暖启动阶段禁用 hard invalid termination，保留惩罚 | 文档确认 |
| 曲面低速局部喷涂 | [docs/handoff_summary_20260624_low_curvature_cylinder.md](D:/arm_project/docs/handoff_summary_20260624_low_curvature_cylinder.md:151) | 完成 3000 步但 TCP 速度约 0.009 m/s，仅局部喷涂 | 策略学到局部有效慢喷 | 增加 TCP 速度奖励、teacher-forced residual learning | 部分处理 |
| 曲面专家过密导致过喷 | [docs/handoff_summary_20260624_low_curvature_cylinder.md](D:/arm_project/docs/handoff_summary_20260624_low_curvature_cylinder.md:204) | 教师回放 `Overpaint≈36%`、`P90/P10≈2.13` | 14 行曲面行距约 0.092m，相对喷幅重叠过多 | 生成 rows10/target speed 新课程 | 文档确认 |

## 8. 专家轨迹数据链

【代码确认】数据链如下：

1. 工件几何：动态 block 读取 `data/blocks/<block>/block_info.json` 和 `block_local.usd`，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:47)、[envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:289)。
2. 表面元数据：`surface_metadata_from_block_info()` 标准化平面/圆柱面几何，见 [envs/surface_metadata.py](D:/arm_project/envs/surface_metadata.py:66)。
3. waypoint 生成：平面使用 [scripts/generate_block_waypoints.py](D:/arm_project/scripts/generate_block_waypoints.py:294)，曲面使用 [scripts/generate_curved_surface_course.py](D:/arm_project/scripts/generate_curved_surface_course.py:67)。
4. 输出 waypoint：`optimized_aco_waypoints.pt` 保存 `positions`、`normals`、`surface_points`、`spray_mask` 等，平面保存见 [scripts/generate_block_waypoints.py](D:/arm_project/scripts/generate_block_waypoints.py:601)，曲面保存见 [scripts/generate_curved_surface_course.py](D:/arm_project/scripts/generate_curved_surface_course.py:311)。
5. 逆运动学：`surface_targets_to_joints()` 将目标表面点、法向和 standoff 转成 5 关节专家轨迹，见 [envs/gantry_kinematics.py](D:/arm_project/envs/gantry_kinematics.py:218)。
6. 输出关节轨迹：`expert_trajectory.pt`，平面保存见 [scripts/generate_block_waypoints.py](D:/arm_project/scripts/generate_block_waypoints.py:643)，曲面保存见 [scripts/generate_curved_surface_course.py](D:/arm_project/scripts/generate_curved_surface_course.py:312)。
7. 训练加载 waypoint：`attach_waypoints()`，见 [scripts/train.py](D:/arm_project/scripts/train.py:239)。
8. 训练加载关节专家轨迹：`attach_rsi_trajectories()`，见 [scripts/train.py](D:/arm_project/scripts/train.py:263)。
9. 奖励/观测使用：路径、关节、姿态、开关、漆膜奖励使用上述张量，见 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:276) 和 [envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:43)。
10. checkpoint：PPO 保存策略和优化器状态，不确认保存轨迹文件版本。
11. play 回放：加载 checkpoint，同时按 block 重新加载当前 waypoint/trajectory。

【配置确认】当前数据维度示例：

- `flat_shapes/var_00_wide`: `positions/normals/surface_points=(1800,3)`，`spray_mask=(1800,)`，`expert_trajectory=(1800,5)`。
- `flat_shapes/var_03_large`: `positions/normals/surface_points=(2400,3)`，`spray_mask=(2400,)`，`expert_trajectory=(2400,5)`。
- `curved_surfaces/cylinder_r4_low`: `positions/normals/surface_points=(3000,3)`，`spray_mask=(3000,)`，`principal_curvatures=(3000,2)`，`boundary_distance=(3000,)`，`target_speed=(3000,)`，`region_type=(3000,)`，`expert_trajectory=(3000,5)`。

【尚未实现或无法确认】未确认 waypoint/checkpoint 之间保存哈希绑定。轨迹文件变化会导致旧模型回放变化。

## 9. Spray Metrics 定义

| 指标 | 定义 | 阈值/区域 | 是否参与奖励 | 证据 |
|---|---|---|---|---|
| `Painted` 覆盖率 | `grid > 0.25` 的单元比例 | 全 paint grid | 间接；奖励用 `paint_grid` | [scripts/play.py](D:/arm_project/scripts/play.py:503) |
| `Overpaint` 过喷率 | `grid > 1.25` 的单元比例 | 全 paint grid | 间接；奖励惩罚 overpaint | [scripts/play.py](D:/arm_project/scripts/play.py:504), [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:513) |
| `Mean film` 平均漆膜 | `grid.mean()` | 全 paint grid | 间接 | [scripts/play.py](D:/arm_project/scripts/play.py:505) |
| `Max film` 最大漆膜 | `grid.max()` | 全 paint grid | 间接 | [scripts/play.py](D:/arm_project/scripts/play.py:506) |
| `Missed` 漏喷 | `grid < 0.25` | 全 paint grid | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:508) |
| `Thin` 薄膜 | `0.01 < grid < 0.25` | 全 paint grid | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:509) |
| `Target band` | `0.75 <= grid <= 1.25` | 全 paint grid | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:510) |
| `Edge missed` | 边界 8% 区域中 `grid < 0.25` | 边界 mask | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:511) |
| `Painted CV` | 已喷单元标准差/均值 | `grid > 0.25` | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:520) |
| `P90/P10` | 已喷单元 90% 分位 / 10% 分位 | `grid > 0.25` | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:524) |
| `Median band` | 已喷单元落在中位数 ±20% 的比例 | `grid > 0.25` | 显示 | [scripts/play.py](D:/arm_project/scripts/play.py:528) |
| `Angle to normal` | 喷枪轴线与表面法向夹角 | 局部表面 | 奖励参与 | [scripts/play.py](D:/arm_project/scripts/play.py:553), [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:535) |
| `Standoff` | 喷枪到表面距离 | 局部表面 | 奖励参与 | [scripts/play.py](D:/arm_project/scripts/play.py:554), [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:617) |
| `Spray` | `ON/OFF/CMD_INVALID` | 当前步 | 奖励参与 | [scripts/play.py](D:/arm_project/scripts/play.py:547) |
| `Footprint outside` | 喷幅越界比例/状态 | 当前喷幅投影 | 奖励参与 | [scripts/play.py](D:/arm_project/scripts/play.py:561), [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:445) |
| `TCP speed` | 当前 TCP 速度 | 当前步 | 可选奖励参与 | [scripts/play.py](D:/arm_project/scripts/play.py:555), [custom_rewards.py](D:/arm_project/envs/custom_rewards.py:647) |
| `Curvature` | 局部曲率 | 当前表面 | 观测/显示 | [scripts/play.py](D:/arm_project/scripts/play.py:556), [envs/surface_metadata.py](D:/arm_project/envs/surface_metadata.py:253) |

【代码确认】热力图颜色由 `_color_from_thickness()` 将漆膜厚度映射到颜色，热力图点来自 `paint_grid`，见 [scripts/play.py](D:/arm_project/scripts/play.py:326)、[scripts/play.py](D:/arm_project/scripts/play.py:337)。

【尚未实现或无法确认】未发现 Spray Metrics 自动导出 CSV/JSON 的代码。当前主要是 UI 显示和 TensorBoard reward 项。

## 10. 喷枪开关控制现状

【代码确认】喷枪开关属于组合机制：

- PPO 策略直接输出第 6 维动作，`action_dim=6`，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:22)。
- 开关阈值为 `control_actions[:, 5] > 0.0`，原始命令保存为 `env.spray_command`，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:136)。
- 专家开关序列来自 `optimized_aco_waypoints.pt` 中的 `spray_mask`，训练加载为 `env.expert_spray_mask`，见 [scripts/train.py](D:/arm_project/scripts/train.py:247)。
- 专家 mask 进入观测：当前、未来 5 步、未来 15 步开关计划，见 [envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:43)。
- 专家 mask 进入奖励：`reward_spray_trigger_guidance`，见 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:576)。
- `_effective_spray_state()` 会根据投影、靶距、法向对齐等计算有效喷涂，并将 `env.spray_effective_trigger` 和 `env.spray_trigger` 设为有效状态，见 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:172) 和 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:190)。因此需区分 raw command 与 effective spray。
- 无效喷涂惩罚见 [envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:712)，无效喷涂终止条件见 [envs/custom_events.py](D:/arm_project/envs/custom_events.py:28) 和 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:426)。

【尚未实现或无法确认】不能说喷枪开关完全由专家 mask 强制控制。更准确表述是：策略独立输出喷枪开关，专家 mask 通过观测和奖励引导，并由有效喷涂判定约束。

## 11. 阶段切换/恢复机制现状

【代码确认】

- 支持从 checkpoint 恢复训练：`--resume_path` 和 `runner.load()`，见 [scripts/train.py](D:/arm_project/scripts/train.py:579)、[scripts/train.py](D:/arm_project/scripts/train.py:790)。
- 支持旧观测维度 checkpoint 扩展：`--expand_observation_resume`，见 [scripts/train.py](D:/arm_project/scripts/train.py:103)、[scripts/train.py](D:/arm_project/scripts/train.py:792)。
- 支持多子块顺序 curriculum：检测 `global_meta.json` 后逐子模块训练并把上一阶段 checkpoint 作为下一阶段 resume，见 [scripts/train.py](D:/arm_project/scripts/train.py:648)、[scripts/train.py](D:/arm_project/scripts/train.py:684)。
- 支持轨迹相位推进 `--enable_phase_tracking` 和 stall 限制，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:41)、[scripts/train.py](D:/arm_project/scripts/train.py:140)。

【尚未实现或无法确认】

- 未发现根据覆盖率、过喷率、法向夹角或靶距自动切换 reward 权重的代码。
- 未发现自动 recovery mode 状态机。
- `shape_00_wide_angle_recover`、`shape_00_wide_safe_continue`、`curve_cylinder_r4_warmstart_v2` 等名称不能作为自动恢复机制证据。

## 12. PPO 和环境配置

【代码确认】

- PPO 库：`rsl_rl.runners.OnPolicyRunner`，见 [scripts/train.py](D:/arm_project/scripts/train.py:179)。
- Policy：`ActorCritic`，actor/critic hidden dims `[256,128,128]`，activation `elu`，初始噪声 `1.0`，见 [scripts/train.py](D:/arm_project/scripts/train.py:203)。
- PPO 默认参数：`learning_rate=2e-4`、`entropy_coef=0.001`、`desired_kl=0.01`、`clip_param=0.2`、`num_learning_epochs=5`、`num_mini_batches=8`、`gamma=0.99`、`lam=0.95`、`max_grad_norm=1.0`，见 [scripts/train.py](D:/arm_project/scripts/train.py:184)、[scripts/train.py](D:/arm_project/scripts/train.py:213)。
- rollout：`num_steps_per_env=100`，`max_iterations=1500`，`seed=42`，`empirical_normalization=False`，见 [scripts/train.py](D:/arm_project/scripts/train.py:191)。
- 动作空间：6 维，5 关节增量 + 喷枪开关，`scale=0.02`，见 [envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:22)、[envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:150)。
- 观测空间当前默认项：关节状态、雷达/距离与局部偏移、漆膜 minimap、喷枪开关计划、专家动作、look-ahead、tracking error、previous action；可选 process params 和 surface geometry，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:98)。
- 终止条件：time out、collision、invalid spray，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:416)。
- 仿真时间步：`sim.dt=0.01`、`decimation=2`，控制步长约 `0.02s`，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:454)。
- 默认 episode 长度：`36.0s`，可由 `--episode_length_s` 覆盖，见 [envs/env_cfg.py](D:/arm_project/envs/env_cfg.py:451)、[scripts/train.py](D:/arm_project/scripts/train.py:306)。

【合理推断】PPO 网络结构、学习率、clip、GAE 等属于常规训练参数；与专利直接相关的是观测/动作设计、多通道专家引导、喷涂质量奖励、有效喷涂约束和可视化指标。

## 13. 仿真对比实验方案

【合理推断】当前代码可以支持 A-D 组主要对比，但需要补充配置开关和批量指标导出脚本，才能形成专利实施例级证据。

| 组别 | 内容 | 当前可实现性 | 配置建议 | 是否需改代码 |
|---|---|---|---|---|
| A | PPO 基础奖励 | 部分可实现 | 关闭专家 imitation、路径/关节/开关引导，仅保留安全、靶距、基础动作平滑 | 建议加显式 reward enable/disable 配置 |
| B | A + 末端路径专家引导 | 可实现 | 打开 `path_tracking`，关闭关节、姿态、开关 imitation | 建议加配置化权重文件 |
| C | B + 关节、姿态、喷枪开关多通道引导 | 可实现 | 打开 `joint_trajectory_tracking`、`rotary_trajectory_tracking`、`expert_action_imitation`、`spray_trigger_guidance` | 可通过权重控制，但建议脚本化 |
| D | C + 覆盖率、过喷率、漆膜均匀性反馈 | 已基本实现 | 打开 `paint_coverage`、`film_uniformity`、`invalid_spray`、`spray_alignment`、`standoff` | 需要批量指标导出 |
| E | D + 自动阶段切换和失稳恢复 | 当前不应加入 | 只有真正实现自动 schedule/recovery 后再做 | 需要新增机制 |

推荐任务：

- 平面：`flat_shapes/var_00_wide`、`flat_shapes/var_01_tall`、`flat_shapes/var_02_small`、`flat_shapes/var_03_large`。
- 低曲率：`curved_surfaces/cylinder_r4_low` 和后续 rows10/rows11 课程。
- 随机种子：每组至少 3 个，专利/论文更建议 5 个。
- 训练轮数：平面组先 300-500 iterations 做趋势，稳定后 1000+；从 checkpoint 微调的对比需单独列为 transfer experiment。
- 公平性：相同 block、相同 waypoint、相同 episode length、相同 `paint_deposit_rate`、相同并行环境数、相同 PPO 基础参数、相同评估脚本。
- 输出：CSV 指标、TensorBoard 曲线、热力图截图、play 视频、checkpoint 列表、训练命令和代码 commit。

建议指标：

- 覆盖率、过喷率、平均漆膜、最大漆膜、Painted CV、P90/P10、Median band。
- 路径跟踪 RMSE、法向夹角均值/P95/最大值、靶距 MAE、喷枪开关准确率。
- Footprint outside、边界外开枪时间占比、收敛轮数、崩溃次数、多随机种子均值和标准差。

## 14. 可用于专利实施例的证据

【代码确认】

- 独立喷枪开关动作量：[envs/custom_actions.py](D:/arm_project/envs/custom_actions.py:136)。
- 多通道专家引导：位置、法向、喷枪 mask、关节轨迹、专家相对动作：[scripts/train.py](D:/arm_project/scripts/train.py:239)、[scripts/train.py](D:/arm_project/scripts/train.py:263)、[envs/custom_observations.py](D:/arm_project/envs/custom_observations.py:98)。
- 喷涂质量反馈奖励：覆盖、过喷、漆膜均匀性、喷幅越界：[envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:404)、[envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:560)。
- 法向对齐与靶距稳定：[envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:535)、[envs/custom_rewards.py](D:/arm_project/envs/custom_rewards.py:617)。
- Spray Metrics 可视化：[scripts/play.py](D:/arm_project/scripts/play.py:543)。

【日志/模型确认】

- `logs\shape_00_wide_angle_recover\model_1248.pt` 和 `logs\shape_00_wide_safe_continue\model_1277.pt` 存在，可作为阶段性稳定模型证据，但需要补充完整可复现实验记录。
- `docs\handoff_summary_20260618_large_plate_terminal.md` 记录大板阶段结果与修复链。
- `docs\handoff_summary_20260624_low_curvature_cylinder.md` 记录低曲率圆柱面阶段的成功与失败证据。

## 15. 缺失资料清单

【尚未实现或无法确认】

- 两个稳定模型的原始训练命令、完整 reward 权重、CLI 参数、随机种子、代码 commit 和工作区 diff。
- 与 `model_1248.pt`、`model_1277.pt` 精确匹配的 `optimized_aco_waypoints.pt`、`expert_trajectory.pt` 版本或哈希。
- 批量评估脚本和 CSV/JSON 指标导出。
- 固定实验协议：多随机种子、多任务、统一评估窗口。
- 专利实施例中的对照组 A-D 完整训练曲线。
- 复杂边界、孔洞、折边、点云工件的实现证据。
- 自动阶段切换/失稳恢复机制的实现代码和实验结果。

## 16. 建议写入专利的保护点

【合理推断】

- 一种将末端路径、关节轨迹、喷枪姿态/表面法向、靶距和喷枪开关序列共同作为专家引导信号的强化学习喷涂控制方法。
- 一种将喷枪开关作为独立动作量，同时用专家开关 mask、有效喷涂判定和无效喷涂惩罚联合约束的训练方法。
- 一种基于喷涂质量反馈的奖励构造方法，包括覆盖增益、重复喷涂/过喷惩罚、漆膜均匀性、喷幅越界、法向夹角和靶距稳定。
- 一种面向平面到低曲率曲面的迁移观测构造，包括局部法向、主曲率、未来法向变化、边界距离、目标速度和区域类型。
- 一种喷涂仿真可视化与评价体系，包括喷锥可视化、漆膜热力图和 Spray Metrics 指标。

## 17. 不应在当前专利中宣称的内容

【尚未实现或无法确认】

- 不应宣称已经实现自动训练阶段切换或自动失稳恢复。
- 不应宣称 `recover` 或 `safe_continue` 文件名代表自动恢复机制。
- 不应宣称已完成真实机器人或真实喷枪标定实验。
- 不应宣称已解决任意复杂曲面、孔洞、折边和点云零件的通用轨迹规划。
- 不应宣称 `paint_deposit_rate=0.058` 是真实喷枪最终参数。
- 不应宣称 `model_1248.pt` 和 `model_1277.pt` 可完整复现，除非后续补齐轨迹文件版本、命令、配置和代码状态。
- 不应把 teacher-forced replay 的效果当作纯策略自主规划效果。

