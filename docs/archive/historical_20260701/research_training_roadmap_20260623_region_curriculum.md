# Region-Aware Painting Training Roadmap - 2026-06-23

## 1. 总体研究目标

项目下一阶段不再把不同工件简单视为不同尺寸平板，而是将待喷涂表面划分为具有不同工艺与可达性特征的区域：

```text
平面区
缓变曲面区
高曲率区
边界、孔洞和折边邻域
低可达性区域
```

研究目标是形成一套分层系统：

```text
几何分区与可达性分析
    -> 全局区域顺序与轨迹骨架规划
    -> 区域类型条件化策略
    -> 局部轨迹跟踪与质量修正
    -> 覆盖、膜厚、越界和姿态评价
```

不建议为每类区域分别从零训练完整 PPO。建议使用一个共享基础策略，并为高曲率和边界补偿增加专用能力分支。低可达性由规划模块提前识别和处理，不交给强化学习尝试不可达动作。

## 2. 建议系统结构

### 2.1 全局规划层

职责：

- 读取点云、网格或参数化曲面；
- 估计局部法向、主曲率、边界距离和可达性；
- 将表面划分为平面、缓变曲面、高曲率、边界邻域和低可达性区域；
- 确定区域处理顺序、扫描主方向、区域连接和关枪转移路径；
- 输出局部轨迹骨架及允许喷涂区域/禁喷区域掩码。

### 2.2 区域条件化共享策略

共享 actor/critic 骨干，输入统一状态：

```text
机器人关节状态
局部位置和靶距
当前局部法向
未来法向变化
局部曲率及曲率变化率
边界距离和允许喷涂掩码
区域类型编码
关节限位裕度/可达性裕度
当前和未来喷枪开关计划
喷幅、沉积率、目标靶距和目标速度
局部漆膜状态
```

输出：

```text
5 个关节局部修正动作
喷枪开关动作
后续可扩展：速度倍率、局部行距倍率、轨迹相位修正
```

### 2.3 专用能力分支

建议保留两个专用分支，不单独复制完整 PPO：

```text
高曲率分支：强调姿态变化率、速度降低、关节裕度和法向连续跟踪。
边界补偿分支：强调边界距离、禁喷区、喷幅越界、开关枪和局部补喷。
```

实现方式可先采用区域类型 one-hot 条件化；共享策略稳定后，再考虑 mixture-of-experts 或共享骨干加双 head。

## 3. 当前代码基础与缺口

### 3.1 已具备

当前观测已经包含：

```text
joint_state: 5 维关节位置
radar_perception: 靶距和局部 u/v 偏移
canvas_map: 5x5 漆膜微缩图
spray_plan: 当前及未来开关枪计划
tracking_error: 专家关节跟踪误差
expert_action: 专家局部动作提示
look_ahead: 当前方向、未来方向、未来法向差分
previous_action: 上一步动作
process_params: 可选喷幅、沉积率、目标靶距等工艺参数
```

现有工程还具备：

- 动态 block 加载；
- `global_meta.json` 多子块 curriculum；
- 局部法向轨迹；
- 喷幅不越界诊断；
- 专家姿态、靶距和关节限位诊断；
- 2400 步长 episode；
- 工艺参数随机化和可选工艺观测。

### 3.2 必须补齐

进入曲面训练前需要新增统一观测：

```text
region_type: 区域类型 one-hot 或 embedding
local_normal: 当前局部法向本体，而不只是法向差分
curvature: k1、k2 或 mean/gaussian curvature
curvature_rate: 沿轨迹方向的曲率变化率
boundary_distance: 到最近边界/孔洞/折边的有符号距离
allowed_spray_ratio: 当前喷幅落在允许区域内的比例
joint_margin: 各关节到上下限的归一化裕度
reachability_margin: 当前目标和未来目标的可达性分数
target_speed: 当前区域期望 TCP 速度
```

进入曲面前还需要把 `surface_metadata` 从“单平面全局常量”扩展为“逐航点局部表面属性”。

## 4. 分阶段训练路线

## Phase 0：冻结平面基础基线

目标：把当前平面成果作为后续迁移基线，不继续盲目追求单板覆盖率。

基线模型：

```text
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt
```

当前已达到：

```text
法向夹角约 1 deg 内
喷幅越界 0%
完整 episode 2400 步
collision=0
invalid_spray=0
末端能够关枪
```

仍保留的问题：

```text
行端实际减速导致局部堆漆
边界区域覆盖不足
沉积模型按 step 累积，尚未按实际速度/距离归一
```

Phase 0 三项基础设施修复已于 2026-06-24 完成：

1. 增加 TCP 实际速度诊断；
2. 将沉积量改为速度/移动距离相关模型；
3. 固化平面未见尺寸、姿态和长宽比测试集。

进入 Phase 1 条件：

```text
未见平板 collision=0、invalid_spray=0
Angle P90 <= 2 deg
Footprint outside <= 0.5%
完整轨迹成功率 >= 95%
膜厚 CV 和 P90/P10 能稳定复现
```

## Phase 1：平面几何随机化与奖励消融

训练数据：

- 不同尺寸和长宽比；
- 板材位置和姿态小扰动；
- 5-10 deg 范围内平面倾斜；
- 不同 row spacing、速度和 overlap；
- 喷幅和沉积率轻度随机化。

研究任务：

- 验证共享策略对平面变化的迁移；
- 完成路径跟踪、法向、靶距、覆盖、开关枪、均匀性奖励消融；
- 与传统蛇形轨迹纯控制器比较；
- 明确 RL 的收益来自抗扰、局部修正和质量反馈，而不是用 RL 替代全部几何规划。

训练方式：

```text
从 model_1480.pt 继续
先保持 87 维兼容观测做平面泛化
随后开启扩展观测并使用 observation expansion
每轮 curriculum 只改变一类随机因素
```

## Phase 2：缓变曲面共享策略

数据顺序：

```text
大半径圆柱面
大半径球面片
单方向缓变自由曲面
双方向缓变自由曲面
```

课程难度变量：

```text
最大曲率
法向每米变化量
曲率变化率
扫描方向相对主曲率方向
曲面尺寸和姿态
```

轨迹生成要求：

- 沿曲面弧长均匀采样，不使用平面投影距离；
- 每个航点携带局部法向、切向和曲率；
- 以测地/参数曲线近似保持行间距；
- 喷枪中心沿局部法向保持靶距；
- 在生成专家轨迹前完成连续 IK 和关节限位检查。

训练策略：

```text
复用平面共享策略
先冻结或降低 actor 前层学习率，仅适配新增曲率/法向观测
曲率从接近 0 连续增加，避免直接跳到明显曲面
每个课程阶段保留 20-30% 平面样本，防止灾难性遗忘
```

Phase 2 验收：

```text
Angle P90 <= 3 deg
Standoff P90 误差 <= 3 cm
轨迹完成率 >= 95%
相邻行实际弧长间距误差可控
未见曲率组合上的覆盖与均匀性不显著崩溃
```

## Phase 3：高曲率专用分支

高曲率不只意味着法向变化大，还意味着当前 5-DOF 机械臂可能无法连续满足位置与姿态。

训练前置筛查：

- 航点逐点 IK；
- 关节限位裕度；
- 相邻航点关节跳变；
- TCP 速度和角速度上限；
- 连续可达区长度；
- 碰撞与自碰风险。

轨迹生成调整：

```text
缩小弧长采样间距
降低目标速度
允许局部改变扫描方向
必要时拆成更短子区域
在不可同时满足位置与法向时，显式输出姿态放宽量
```

新增奖励：

```text
法向角速度/姿态变化率惩罚
关节加速度和 jerk 惩罚
关节限位软裕度奖励
未来可达性裕度奖励
连续轨迹完成奖励
```

策略结构：共享骨干 + 高曲率 head，输入 region_type 和 reachability margin。

## Phase 4：边界、孔洞和折边补偿层

该区域不作为普通主体 raster 独立训练，而作为质量补偿层。

区域表示：

```text
允许喷涂区
低价值边缘带
禁止喷涂区
相邻分块可共享覆盖带
```

当前已有参数可以作为基础：

```text
forbidden_overspray_penalty
edge_low_reward_band_fraction
edge_reward_scale
Footprint outside 指标
```

后续需要新增：

- 有符号边界距离场；
- 当前喷幅落入允许区/禁止区的面积比例；
- 孔洞和外边界分开编码；
- 折边两侧法向和可喷方向；
- 边界 pass 轨迹生成器；
- 主 raster 与边界 pass 的去重/拼接规则。

训练顺序：

```text
直线外边界
矩形孔洞
圆形孔洞
多孔组合
单折边
边界 + 曲率组合
```

## Phase 5：低可达性分析与重规划

低可达性区域主要是规划问题，不应让 PPO 学习违反机械约束的动作。

规划模块输出：

```text
reachable
joint_margin
orientation_slack_required
recommended_sweep_axis
recommended_region_split
recommended_speed_scale
```

处理顺序：

1. 改变扫描方向；
2. 调整区域划分；
3. 降低速度并增加采样；
4. 在工艺允许时小幅放宽姿态；
5. 仍不可达则标记人工/其他机器人处理区域。

## 5. 几何与工艺随机化矩阵

随机化必须按课程逐步启用，不能一次全部打开。

| 类别 | 训练随机化 | 测试要求 |
|---|---|---|
| 几何 | 尺寸、长宽比、位置、姿态 | 使用未见尺寸与组合 |
| 曲率 | 半径、主曲率、曲率变化率 | 使用训练区间内插值和区间外轻度外推 |
| 边界 | 孔洞尺寸、边界距离、折边角 | 使用未见孔洞位置与组合 |
| 工艺 | 喷幅、靶距、速度、行间重叠率 | 固定参数和随机参数均测试 |
| 感知 | 点云噪声、缺失点、法向误差 | 独立噪声等级测试 |
| 可达性 | 工件位姿、扫描方向、关节裕度 | 包含可达/临界/不可达三类 |

## 6. 统一评价指标

### 6.1 轨迹与安全

```text
完整轨迹成功率
collision rate
invalid spray rate
Footprint outside / forbidden overspray
关节限位最小裕度
连续 IK 成功率
```

### 6.2 姿态与运动

```text
Angle mean / P90 / max
Standoff error mean / P90 / max
TCP speed mean / CV / minimum during spray
姿态角速度与 jerk
行间实际距离误差
```

### 6.3 喷涂质量

```text
Painted
Overpaint
Mean / Max film
Painted CV
P90/P10
Median band
Edge missed
孔洞/禁喷区污染率
```

### 6.4 泛化

```text
已见工件
未见尺寸
未见曲率
未见边界组合
未见位姿
带噪点云
```

所有实验同时报告传统蛇形轨迹、专家轨迹执行、RL 策略执行三组结果。

## 7. 消融实验建议

至少进行以下消融：

```text
无局部法向/法向差分
无曲率观测
无边界距离
无可达性裕度
无漆膜 minimap
无工艺参数观测
无专家动作提示
无禁喷区惩罚
固定速度沉积 vs 速度归一沉积
共享策略 vs 高曲率/边界专用 head
```

## 8. 最近三步实施顺序

### Step A：速度与沉积基础设施

优先实现：

```text
TCP 实际速度统计
喷涂中低速占比
按移动距离/速度归一沉积
端点热点定量指标
```

这一步解决当前平面大板残留问题，也是曲面训练必须具备的基础。

### Step B：统一区域属性数据结构

扩展 waypoint/block metadata：

```text
region_type
local_normals
principal_curvatures
boundary_distance
allowed_spray_mask
reachability_margin
target_speed
```

同步扩展 observations，并提供旧 87 维 checkpoint 的 observation expansion。

### Step C：生成缓变曲面课程数据

先生成大半径圆柱面和球面片，确保：

```text
专家角度诊断通过
靶距诊断通过
连续 IK 通过
关节限位通过
喷幅越界诊断通过
```

然后从平面模型迁移，不从头训练。

## 9. 初始命令基线

当前平面模型展示：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt --episode_length_s 48.0 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

当前专家轨迹诊断：

```powershell
python scripts\diagnose_expert_trajectory.py --block flat_shapes/var_03_large
```

Step A、Step B 及首个 R=4 m 圆柱课程已完成；专家轨迹、连续 IK、
喷幅边界、96 维观测和动态环境 smoke 均已通过。下一步按
`handoff_summary_20260624_low_curvature_cylinder.md` 执行首轮曲面迁移训练。

## 10. 研究主线结论

建议最终论文/系统主线表述为：

```text
以几何分区和可达性分析提供安全可行的轨迹骨架，
以区域条件化共享强化学习策略实现局部跟踪、姿态调整、速度调节和喷涂质量修正，
以高曲率与边界专用分支处理快速法向变化和局部补偿，
并通过几何、工艺和感知随机化实现对未见复杂零件的泛化。
```
