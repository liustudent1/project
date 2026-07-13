# 项目阶段总结 - 低曲率圆柱面 BC 迁移 - 2026-07-01

## 1. 研究主线

本项目当前研究对象是 5 自由度龙门喷涂机器人在复杂曲面上的安全、均匀喷涂控制。研究路线不是直接让 PPO 从零探索，而是采用“几何专家规划 + 行为克隆 + 强化学习微调”的分阶段方法：

1. 由几何规划器生成可达专家轨迹；
2. 用专家轨迹验证曲面法向、靶距、喷幅边界和沉积模型；
3. 用行为克隆让 actor 学会专家相对动作；
4. 再用 PPO 微调真实动力学、喷涂速度、边界惩罚和漆膜均匀性；
5. 最后逐步降低教师动作混合比例，形成可独立执行的 policy-only 策略。

当前平面保护模型：

```text
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt
```

当前曲面任务：

```text
curved_surfaces/cylinder_r4_low_rows10_v1
```

当前新增对比任务：

```text
curved_surfaces/cylinder_r4_low_rows11_v1
```

## 2. 当前实验结论

### 2.1 教师辅助展示

教师辅助展示覆盖较完整，指标约为：

```text
Painted: 85.9%
Overpaint: 0.0%
Angle to normal: 0.02 deg
Footprint outside: 0.0%
Trajectory phase: 2069/2145
```

结论：曲面专家轨迹、曲面法向、喷幅约束和沉积模型基本成立。问题不在“专家轨迹不可行”。

### 2.2 早期 policy-only 失败

未做 BC warmup 前的 policy-only 展示约为：

```text
Trajectory phase: 889/2145
Painted: 37.3%
Angle to normal: 11.23 deg
Action RMSE all/xyz/rot: 0.64/0.63/0.71
```

结论：raw policy 没有学会曲面专家动作，尤其旋转关节动作偏差明显，导致喷枪法向失控。

### 2.3 BC warmup 结果

BC warmup 训练末尾：

```text
[BC] 2100/2200 loss=0.00609 rmse all/xyz/rot=0.039/0.028/0.015 spray_abs=0.080
[BC] 2200/2200 loss=0.01576 rmse all/xyz/rot=0.118/0.163/0.043 spray_abs=0.005
```

BC-only policy 展示明显改善：

```text
中段:
Trajectory phase: 1588/2145
Painted: 65.2%
Angle to normal: 0.21 deg
TCP speed: 0.423 m/s
Action RMSE all/xyz/rot: 0.09/0.09/0.10

后段:
Trajectory phase: 1931/2145
Painted: 79.1%
Angle to normal: 0.16 deg
TCP speed: 0.423 m/s
Action RMSE all/xyz/rot: 0.07/0.06/0.09

终段:
Trajectory phase: 2089/2145
Painted: 85.6%
Angle to normal: 0.48 deg
Footprint outside: 0.0%
Action RMSE all/xyz/rot: 0.24/0.27/0.24
```

结论：BC warmup 是有效方向。它解决了 policy-only 无法完成轨迹、法向偏差大和旋转动作错误的问题。当前剩余问题主要转为：

- 末段 action error 上升；
- 终段路径仍不够平顺；
- edge missed 仍高；
- 需要用 PPO 微调进一步处理动力学、速度和漆膜分布。

## 3. 代码状态

已完成：

- `scripts/play.py`：新增 action diagnostics，显示 policy/expert 动作差距；
- `scripts/train.py`：新增 PPO 前 BC warmup；
- `scripts/train.py`：修复 BC warmup 保存 checkpoint 时 `logger_type` 缺失导致的报错；
- `docs/curve_surface_research_flow_20260630.md`：记录研究流程；
- `docs/project_status_20260701_curve_bc_report.md`：记录本阶段总结。

## 4. 下一步建议

rows11 纯专家展示的最新 CSV 表明，单纯增加扫描行数没有明显改善边缘覆盖：

```text
Trajectory phase: 2290/2349
Painted: 85.9%
Overpaint: 0.25%
Footprint outside: 0.0%
Edge missed: 56.3%
```

结论：当前主要瓶颈不是 policy 学不会，而是专家课程本身没有把喷幅中心布置到足够靠近板材真实边缘的位置。原 `--margin 0.10` 大于当前喷幅半径约 `0.074 m`，因此纯专家也会天然留下边缘欠喷。

下一步优先级调整为：

1. 先生成 `margin_mode=footprint` 的曲面课程，让专家喷幅刚好覆盖真实边缘；
2. 用纯专家 replay 验证 `edge_missed` 是否显著下降，同时保持 `footprint_outside=0.0%`；
3. 纯专家上限提升后，再做 BC warmup；
4. BC policy-only 接近纯专家后，再进入短程 PPO 微调；
5. 若纯专家边缘仍差，继续改课程，不进入 PPO。

已新增课程生成参数：

```text
--margin_mode footprint
--spray_cone_half_angle_deg
--footprint_margin_clearance
--edge_pass_repeats
--edge_pass_axes
--edge_pass_sides
--edge_pass_speed_scale
--edge_transfer_steps
```

`footprint` 模式会把扫描中心线距离边缘设置为 `standoff * tan(cone_half_angle) + clearance`，并在 waypoint 元数据中写入 `effective_margin`、`footprint_radius` 和 `contain_spray_footprint`。

`footprint_margin_clearance=0.004` 时，纯专家结果约为：

```text
Painted: 87.5%
Overpaint: 0.0%
Footprint outside: 0.0%
Edge missed: 49.2%
```

`footprint_margin_clearance=0.000` 时，纯专家结果约为：

```text
Painted: 88.5%
Overpaint: 0.0%
Footprint outside: 4.17%
Edge missed: 46.0%
```

`footprint_margin_clearance=0.004` 且只补上下边缘 pass 时，纯专家结果约为：

```text
Painted: 87.9%
Overpaint: 3.7%
Footprint outside: 0.0%
Edge missed: 48.0%
```

结论：继续减小主扫描 margin 会提高覆盖，但已经触发喷幅越界，不应继续沿这个方向外推。只补上下边缘会增加已覆盖区域厚度，却没有明显降低 `edge_missed`。下一步使用安全的 `clearance=0.004`，并通过 `--edge_pass_axes both` 同时补上下边和左右边，优先验证纯专家上限，再决定是否进入 BC/PPO。

`footprint_margin_clearance=0.004` 且只补左右边缘 pass 时，纯专家结果约为：

```text
Painted: 91.3%
Overpaint: 0.79%
Footprint outside: 0.0% at terminal state
Edge missed: 34.9%
```

结论：左右边缘补偿是当前最优专家课程。它比四边补偿覆盖更高、边缘漏喷更低，同时过喷显著更低。该课程已满足进入 BC warmup 的门槛，下一步以 `curved_surfaces/cylinder_r4_low_rows11_edge_u_v1` 做 policy-only 迁移验证。

BC warmup 后 policy-only 结果：

```text
Painted: 91.2%
Overpaint: 0.54%
Footprint outside: 0.0%
Edge missed: 35.5%
Angle to normal: < 1 deg
```

结论：BC policy-only 已经能复现当前最优专家课程，策略执行能力达标。当前新的主要风险不再是学习失败，而是分块喷涂时共享边重复补偿导致接缝区域厚涂。

分块边界规则：

```text
外轮廓边：允许 edge pass；
内部共享边：默认不做两侧模块各自 edge pass；
模块接缝：应由 seam pass 或单个指定模块负责，不能由相邻两块叠加补偿；
进入 PPO 前，应先验证更柔和的边缘补偿速度或指定边补偿策略。
```

`--edge_pass_sides` 用于指定具体补偿边，例如 `left,right`、`left`、`right`、`top,bottom`。默认 `auto` 保持旧的 `--edge_pass_axes` 行为。

`edge_u_fast_v1` 纯专家结果约为：

```text
Painted: 91.2%
Overpaint: 0.69%
Footprint outside: 0.0%
Edge missed: 35.5%
Max film: 1.43
```

该版本降低了左右边补偿的厚涂风险，是比原 `edge_u_v1` 更适合分块喷涂的候选课程。

`edge_u_fast_v1` BC policy-only 末段结果约为：

```text
Step: 3000
Trajectory phase: 2593/2593
Painted: 91.1%
Overpaint: 0.69%
Footprint outside: 0.0%
Edge missed: 35.9%
Angle: 0.28 deg
```

结论：延长 replay 后策略能够完整跑完 fast 课程，姿态和安全性良好。左右边补偿不是完全多余：主扫描末段约 `Painted=87.6%`、`Edge missed=49.4%`，补偿后变为约 `Painted=91.1%`、`Edge missed=35.9%`。但补偿也会把 `Overpaint` 提升到约 `0.69%`，并在视觉上形成两侧较厚区域。分块任务中应避免内部共享边重复补偿：内部边可使用 `--edge_pass_sides none` 或只对外轮廓边指定 `left/right/top/bottom`。

no-edge 纯专家对照结果约为：

```text
Painted: 88.1%
Overpaint: 0.0%
Footprint outside: 0.0%
Edge missed: 47.2%
Max film: 1.23
```

结论：完全取消边缘补偿可以消除厚涂风险，但边缘覆盖不足。因此下一步不应直接在“有/无补偿”之间二选一，而应按 `u_min/u_max/v_min/v_max` 四条边分别统计漏喷和过喷，再决定外轮廓边补偿、内部共享边关闭、或单侧模块负责接缝。

`scripts/play.py` 已新增四边 CSV 指标：

```text
edge_u_min_missed, edge_u_max_missed, edge_v_min_missed, edge_v_max_missed
edge_u_min_overpaint, edge_u_max_overpaint, edge_v_min_overpaint, edge_v_max_overpaint
edge_u_min_high, edge_u_max_high, edge_v_min_high, edge_v_max_high
edge_u_min_mean, edge_u_max_mean, edge_v_min_mean, edge_v_max_mean
edge_u_min_max, edge_u_max_max, edge_v_min_max, edge_v_max_max
```

no-edge 与 fast edge-u 的四边对比显示：

```text
no-edge terminal:
u_min/u_max/v_min/v_max missed ≈ 60.0 / 60.7 / 39.3 / 34.8
overpaint all edges ≈ 0.0

fast edge-u terminal:
u_min/u_max/v_min/v_max missed ≈ 40.7 / 38.5 / 38.5 / 33.3
u_min/u_max overpaint ≈ 0.0 / 0.0
v_max overpaint ≈ 0.74
```

结论：左右补偿主要修复 `u_min/u_max` 两侧漏喷，并没有让左右边达到 overpaint 阈值；视觉厚涂可能处于“更厚但未超过 1.25”的区间，需要继续用四边 `mean/max` 判断。分块内部共享边仍不应双侧重复补偿。

新增 `edge_*_high` 使用 `film > 1.0` 作为更敏感的厚涂观察指标，用于区分：

```text
high: 超过目标厚度，视觉上可能偏厚；
overpaint: 超过 1.25，进入明确过喷阈值。
```

`edge_u_x4_v1` 纯专家终态结果约为：

```text
Painted: 90.8%
Overpaint: 0.40%
Footprint outside: 0.0%
Edge missed: 36.9%
u_min/u_max missed: 40.7 / 41.5%
u_min/u_max high: 0.74 / 0.74%
u_min/u_max mean: 0.343 / 0.327
u_min/u_max max: 1.050 / 1.012
```

结论：相对 `edge_u_fast_v1`，`edge_u_x4_v1` 覆盖略低，但显著降低左右边局部厚度，更适合作为分块喷涂的外轮廓边候选。下一步对 `edge_u_x4_v1` 做 BC warmup，确认 policy-only 能否复现该更温和的专家课程。

`edge_u_x4_v1` BC policy-only 终态结果约为：

```text
Painted: 91.6%
Overpaint: 0.35%
Footprint outside: 0.0%
Edge missed: 33.9%
u_min/u_max missed: 37.8 / 49.6%
u_min/u_max high: 5.9 / 0.0%
u_min/u_max mean: 0.402 / 0.269
u_min/u_max max: 1.177 / 0.951
Angle: 0.03 deg
```

结论：全局指标已经达标，且比 x3 更适合降低硬过喷风险；但 policy-only 出现左右边不对称。`u_min` 边偏厚、`u_max` 边仍欠喷。这说明当前问题不再是曲面动作学习失败，而是左右边补偿 pass 的执行/沉积分布不均。下一步需要做左右单侧课程对照，分别验证 `left` 和 `right` 单边补偿，再决定分块时哪条边由哪个模块负责。

单侧边缘补偿纯专家对照：

```text
left-only terminal:
Painted: 89.4%
Overpaint: 0.25%
Edge missed: 42.1%
u_min/u_max missed: 40.7 / 60.7%
u_min/u_max high: 0.74 / 0.0%
u_min/u_max max: 1.05 / 0.82

right-only terminal:
Painted: 89.5%
Overpaint: 0.25%
Edge missed: 42.1%
u_min/u_max missed: 60.0 / 41.5%
u_min/u_max high: 0.0 / 1.48%
u_min/u_max max: 0.82 / 1.08
```

结论：单侧补偿行为符合预期。`left-only` 只修复 `u_min`，`right-only` 只修复 `u_max`，未补偿侧保持明显欠喷。分块共享边适合采用“只由一侧模块补偿”的策略；外轮廓双侧边才考虑 `left,right` 同时补偿。

`right-only x4` BC policy-only 终态结果约为：

```text
Painted: 90.2%
Overpaint: 0.20%
Footprint outside: 0.0%
Edge missed: 39.5%
u_min/u_max missed: 48.9 / 44.4%
u_min/u_max high: 0.74 / 2.96%
u_min/u_max mean: 0.301 / 0.308
u_min/u_max max: 1.019 / 1.031
Angle: 0.0 deg
Trajectory phase: 2452/2452
```

结论：right-only 单侧补偿可以被 policy-only 稳定执行，且过喷和 high 区域都较低。它适合用作分块共享边中“由右侧边负责补偿”的策略。下一步应对 `left-only x4` 做同样的 BC warmup 和 policy-only 验证，确认左右方向都可被策略稳定复现。若 left/right 都稳定，则进入分块边界规则：内部共享边只指定一侧补偿，外轮廓边按缺口选择补偿，缝隙 seam pass 单独设计。

`left-only x4` BC policy-only 末段结果约为：

```text
Painted: 88.9%
Overpaint: 0.30%
Footprint outside: 0.0% at terminal segment, but transient 4.17-12.5%
Edge missed: 44.4%
u_min/u_max missed: 37.8 / 72.6%
u_min/u_max high: 5.2 / 0.0%
u_min/u_max mean: 0.404 / 0.183
u_min/u_max max: 1.140 / 0.830
Trajectory phase: 2485/2492
```

结论：left-only 可以修复 `u_min`，但 policy-only 下 `u_min` 偏厚、`u_max` 欠喷明显，且局部出现 transient footprint outside。当前左侧补偿策略不如 right-only 稳定。分块共享边优先采用 right-only；若必须由左侧模块负责共享边，需要进一步弱化或平衡 left pass。

`left-only x5` 纯专家终态结果约为：

```text
Painted: 89.3%
Overpaint: 0.15%
Footprint outside: 0.0% at terminal, transient 12.5%
Edge missed: 42.5%
u_min/u_max missed: 42.2 / 60.7%
u_min/u_max high: 0.74 / 0.0%
u_min/u_max mean: 0.321 / 0.222
u_min/u_max max: 1.019 / 0.824
```

结论：x5 相比 left x4 进一步降低了左边厚涂风险，但 `u_min` 覆盖略弱，且 transient footprint outside 仍存在。它可以作为“必须由左侧模块负责共享边”时的更安全候选，但优先级仍低于 right-only x4。

`left-only x5` BC policy-only 终态结果约为：

```text
Painted: 88.9%
Overpaint: 0.25%
Footprint outside: 0.0% at terminal, transient 4.17-12.5%
Edge missed: 44.4%
u_min/u_max missed: 39.3 / 71.1%
u_min/u_max high: 3.7 / 0.0%
u_min/u_max mean: 0.374 / 0.191
u_min/u_max max: 1.105 / 0.830
Trajectory phase: 2485/2485
```

结论：left-only x5 能被 policy-only 完整执行，但综合表现仍弱于 right-only x4。它改善 `u_min`，但未补偿侧 `u_max` 欠喷严重，并且 `u_min high` 仍偏高。当前分块共享边策略优先采用 right-only x4；left-only 只作为特殊方向需要时的备用策略。

right-only x4 baseline 复核结果稳定：

```text
Painted: 90.2%
Overpaint: 0.20%
Footprint outside: 0.0%
Edge missed: 39.5%
u_min/u_max missed: 48.9 / 44.4%
u_min/u_max high: 0.74 / 2.96%
u_min/u_max mean: 0.301 / 0.308
u_min/u_max max: 1.019 / 1.031
Trajectory phase: 2452/2452
```

当前推荐策略：

```text
单块外轮廓边：可按缺口使用 x4 边缘补偿；
内部共享边：优先由 right-only x4 单侧负责；
相邻模块另一侧：关闭共享边补偿；
left-only：仅作为特殊方向备用；
no-edge：作为内部模块非共享外轮廓之外的默认安全选项；
seam pass：后续单独设计，不能与两侧 edge pass 叠加。
```

下一阶段不应直接从单块同曲率曲面进入人为双块训练。分块补喷只应在真实几何边界、间隙、拼接区域或曲率变化超过阈值时触发；曲率变化较小的连续区域应优先合并成一个连续 raster。

已新增双模块共享边诊断课程：

```text
curved_surfaces/cylinder_r4_pair_shared_left_owner_x4_v1
```

关键设置：

```text
总宽度: 1.8 m
左/右概念模块宽度: 0.9 m / 0.9 m
内部共享边: u=0
shared_owner: left_u_max
edge_pass_speed_scale: 4.0
effective_margin: 0.0784 m
total_steps: 2423
```

说明：直接拼接两个 `1.8 m` 模块会生成 `3.6 m` 宽曲面，已超出当前龙门关节可达范围。因此该课程采用可达范围内的缩尺验证：保持总宽 `1.8 m`，把曲面内部切成两个模块。最新实验判断表明，这个建模方式不符合正式研究路线：它把同一低曲率连续板材人为分区，会制造本不应该存在的内部补喷任务，并可能让智能体误学“连续区域需要补缝”。因此该课程只保留为 diagnostic-only 反例和 seam 指标测试，不用于 BC/PPO 训练。

`scripts/play.py` 已新增内部共享边 CSV 指标：

```text
seam0_missed
seam0_high
seam0_overpaint
seam0_mean
seam0_max
```

下一步不直接 PPO，也不再对该同曲率双模块课程做 BC warmup。后续重点改为分区规划前置判断：

```text
同一低曲率连续区域：合并，不补内部 seam；
真实几何边界/间隙：独立分区，可设计 seam pass；
曲率突变区域：独立分区或过渡课程；
曲率变化较小区域：整合处理，减少不必要分区。
```

已新增 `scripts/assess_course_partition.py`，用于从 waypoint 曲率和模块数判断课程是否应合并。若多模块课程的曲率 range/std 接近 0，则输出 `MERGE_RECOMMENDED`，作为进入训练前的拦截条件。

`scripts/train.py` 已同步加入训练前保护：默认拒绝训练 `diagnostic_only=true` 的课程，也拒绝训练“多模块但曲率几乎不变”的课程。这样可以避免把同曲率人工分割课程误送入 BC/PPO，导致策略学习不必要的中间补喷。

`rows11_edge_u_x4` 最新 policy-only 复核显示，终态指标已接近可用：

```text
Painted ≈ 91.6%
Overpaint ≈ 0.35%
Edge missed ≈ 33.9%
Angle mostly < 1 deg
```

但 replay 中段仍出现峰值风险：

```text
Footprint outside peak ≈ 12.5%
u_min high peak ≈ 5.9%
```

结论：该策略不是失败，而是“终态质量好、边缘补偿中段存在瞬时越界/偏厚”。进入 PPO 前应先用 replay CSV 做全过程安全汇总，而不是只看最后一行。已新增：

```text
scripts/summarize_replay_metrics.py
```

若该工具输出 `SAFETY_REVIEW_REQUIRED`，下一步优先生成更保守的单区域低曲率课程，例如稍增 `footprint_margin_clearance`，再做纯专家和 BC policy-only 对照；若输出 `READY_FOR_SHORT_PPO`，再进入短程低学习率 PPO polish。

## 5. 文件整理原则

工作区保留：

- 当前保护模型；
- 当前曲面 block；
- 当前 BC warmup 结果；
- 当前候选 PPO 结果；
- 当前交接、研究流程、阶段总结文档。

建议归档：

- 早期失败曲面训练目录；
- 意外产生且已被新路线替代的 `bc095` 目录；
- 仅用于历史排查的旧 TensorBoard 事件和中间模型。

归档先压缩到 `D:\代码备份`，确认无误后再考虑删除工作区原目录。
