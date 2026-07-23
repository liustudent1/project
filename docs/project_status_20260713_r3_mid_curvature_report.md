# R3 中曲率圆柱面课程研究快照

日期：2026-07-13  
分支：`exp/flat-shape-planning`  
基准提交：`6e293b1 docs: add large plate criteria addendum`

## 1. 当前研究目标

本阶段目标是把已经稳定的大平面喷涂策略迁移到曲面板材，并建立一条可靠的课程推进流程：

```text
几何专家课程设计
-> pure teacher 上限验证
-> BC warmup 复现专家动作
-> policy-only replay 安全检查
-> 仅在接近达标时进行短 PPO polish
```

当前不建议继续盲目增加 PPO 轮数。主要原因是多次实验表明，当专家课程或 BC 复现本身存在边缘瓶颈时，PPO 往往不能稳定修正，甚至可能放大边缘漏喷、入口塌陷或重复覆盖风险。

## 2. 已保护结果

```text
平面保护模型:
logs/shape_03_large_phase_speed_final_v1/model_1511.pt

R4 低曲率保护候选:
logs/protected_checkpoints/curve_rows13_margin8_policy_candidate_v1.pt

当前 R3 临时候选:
logs/curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1/model_bc_warmup.pt
```

R4 低曲率阶段已形成可用候选。当前工作已进入 R3 中曲率圆柱面课程。

## 3. 当前 R3 最佳结果

当前最稳的 R3 结果来自：

```text
block: curved_surfaces/cylinder_r3_mid_rows13_singlepass_turn_on_margin1_v1
checkpoint: logs/curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1/model_bc_warmup.pt
paint_deposit_rate: 0.0408
CSV: logs/replay_metrics/r3_margin1_bc_recovery_rate0408_policy.csv
```

汇总指标：

```text
painted=90.37%
overpaint=0.40%
edge_missed=38.69%
edge_core_missed u-/u+/v-/v+=40.2/34.2/33.3/34.2%
edge_core_high peak=1.71%
CMD_INVALID=2/291
decision=READY_FOR_SHORT_PPO (borderline)
```

该结果不是完全达标，而是“可作为临时候选继续推进”的边界状态。主要瓶颈仍是 `u-` 边缘核心漏喷略高。

### 最新 pure-teacher 工艺基线

R3 A-F 边缘消融已完成。当前专家上限最优方案为：

```text
block: curved_surfaces/cylinder_r3_mid_rows13_ablation_A_current_baseline_v1
process: single raster + 0.001 m footprint clearance + uniform speed + turn edge_on
painted=90.81%
overpaint=0.40%
edge_missed=36.90%
edge_core_missed u-/u+/v-/v+=34.2/34.2/33.3/34.2%
edge_core_high peak=3.42%
decision=READY_FOR_SAFE_BC_WARMUP
```

该专家课程已经通过核心边缘门槛，优于此前 R3 policy-only 临时候选。下一步先用现有最佳 R3 BC checkpoint 在 A 上做 policy-only 迁移回放；只有迁移结果未达标时，才对 A 做新的 safe BC warmup。

迁移回放结果为 painted 90.37%、overpaint 0.40%、edge_missed 38.69%，轨迹完整且顺滑。主要 teacher-policy gap 集中在 u- core missed（34.2% -> 40.2%），同时视觉观察提示左右转弯边存在相对厚涂。由于此前短 PPO 未改善该问题，当前先进行 G/H 转弯部分开枪 pure-teacher 消融，不直接 PPO。

G/H 结果已经确认 H（转弯中间 75% 开枪）是更好的工艺折中：painted 90.67%、overpaint 0.20%、edge_missed 37.50%、edge high 0%。G 的 50% 占空比因 edge_missed 38.49% 被否决。当前推荐专家课程更新为 `cylinder_r3_mid_rows13_ablation_H_turn_pulse_75_v1`。

H 的现有 BC checkpoint 迁移回放已完成：轨迹完整且视觉上左右厚涂较轻，但 painted 90.17%、edge_missed 39.48%、`u-` core missed 41.0%、edge core high 4.27%，未通过安全门槛。该差距集中在喷枪切换时序，当前不做 PPO；已新增 spray-head-only BC，冻结共享层和五维运动输出，仅针对 H 的 ON/OFF 切换窗口校正喷枪输出。

Spray-head-only BC 已把 overpaint 从 0.30% 降至 0.15%、edge core high 从 4.27% 降至 2.56%，同时保持轨迹完整；但 edge_missed 39.48% 和 `u-` core missed 41.0% 完全不变。当前判断更新为：喷枪切换问题已经改善，剩余瓶颈是 `u-` 侧运动落点。下一轮只更新最终动作头的 move2 行，并导出局部 `u/v` 跟踪误差；仍不进入 PPO。

Move2-head-only BC 已完成并被否决：总体 edge_missed 不变，`u-` core missed 反而从 41.0% 变为 41.9%。当前有效候选仍是 H spray-head-only checkpoint。首次 tracking CSV 的全零值来自 `play.py` 漏注入 waypoint `surface_points`，不是零跟踪误差；该工具链问题已修复，下一步仅重放保留候选收集真实 `u/v` 偏差，不继续 BC 或 PPO。

## 4. PPO polish 结论

基于上述 BC 候选做短 PPO polish 后：

```text
CSV: logs/replay_metrics/r3_margin1_rate0408_ppo_policy.csv
painted=90.17%
overpaint=0.35%
edge_missed=39.29%
edge_core_missed u-/u+/v-/v+=41.0/34.2/34.2/34.2%
decision=SAFETY_REVIEW_REQUIRED
```

PPO 没有改善边缘瓶颈，因此本轮 PPO 不作为更优结果保存。当前判断是：R3 的后续提升更依赖专家课程几何设计，而不是继续低学习率 PPO。

## 5. 暂缓或否定的实验分支

### `umin0_edgeon` 课程

pure teacher 上限较好：

```text
painted=90.67%
overpaint=0.25%
edge_core_missed u-/u+/v-/v+=35.0/34.2/33.3/34.2%
```

但 BC policy-only 容易出现入口侧和 `v-` 边缘严重塌陷。例如局部 u-min focus BC 出现：

```text
painted=83.85%
v-_core_missed=99.1%
CMD_INVALID=30/291
```

因此该课程当前只保留为几何诊断，不作为主训练路线。

### 同曲率共享边课程

人为把同一连续圆柱面拆成左右两个区域，再训练内部 seam 补喷，会违背当前研究设定。低曲率连续区域应优先合并为一个连续 raster；只有真实几何接缝、曲率突变或工艺分区边界才应生成 seam pass。

## 6. 本轮代码能力变化

### `scripts/play.py`

新增或完善：

- replay CSV 导出；
- `metrics_only`、快速/平滑可视化、终帧保持；
- 边缘四方向指标；
- 角点指标；
- corner-excluded edge core 指标；
- seam 指标；
- policy / teacher / BC / PPO 阶段诊断字段；
- checkpoint 解析与环境创建进度日志。

### `scripts/summarize_replay_metrics.py`

新增：

- stage-aware 决策；
- `teacher -> READY_FOR_SAFE_BC_WARMUP`；
- `bc/policy -> READY_FOR_SHORT_PPO`；
- `ppo -> READY_FOR_NEXT_CURVATURE_VALIDATION`；
- edge core 与 peak edge core high 检查；
- BC/policy borderline grace，用于把接近阈值的结果送入短 PPO 验证。

### `scripts/train.py`

新增：

- BC warmup 保存与兼容修正；
- BC replay；
- BC safe spray margin；
- BC entry focus / sample weighting；
- BC policy roll-in；
- recovery motion weight；
- u-min 局部样本加权；
- 诊断课程训练保护。

### `scripts/generate_curved_surface_course.py`

新增：

- footprint margin；
- 单侧 clearance 参数；
- side clearance 元数据；
- edge pass side 控制；
- 曲面课程诊断元数据。

### `envs/custom_rewards.py`

新增：

- `SPRAY_CONE_HALF_ANGLE_DEG` 环境变量覆盖；
- 完整喷幅足迹内含约束相关环境变量。

## 7. 文件组织现状

### 文档

历史文档已迁入：

```text
docs/archive/historical_20260701/
```

当前入口：

```text
docs/project_index_current.md
docs/project_status_20260713_r3_mid_curvature_report.md
```

### 数据课程

`data/blocks/curved_surfaces/` 中包含：

- R4 低曲率 rows10/rows11/rows13 课程；
- R4 边缘补偿与共享边诊断课程；
- R3 中曲率 margin/cone/umin 诊断课程；
- `global_meta.json` 课程索引。

部分课程是反例或诊断课程，不代表推荐训练路线。

### 日志

旧日志已归档到：

```text
code_backup/logs_archive_20260708/
```

当前 replay CSV 仍在：

```text
logs/replay_metrics/
```

当前有效模型仍在：

```text
logs/
logs/protected_checkpoints/
```

## 8. 下一步建议

优先顺序：

1. 冻结当前 R3 `margin1 + rate=0.0408` BC 结果为临时候选。
2. 使用该 checkpoint 对最新 A 专家课程做 policy-only 迁移回放，量化 teacher-policy gap。
3. 若迁移未达标，再对 A 做 safe BC warmup；不要直接进入 PPO。
4. 不再继续 B/C/D/E/F 或 `umin0` 分支训练，它们已作为工艺反例保留。
5. A 的角点 missed 仍为 75.0%，后续应设计局部、条件触发的角点工艺，不能采用整边重复补喷。
6. R3 policy-only 达标后，进入连续曲率标准件，验证“低曲率区域合并、真实边界才分区”的路线。

## 9. 当前结论

本阶段已经从“曲面 policy-only 学不会专家动作”的问题，推进到“R3 中曲率 policy-only 能完整执行并达到 90% 左右覆盖”的状态。当前剩余问题集中在边缘核心漏喷和角点天然不足，不再是轨迹相位崩溃或喷枪姿态失控问题。

因此，后续研究应从“训练更多轮”转向“课程几何与工艺分区规则设计”。
