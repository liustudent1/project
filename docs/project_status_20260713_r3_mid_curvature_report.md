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
2. 不再继续 `umin0` BC 分支，除非重新设计 BC 采样与入口恢复。
3. 如要严格压低 `u- core missed`，优先从专家课程几何、入口行覆盖和边缘判定带宽入手。
4. 进入真实曲率变化或真实拼接板材课程，验证“低曲率区域合并、真实边界才分区补缝”的研究路线。
5. 后续提交前继续保持：先 pure teacher，再 BC policy-only，再短 PPO。

## 9. 当前结论

本阶段已经从“曲面 policy-only 学不会专家动作”的问题，推进到“R3 中曲率 policy-only 能完整执行并达到 90% 左右覆盖”的状态。当前剩余问题集中在边缘核心漏喷和角点天然不足，不再是轨迹相位崩溃或喷枪姿态失控问题。

因此，后续研究应从“训练更多轮”转向“课程几何与工艺分区规则设计”。
