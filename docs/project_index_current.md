# 当前项目索引

更新时间：2026-07-13

## 当前阶段

项目已从大平面稳定策略进入曲面课程迁移阶段。当前主线不是继续盲目 PPO，而是先确认几何专家课程上限，再用 BC warmup 让 policy-only 复现专家轨迹，最后只在接近达标时做短 PPO polish。

最高优先级研究基线：

```text
docs/project_research_baseline_20260713.md
```

后续代码、实验、论文、奖励函数和点云规划讨论均以该基线为准。项目不再回到“让 PPO 从零学习全部喷涂规划”的方向。

当前研究重点：

- 平面保护模型保持不变：`logs/shape_03_large_phase_speed_final_v1/model_1511.pt`
- R4 低曲率候选已形成保护快照：`logs/protected_checkpoints/curve_rows13_margin8_policy_candidate_v1.pt`
- R3 中曲率主线正在收敛，当前临时候选为：`logs/curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1/model_bc_warmup.pt`
- 当前 R3 主验证课程：`data/blocks/curved_surfaces/cylinder_r3_mid_rows13_singlepass_turn_on_margin1_v1`

## 当前最佳 R3 状态

当前最可用的 R3 policy-only replay 来自 `margin1` 课程和 `paint_deposit_rate=0.0408`：

```text
CSV: logs/replay_metrics/r3_margin1_bc_recovery_rate0408_policy.csv
painted=90.37%
overpaint=0.40%
edge_missed=38.69%
edge_core_missed u-/u+/v-/v+=40.2/34.2/33.3/34.2%
edge_core_high peak=1.71%
CMD_INVALID=2/291
decision=READY_FOR_SHORT_PPO (borderline)
```

短 PPO polish 后没有改善：

```text
CSV: logs/replay_metrics/r3_margin1_rate0408_ppo_policy.csv
painted=90.17%
overpaint=0.35%
edge_missed=39.29%
edge_core_missed u-/u+/v-/v+=41.0/34.2/34.2/34.2%
decision=SAFETY_REVIEW_REQUIRED
```

结论：当前应保留 `margin1 + rate=0.0408` 的 BC 结果作为 R3 临时候选，不把本轮 PPO 视为改进。

## 已验证但暂缓的分支

`cylinder_r3_mid_rows13_singlepass_turn_on_umin0_edgeon_v1` 的 pure teacher 上限较好：

```text
painted=90.67%
overpaint=0.25%
edge_core_missed u-/u+/v-/v+=35.0/34.2/33.3/34.2%
```

但从旧模型或局部 BC 迁移后，policy-only 容易出现入口侧或 `v-` 边缘塌陷，例如 `v-_core_missed` 可达 90% 以上。因此该分支目前只作为几何课程诊断，不作为下一步训练主线。

双模块共享边诊断课程也暂不作为正式训练数据。对同一低曲率连续板材进行人为分块，会诱导策略学习不必要的内部补缝，不符合“低曲率连续区域优先合并”的研究设定。

## 核心代码入口

```text
envs/
  custom_actions.py        动作接口、phase tracking、expert action blend
  custom_observations.py   策略观测、曲面几何观测、专家动作提示
  custom_rewards.py        喷涂、法向、速度、专家动作模仿等奖励
  env_cfg.py               Isaac Lab 环境配置
  gantry_kinematics.py     龙门/喷枪运动学
  surface_metadata.py      平面/圆柱面统一几何接口

scripts/
  train.py                 PPO 训练入口，包含 BC warmup、BC replay、roll-in 与局部样本加权
  play.py                  展示入口，包含喷涂指标、边缘/角点/seam 诊断、CSV 导出和终帧保持
  summarize_replay_metrics.py  replay CSV 终态与过程安全风险汇总，支持多 CSV 对比
  generate_curved_surface_course.py  曲面课程生成，支持 footprint margin 和单侧 clearance
  assess_course_partition.py  课程分区/合并判断工具
  generate_cylinder_shared_edge_pair.py  诊断用共享边课程生成
  plan_r3_edge_ablation.py  生成 R3 边缘工艺消融命令，不直接启动训练
  diagnose_expert_trajectory.py  专家轨迹诊断
```

## 当前文件状态

```text
docs/
  project_index_current.md
  project_research_baseline_20260713.md
  project_status_20260713_r3_mid_curvature_report.md
  r3_edge_ablation_commands_20260713.md
  curve_surface_research_flow_20260630.md
  project_status_20260701_curve_bc_report.md
  archive/historical_20260701/

data/blocks/curved_surfaces/
  R4 低曲率课程与边缘补偿课程
  R3 中曲率 margin/cone/umin 诊断课程
  global_meta.json

logs/
  当前训练结果、候选模型、replay_metrics CSV

code_backup/logs_archive_20260708/
  从 logs 中移出的旧训练 TensorBoard 日志归档
```

## 后续建议

1. 先冻结当前 R3 `margin1 + rate=0.0408` BC 结果为临时候选。
2. 先执行 `docs/r3_edge_ablation_commands_20260713.md` 中的 A-F pure teacher 边缘工艺消融，确认边缘缺漏来自课程、沉积参数还是指标定义。
3. 不继续在 `umin0` BC 分支上追加训练，除非重新设计 BC 数据采样或入口恢复机制。
4. 若必须把 `edge_core_missed u-` 压到 40% 以下，优先做专家课程/几何设计修正，而不是指望 PPO 自发补边。
5. 下一阶段更有研究价值的是进入“真实曲率变化或真实几何拼接”的课程，而不是继续在同一圆柱面内部做人为 seam。
