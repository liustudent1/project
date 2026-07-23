# R3 Edge Ablation Results 2026-07-13

本文件记录 R3 边缘工艺 A-F 消融结果。A-D 已形成有效工艺结论；E/F 原始回放受到 episode 时长不足影响，不能用最后一行直接评价补喷上限。

## A. current_baseline

CSV: `logs/replay_metrics/r3_edge_ablation_A_current_baseline_pure_teacher.csv`

最终 replay 使用 `--footprint_containment_margin 0.000`，课程自身保留 0.001 m footprint clearance。

关键指标：

```text
painted=90.81%
overpaint=0.40%
edge_missed=36.90%
edge_core_missed u-/u+/v-/v+=34.2/34.2/33.3/34.2%
edge_core_high peak=3.42%
CMD_INVALID=1/290
decision=READY_FOR_SAFE_BC_WARMUP
```

阶段判断：

```text
A 是本轮唯一完整通过专家上限门槛的方案，也是下一阶段 BC 的基线。
```

## B. zero_clearance

关键指标：painted 85.14%，overpaint 0.20%，v+ core missed 95.7%，CMD_INVALID 24/290。

结论：课程 clearance 设为精确 0 会把喷幅放在数值边界上，末端 v+ 行大量被 containment 判无效。不能采用 0 clearance；至少保留 A 的 0.001 m 工艺余量。

## C. edge_slow_profile

关键指标：painted 91.26%，overpaint 8.40%，edge core high peak 47.86%。

结论：边缘减速确实提高覆盖和角点沉积，但驻留时间造成不可接受的厚涂。这证明速度补偿方向正确，但 `smoothstep_edge_slow` 强度远超工艺允许范围，不进入 BC。

## D. turn_spray_off

关键指标：painted 87.60%，overpaint 0.00%，u- / u+ core missed 61.5% / 58.1%。

结论：转弯关枪消除了过喷，同时切断了两侧边缘的必要沉积。A 的 `edge_on` 转弯是当前覆盖达标的关键组成，不能整体关闭。

## E. u_edge_fast_pass

原 CSV 含 3 个 episode。前两轮均在 step 3190 超时，最好一轮达到 phase 2937/2976（98.7%）和 painted 90.96%；第三轮刚重置到 phase 1040，旧汇总因此误报 painted 35.06%。

修正后的 episode 选择结果为：painted 90.96%，overpaint 0.64%，edge_missed 36.31%，edge high peak 19.26%。

结论：虽然课程未到终止 hold 段，但安全阈值在此前已经被突破。u 边快速补喷使覆盖略升，却造成局部厚涂和总体过喷超限，因此不进入 BC。76 秒完整回放只具有归档复核价值，不再阻塞主线。

## F. all_edge_fast_pass

原 CSV 含 4 个 episode。前三轮均在 step 3190 超时，最好一轮达到 phase 2953/3114（94.8%）和 painted 90.81%；第四轮重置到 phase 1030，旧汇总误报 painted 34.77%。

修正后的 episode 选择结果为：painted 90.81%，overpaint 0.74%，edge_missed 36.90%，edge high peak 13.33%。

结论：四边补喷课程更长，64 秒不足；但在 94.8% 相位处已同时超过 overpaint 和 edge high 阈值。四边统一补喷会重复覆盖已经合格的边界，不进入 BC。76 秒完整回放只具有归档复核价值。

## Overall conclusion

1. 当前最优工艺是 A：单次 raster、0.001 m footprint clearance、uniform 速度、转弯 edge_on，不追加补喷 pass。
2. B 证明零余量会触发数值边界与 containment 冲突；C 证明边缘减速过强会造成严重厚涂；D 证明转弯整体关枪会造成两侧漏喷。
3. E/F 的旧汇总受到 CSV 多 episode 和 64 秒超时共同影响。修正后两者仍因局部厚涂和过喷被否决；工具链现已改为选择最高完成度 episode，并为归档复核生成 76 秒命令。
4. 研究主线应以 A 进入 safe BC warmup；E/F 仅作为“是否需要显式补喷”的独立风险消融，不应阻塞 A 的推进。
5. 当前剩余缺陷主要集中在角点 missed（A 为 75.0%）。角点未纳入主门槛，后续应作为独立工艺指标研究，而不是通过整条边重复补喷来粗暴修复。

## Policy transfer result

现有 R3 BC checkpoint 在 A 上可以完整、平滑执行：painted 90.37%，overpaint 0.40%，edge_missed 38.69%。与 teacher 相比，总覆盖仅下降 0.44 个百分点，但 u- core missed 从 34.2% 增至 40.2%，视觉上左右转弯边仍存在相对厚涂。

此前同一 BC 候选的短 PPO 已使 edge/core 指标退化，因此本轮不直接进入 PPO。下一轮 G/H 只调整转弯开枪占空比：

- G：转弯中间 50% 开枪；
- H：转弯中间 75% 开枪。

两者先做 pure teacher。目标是在保持 painted >= 90% 的同时降低左右边视觉厚涂、overpaint 和 edge high；未通过 teacher 门槛的方案不进入 BC。

## G/H pure-teacher result

G（转弯中间 50% 开枪）：

```text
painted=90.42%
overpaint=0.10%
edge_missed=38.49%
edge_core_missed u-/u+/v-/v+=37.6/35.9/33.3/34.2%
max_film=1.314
edge_core_high peak=0.00%
decision=SAFETY_REVIEW_REQUIRED
```

G 显著降低边缘沉积和厚涂，但转弯开枪时间不足，整体 edge_missed 超过 38% 门槛。它证明部分开枪方向有效，但 50% 占空比偏低。

H（转弯中间 75% 开枪）：

```text
painted=90.67%
overpaint=0.20%
edge_missed=37.50%
edge_core_missed u-/u+/v-/v+=35.0/34.2/33.3/34.2%
max_film=1.416
edge_core_high peak=0.00%
decision=READY_FOR_SAFE_BC_WARMUP
```

相对 A，H 的 painted 仅下降 0.14 个百分点，但 overpaint 从 0.40% 降至 0.20%，max film 从 1.506 降至 1.416，edge high 从 2.96% 降至 0。H 因此取代 A，成为当前 R3 推荐专家工艺。

下一步先使用现有最佳 R3 BC checkpoint 在 H 上做 policy-only 迁移回放。若策略能够理解新的 turn spray plan 且保持门槛，再冻结候选；若开关枪复现失败，才对 H 做 safe BC refresh。

## H policy transfer result

现有 R3 BC checkpoint 可以在 H 上完整、顺滑地执行，但没有完全复现 H 的转弯脉冲开关：

```text
teacher: painted=90.67%, overpaint=0.20%, edge_missed=37.50%, edge_core_high=0.00%
policy:  painted=90.17%, overpaint=0.30%, edge_missed=39.48%, edge_core_high=4.27%
```

主要 teacher-policy gap 集中在 `u-`：core missed 从 35.0% 升至 41.0%，core high 从 0 升至 4.3%。视觉观察中左右厚涂色带较轻、没有明显过喷，说明 H 的工艺方向正确；数值退化更符合旧策略仍携带 A 的连续转弯喷涂习惯，而不是 H 专家课程本身失效。

因此暂不进行 PPO，也不重新训练运动轨迹。下一步采用 spray-head-only BC：冻结 actor 共享层和五个运动输出，只更新第六维喷枪开关输出，并对专家 ON/OFF 切换窗口加权。目标是在保留现有顺滑轨迹的同时复现 H 的 75% 转弯脉冲。

## H spray-head-only BC result

喷枪输出专用 BC 达到了预期的厚涂抑制效果：

```text
before: overpaint=0.30%, max_film=1.475, edge_core_high=4.27%
after:  overpaint=0.15%, max_film=1.429, edge_core_high=2.56%
```

但 painted 仍为 90.17%，edge_missed 仍为 39.48%，`u-` core missed 仍为 41.0%。三个漏喷指标完全不变，说明喷枪切换已经不再是主瓶颈；继续增加开枪时间只会重新引入厚涂。剩余 teacher-policy gap 来自 `u-` 侧运动落点。

下一步从该 checkpoint 继续做 move2-head-only BC。R3 课程的 `u` 轴对应世界 `x`，主要由动作维 1（move2）控制，因此只更新最终 actor 层的动作行 1，冻结共享层、其余四个运动输出和喷枪输出。新 replay 同时导出实际喷幅中心相对专家表面目标的局部 `u/v` 跟踪误差，避免继续依靠膜厚结果反推轨迹偏差。

## H move2-head-only BC result

move2 专用 BC 未改善覆盖：painted 和 edge_missed 仍为 90.17% / 39.48%，`u-` full/core missed 从 48.1% / 41.0% 小幅退化到 48.9% / 41.9%。虽然 edge core high 继续降至 0.85%，但该变化伴随 `u-` 平均膜厚从 0.387 降至 0.360，不是所需的覆盖改善。

因此拒绝 `curve_cylinder_r3_ablation_H_umin_move2_head_bc_v1` 作为候选，回退到 `curve_cylinder_r3_ablation_H_sprayhead_bc_v1`。本次 `[TRACK_U_MM]` / `[TRACK_V_MM]` 全为 0 也经定位为工具链问题：`play.py` 没有把 waypoint 的 `surface_points` 注入 replay 环境，诊断分支未执行。修复后先重放当前最佳 spray-head checkpoint，取得真实局部偏差，再决定是否需要改变动作维或课程几何。
