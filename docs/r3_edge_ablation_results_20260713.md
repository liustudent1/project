# R3 Edge Ablation Results 2026-07-13

本文件记录 R3 边缘工艺 A-F 消融的阶段结果。完整结论需等待 A-F 全部完成后再给出。

## A. current_baseline

CSV: `logs/replay_metrics/r3_edge_ablation_A_current_baseline_pure_teacher.csv`

原始 replay 命令使用 `--footprint_containment_margin 0.001`。该设置与课程生成时的 `--footprint_margin_clearance 0.001` 叠加后过严，导致边界行被判为无效喷涂，结果不能作为专家上限结论。

关键指标：

```text
painted=84.99%
overpaint=0.15%
edge_missed=53.37%
edge_core_missed u-/u+/v-/v+=37.6/36.8/33.3/95.7%
CMD_INVALID=24/290
decision=SAFETY_REVIEW_REQUIRED
```

阶段判断：

```text
该 A 结果主要暴露 replay containment margin 设置过严，而不是证明当前 baseline 课程上限差。
后续 A-F 应使用 --footprint_containment_margin 0.000 重新评估。
```
