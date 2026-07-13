# 项目文件整理清单

日期：2026-07-13

## 1. 当前保留的活动文件

### 代码与配置

```text
envs/
scripts/
vision/
source/
data/blocks/
```

这些目录保留在项目主体中，仍是后续训练、展示、课程生成和诊断的工作基础。

### 当前活动日志

`logs/` 已收缩为当前主线需要的最小集合：

```text
logs/shape_03_large_phase_speed_final_v1
logs/protected_checkpoints
logs/curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1
logs/replay_metrics
```

含义：

- `shape_03_large_phase_speed_final_v1`：平面保护模型来源；
- `protected_checkpoints`：当前保护 checkpoint；
- `curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1`：当前 R3 临时候选；
- `replay_metrics`：仅保留当前研究判断需要的关键 CSV。

### 当前保留的关键 replay CSV

```text
logs/replay_metrics/r3_margin1_bc_recovery_rate0408_policy.csv
logs/replay_metrics/r3_margin1_rate0408_ppo_policy.csv
logs/replay_metrics/r3_rows13_margin1_pure_teacher_edge_diag.csv
logs/replay_metrics/r3_rows13_umin0_edgeon_pure_teacher_edge_diag.csv
logs/replay_metrics/r3_umin0_edgeon_from_old_bc_policy.csv
logs/replay_metrics/rows13_turn_on_margin8_safe_bc_policy_smooth.csv
logs/replay_metrics/rows13_turn_on_margin8_ppo1560_policy_review.csv
```

这些 CSV 分别覆盖当前 R3 候选、PPO 未改善证据、R3 pure teacher 上限、`umin0` 几何上限与失败迁移证据、R4 已保护候选证据。

## 2. 已归档内容

活动 `logs/` 中的旧实验目录和旧 replay CSV 已移动到：

```text
code_backup/project_file_cleanup_20260713/logs
code_backup/project_file_cleanup_20260713/replay_metrics
```

该目录是本地研究备份，不再作为当前项目主体参与 Git 提交。

上次提交中进入 Git 的旧 TensorBoard 日志归档：

```text
code_backup/logs_archive_20260708
```

保留为本地备份，但从 Git 跟踪中移出，避免后续仓库继续膨胀。

## 3. Git 忽略规则

新增忽略：

```text
code_backup/logs_archive_*/
code_backup/project_file_cleanup_*/
```

目的：

- 允许本地保存训练归档；
- 避免 TensorBoard、旧模型日志和历史 CSV 继续进入提交；
- 保持 Git 提交面聚焦在代码、课程配置和研究文档。

## 4. 当前研究主线

当前路线不再是“继续堆 PPO 轮数”，而是：

```text
专家课程几何设计
-> pure teacher 上限验证
-> BC warmup 复现专家动作
-> policy-only replay 安全审查
-> 必要时短 PPO polish
-> 进入下一曲率或真实分区/拼接课程
```

当前 R3 主线临时候选：

```text
block: curved_surfaces/cylinder_r3_mid_rows13_singlepass_turn_on_margin1_v1
checkpoint: logs/curve_cylinder_r3_rows13_margin1_safe_bc_recovery_v1/model_bc_warmup.pt
replay rate: paint_deposit_rate=0.0408
```

关键结论：

- 当前 policy-only 已能完整执行 R3 中曲率喷涂；
- 覆盖率可达约 90%；
- 主要瓶颈已从“轨迹学不会”转为 “u- 边缘核心漏喷略高”；
- 短 PPO 没有改善该瓶颈；
- 后续更应优化课程几何和真实分区设计，而不是继续盲训。

## 5. 给外部专业设计评审的核心问题

建议请外部评审重点看以下问题：

1. 曲率连续区域是否应合并为一个 raster，而不是人为分块；
2. 真实几何接缝、曲率突变和工艺边界应如何定义 seam pass；
3. 边缘漏喷与边缘过厚之间的工艺容忍区间如何设定；
4. 当前角点漏喷是否应作为正式失败条件，还是作为喷涂工艺的补充流程处理；
5. R3/R4 单圆柱课程之后，下一步应进入哪类真实零件几何。
