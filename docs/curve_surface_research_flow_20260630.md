# 曲面喷涂迁移研究流程 - 2026-06-30

## 1. 当前研究目标

本阶段从大平面稳定喷涂策略迁移到低曲率圆柱面补漆/喷涂课程。目标不是直接追求某一次 replay 的覆盖率最高，而是建立一条可复现实验链：

1. 几何专家轨迹可达；
2. 教师辅助执行能完成曲面覆盖；
3. raw policy 在没有教师动作混入时也能完成完整 raster；
4. 再逐步优化漆膜均匀性、边界覆盖和路径平顺性。

当前曲面 block：

```text
curved_surfaces/cylinder_r4_low_rows10_v1
```

平面保护模型：

```text
D:\arm_project\logs\shape_03_large_phase_speed_final_v1\model_1511.pt
```

## 2. 阶段判断

当前截图结果说明：

- 教师辅助 `expert_action_blend=0.95` 能得到较完整覆盖，说明曲面专家轨迹、曲面几何投影和沉积模型基本可用。
- 策略独立 replay 仍只完成约前半段，法向角偏到约 11 deg，说明 raw policy 没有学会曲面动作。
- 新增 action diagnostics 显示 policy-only 的旋转 action RMSE 仍明显偏高，喷枪动作误差也不低，因此问题不是单纯 paint reward 权重，而是动作模仿没有真正进入 actor。

因此后续不应继续盲目堆 `expert_action_blend` 或继续从失败 policy-only 分支续训。应先引入 PPO 前的行为克隆 warmup，让 actor 直接拟合专家相对动作，再进入低学习率 PPO 微调。

## 3. 推荐实验链

### 3.1 专家/教师验证

目的：确认课程本身可执行。

观察：

- `Angle to normal` 应接近 0 deg；
- `Footprint outside` 应为 0；
- `Painted` 应接近 85%；
- `Overpaint` 应低于约 1%；
- `Action RMSE` 不作为教师可行性指标，只用于判断 raw policy 与 expert 的差距。

### 3.2 BC warmup

目的：在 PPO 前直接训练 actor 输出专家相对动作。

关键思想：

- 用当前环境观测作为 actor 输入；
- 用专家下一步关节相对动作和 spray mask 作为监督标签；
- 用专家动作推进环境，使采样状态保持在专家轨迹附近；
- 只训练 actor，不训练 critic；
- warmup 后保存 `model_bc_warmup.pt`，可以先做 policy-only replay。

### 3.3 PPO 微调

目的：让 BC 后的策略适配真实动力学、沉积奖励、边界惩罚和速度约束。

建议：

- `expert_action_blend` 仍可保留高值作为早期稳定器；
- 但评价必须以 policy-only replay 为准；
- 若 policy-only 已能超过 `Trajectory phase > 1500/2145`，再进入 `0.95 -> 0.75 -> 0.50 -> 0.25 -> 0.0` 退火。

### 3.4 平顺性和漆膜优化

只有在 policy-only 能完整或接近完整执行后，再处理：

- 曲面路径端部不平顺；
- 行间厚度波动；
- 边缘 missed；
- rows10/rows11 与流量组合；
- 速度归一沉积和边界 pass。

## 4. 观察标准

policy-only replay 是核心指标：

```text
Trajectory phase: 目标先超过 1500/2145，再追求 2000/2145+
Angle to normal: 尽量低于 3 deg，不能长期 10 deg+
Painted: 先超过 60%，再追求 80%+
Footprint outside: 0%
TCP speed: 不应长期接近 0
Action RMSE rot: 不应长期高于平移误差
Spray action p/e/err: err 不应长期接近 0.5-1.0
```

如果 BC warmup 后 policy-only 仍明显失败，下一步应做更强的离线/在线 BC 数据集训练，而不是继续只调 PPO reward。
