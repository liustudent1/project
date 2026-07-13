# Handoff Summary - Large Plate Terminal Planning - 2026-06-18

## 当前重点

本阶段继续研究 `flat_shapes/var_03_large` 大平板喷涂。目标从单纯提高覆盖率，转为同时满足：

- 专家轨迹喷枪法向正确；
- 喷幅不越过当前分块边界；
- 末端能够关枪，为后续路径或分块拼接留出安全状态；
- 控制端点堆漆和末端行未完成问题；
- 保留后续自主规划扩展空间。

## 最新模型

当前最新训练结果：

```text
D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt
```

最后训练摘要：

```text
Learning iteration 1480/1481
Mean reward: 1218605.77
Mean episode length: 2400.00
Episode_Reward/path_tracking: 5043.8936
Episode_Reward/joint_trajectory_tracking: 5526.0732
Episode_Reward/rotary_trajectory_tracking: 4822.5835
Episode_Reward/paint_coverage: 186.3190
Episode_Reward/spray_alignment: 1409.3344
Episode_Termination/time_out: 1.0000
Episode_Termination/collision: 0.0000
Episode_Termination/invalid_spray: 0.0000
```

展示观察：

```text
Angle to normal: about 0.75 deg
Footprint outside: 0.0 %
Painted: about 70.5 %
Max film: about 1.08
Edge missed: about 86.5 %
```

结论：法向、距离、喷幅越界和末端关枪已经明显改善；末端/行端局部堆漆和边缘覆盖不足仍未完全解决。

## 已修复的关键问题

### 1. 专家轨迹 4 度偏角问题

新增诊断脚本：

```text
scripts/diagnose_expert_trajectory.py
```

诊断发现：

```text
早期备份 20260616_153527:
  expert angle = 0.0000 deg

后续版本 20260616_161533 起:
  expert angle = 4.3527 deg
```

根因：`envs/gantry_kinematics.py` 中 `normal_to_rotary_joints()` 为了让工具 `+Y` 对齐扫描方向，在近似竖直法向时替换了 yaw。当前大板法向有小倾角，不是真正 yaw 奇异，替换 yaw 后导致喷枪 `+X` 不再严格对准板材法向。

修复：只有法向几乎完全竖直且水平分量接近 0 时，才允许用扫描方向选择 yaw。修复后当前专家轨迹：

```text
expert angle all: 0.0000 deg
expert angle spray-on: 0.0000 deg
ray hit vs planned surface: 0.0000 m
```

### 2. 喷幅不越界约束

`scripts/generate_block_waypoints.py` 新增：

```text
--contain_spray_footprint
```

作用：生成轨迹时按喷幅半径保留边界，让 spray-on footprint 不越过当前分块边界。

当前专家轨迹诊断：

```text
spray center outside panel: 0.00 %
footprint any outside panel: 0.00 %
footprint sample outside mean: 0.00 %
```

### 3. 终端关枪保持

新增：

```text
--terminal_off_hold_steps
```

当前使用：

```text
--terminal_off_hold_steps 60
```

作用：完整走完主 raster 后，最后 60 步保持末端位置并关枪。修复了旧专家轨迹 `last_on=2399`，即 episode 最后一帧仍在喷的问题。

当前尾段：

```text
last_on=2339
最后 60 步 spray_mask=False
```

### 4. 行端提前关枪

新增：

```text
--spray_boundary_inset
```

当前使用：

```text
--spray_boundary_inset 0.04
```

作用：在每条喷涂行两端提前关枪，避免行端/换向/终止附近减速时继续堆漆。

当前专家轨迹：

```text
rows=16
steps=2400
spray_on=2016/2400
spray_boundary_inset=0.04
```

该修改没有显著消除截图中的端点黄斑，说明热点可能来自实际执行局部低速或沉积模型按 step 累积，而不是专家轨迹分配给最后一行更多时间。

## 当前 active 专家轨迹

生成命令：

```powershell
python scripts\generate_block_waypoints.py --block flat_shapes/var_03_large --margin 0.16 --overscan 0.08 --spray_lead 0.04 --reverse_spray_lead_extra 0.04 --spray_boundary_inset 0.04 --rows 16 --total_steps 2400 --tool_y_alignment reverse_sweep --final_exit 0.0 --tail_spray_off_steps 0 --terminal_off_hold_steps 60 --sweep_axis long_axis --contain_spray_footprint
```

诊断命令：

```powershell
python scripts\diagnose_expert_trajectory.py --block flat_shapes/var_03_large
```

诊断摘要：

```text
steps=2400
spray_on=2016/2400
rows=16
margin=0.16
contain_spray_footprint=True
expert angle spray-on: 0.0000 deg
footprint any outside panel: 0.00 %
```

## 仍待解决的问题

### 1. 行端/末端局部堆漆

表现：

- 最后一行和倒数几行端部仍有黄色热点；
- `Max film` 约 1.08；
- `Painted CV` 约 0.20；
- `P90/P10` 约 1.56。

当前判断：

```text
专家轨迹每行喷涂段长度和步数基本一致，专家本身没有最后一行明显变慢。
热点更可能来自策略执行在行端/终端附近实际速度下降，而漆膜沉积仍按 step 积累。
```

后续更合理方向：

- 在 `play.py` 和奖励沉积模型中加入按实际移动距离/速度归一的沉积计算；
- 增加端点局部速度诊断；
- 边缘覆盖不要由主 raster 在急停点硬喷，应交给边界 pass 或分块拼接 pass。

### 2. 边缘覆盖不足

当前 `Edge missed` 仍很高，约 85% 以上。这是 `contain_spray_footprint=True` 和 `margin=0.16` 下的预期代价：主扫描不能为了覆盖边缘而把喷幅喷到分块外。

后续方向：

```text
主 raster：只负责安全内部覆盖，不越界。
边界 pass：喷枪中心沿板内一圈走，喷幅贴边但不越界。
分块拼接：相邻分块可通过全局允许区域共享边界带覆盖。
```

## 当前推荐停止点

当前训练不建议继续盲训。应该先将成果整理为报告截图和阶段总结，然后进入下一阶段设计：

1. 速度归一沉积模型；
2. 边界 pass；
3. 分块安全区/允许区/禁喷区建模；
4. 从专家轨迹跟踪逐步过渡到局部自主规划。

