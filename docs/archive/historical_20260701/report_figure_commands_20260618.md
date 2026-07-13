# Report Figure Commands - 2026-06-18

以下命令用于报告截图。建议统一使用当前大板最佳阶段模型：

```text
D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt
```

除非特别说明，截图时可以手动旋转视角并暂停在合适画面。

## 图 1 喷涂机器人 Isaac Lab 仿真环境

用途：展示龙门架、机械臂、喷枪、板材整体环境已经搭建完成。

推荐命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt --episode_length_s 48.0 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 8 --paint_vis_max_points 2500 --spray_cone_rays 12 --spray_cone_rings 2 --show_spray_metrics
```

截图建议：

```text
拉远视角，完整包含龙门架横梁、立柱、末端喷枪和整块板材。
```

## 图 2 喷枪喷锥可视化效果

用途：展示喷涂方向、喷锥和喷幅可视化。

推荐命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt --episode_length_s 48.0 --paint_deposit_rate 0.058 --paint_vis_mode both --paint_vis_interval 1 --paint_heatmap_interval 8 --paint_vis_max_points 2500 --spray_cone_rays 24 --spray_cone_rings 3 --show_spray_metrics
```

截图建议：

```text
靠近喷枪末端，等待 Spray: ON，保证喷锥清晰指向板面。
```

## 图 3 板材喷涂热力图效果

用途：展示板材表面漆膜沉积分布，可直观看到覆盖、漏喷、局部厚膜。

推荐命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt --episode_length_s 48.0 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

截图建议：

```text
选择俯视或斜俯视角，让整块板材和 Spray Metrics 都可见。
```

## 表 1 Spray Metrics 主要评价指标

建议表格字段：

```text
Angle to normal: 喷枪方向与板材法向夹角，越小越接近垂直喷涂。
Standoff: 喷枪到板面的距离，用于评估喷涂工艺距离是否稳定。
Spray: 当前喷枪状态，ON/OFF/CMD_INVALID。
Painted: 达到当前覆盖阈值的板面比例。
Overpaint: 超过厚膜阈值的板面比例。
Footprint outside: 当前喷幅落到板材外的比例，用于分块喷涂安全约束。
Mean film: 平均漆膜厚度。
Max film: 最大漆膜厚度，用于观察局部堆漆。
Missed/Thin: 未覆盖/薄涂比例。
Edge missed: 边缘带未覆盖比例。
Painted CV: 已覆盖区域膜厚变异系数，越低越均匀。
P90/P10: 已覆盖区域高低膜厚比，越低越均匀。
Median band: 已覆盖区域中位数附近膜厚比例，越高越均匀。
Film P10/P50/P90: 已覆盖区域膜厚分位数。
```

## 图 4 PPO 训练流程与奖励函数组成图

可用于 Word/PPT 的 Mermaid 流程图：

```mermaid
flowchart LR
    A["板材/分块几何输入"] --> B["专家轨迹生成"]
    B --> C["轨迹诊断: 法向角/喷幅越界/关节限位"]
    C --> D["Isaac Lab 环境回放"]
    D --> E["PPO 策略训练"]
    E --> F["奖励函数约束"]
    F --> F1["路径跟踪"]
    F --> F2["关节/姿态跟踪"]
    F --> F3["喷枪法向对齐"]
    F --> F4["喷幅禁越界"]
    F --> F5["覆盖与均匀性"]
    F --> F6["喷枪开关节奏"]
    E --> G["Spray Metrics 评价"]
    G --> H["热力图与报告截图"]
    G --> I["下一阶段: 边界 pass / 分块拼接 / 自主规划"]
```

## 图 5 训练奖励或关键指标变化曲线

当前没有单独导出的正式曲线图。建议先截训练终端日志，展示关键训练指标已稳定。

推荐截图内容：

```text
Learning iteration 1480/1481
Mean reward: 1218605.77
Mean episode length: 2400.00
spray_alignment: 1409.3344
collision: 0.0000
invalid_spray: 0.0000
```

如果后续需要正式曲线，建议再写脚本从 TensorBoard event 文件导出 reward、spray_alignment、paint_coverage 曲线。

## 图 6 当前大平板模型回放效果

用途：展示当前最有代表性的阶段性模型，而不是旧 `model_1248.pt` / `model_1277.pt`。

推荐命令：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_03_large --checkpoint D:\arm_project\logs\shape_03_large_row_end_off_v1\model_1480.pt --episode_length_s 48.0 --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

截图建议：

```text
等待接近喷涂结束或刚结束，展示最终热力图、法向角接近 1 deg、Footprint outside=0.0%。
```

## 备选：宽平板保护模型回放

如果报告需要展示从宽板到大板的阶段演进，可以补充宽板保护模型：

```powershell
D:\IsaacLab\isaaclab.bat -p scripts\play.py --block flat_shapes/var_00_wide --checkpoint D:\arm_project\logs\shape_00_wide_safe_continue\model_1277.pt --paint_deposit_rate 0.058 --paint_vis_mode heatmap --paint_vis_interval 1 --paint_heatmap_interval 4 --paint_vis_max_points 4000 --spray_cone_rays 16 --spray_cone_rings 2 --show_spray_metrics
```

