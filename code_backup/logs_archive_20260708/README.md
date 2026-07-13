# Logs Archive 2026-07-08

本目录用于暂存从 `logs/` 移出的旧训练输出，便于保持当前训练工作区简洁。

本次保留在 `logs/` 的目录：

- `protected_checkpoints`
- `shape_03_large_phase_speed_final_v1`
- `curve_cylinder_r4_rows13_turn_on_margin8_safe_bc_v1`
- `replay_metrics`

本次归档原则：

- 保留当前曲面课程推进所需的 margin8 safe BC checkpoint。
- 保留平面保护 baseline。
- 保留 replay metrics，便于继续汇总当前结果。
- 将 rows10、rows11、旧 rows13、早期 painting_robot、shape_00、旧 shape_03、var_* 等历史实验输出移出 `logs/`。
