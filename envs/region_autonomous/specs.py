from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RegionAutonomousConfig:
    mode: str = "region_autonomous"
    action_adapter_mode: str = "joint_delta"
    action_dim: int = 6
    load_expert_data: bool = False
    enable_finish_action: bool = False
    pose_randomization_level: int = 0
    grid_height: int = 16
    grid_width: int = 16
    control_frequency_hz: float = 50.0
    episode_length_steps: int = 2400
    target_film: float = 1.0
    minimum_film: float = 0.80
    maximum_film: float = 1.25
    core_coverage_threshold: float = 0.95
    core_underpaint_limit: float = 0.05
    overpaint_limit: float | None = None
    forbidden_cell_threshold: float = 0.01
    forbidden_affected_area_limit: float = 0.005
    forbidden_deposition_ratio_limit: float = 0.001
    exit_tolerance_m: float = 0.04
    exit_direction_tolerance_deg: float = 10.0
    exit_consecutive_steps: int = 3
    joint_delta_scale_rad: float = 0.025
    task_translation_scale_m: float = 0.010
    task_rotation_scale_rad: float = 0.035

    def __post_init__(self) -> None:
        if self.mode != "region_autonomous":
            raise ValueError("mode must remain region_autonomous")
        if self.action_adapter_mode not in {"joint_delta", "local_task_delta"}:
            raise ValueError("unsupported autonomous action adapter")
        if self.action_dim != 6 or self.load_expert_data or self.enable_finish_action:
            raise ValueError("the first autonomous baseline must remain expert-free with six actions and no finish action")
        if self.pose_randomization_level < 0:
            raise ValueError("pose randomization level must be non-negative")
        if self.grid_height <= 0 or self.grid_width <= 0:
            raise ValueError("grid dimensions must be positive")
        if not 0.0 < self.minimum_film <= self.target_film <= self.maximum_film:
            raise ValueError("film thresholds must be ordered")
        if self.forbidden_cell_threshold < 0.0:
            raise ValueError("forbidden_cell_threshold must be non-negative")
        if not 0.0 <= self.forbidden_affected_area_limit <= 1.0:
            raise ValueError("forbidden_affected_area_limit must lie in [0, 1]")
        if self.forbidden_deposition_ratio_limit < 0.0:
            raise ValueError("forbidden_deposition_ratio_limit must be non-negative")
        if self.episode_length_steps <= 0 or self.control_frequency_hz <= 0.0:
            raise ValueError("episode timing must be positive")
        if self.exit_consecutive_steps <= 0:
            raise ValueError("exit_consecutive_steps must be positive")

    @property
    def episode_length_s(self) -> float:
        return self.episode_length_steps / self.control_frequency_hz
