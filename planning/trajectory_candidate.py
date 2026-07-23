from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, order=True)
class CandidateKey:
    region_id: str
    candidate_id: str


@dataclass(frozen=True)
class CandidateMetrics:
    coverage: float = 0.0
    underpaint: float = 1.0
    overpaint: float = 0.0
    uniformity: float = 0.0
    path_length: float = 0.0
    spray_time: float = 0.0
    total_time: float = 0.0
    safety_score: float = 1.0
    failure_probability: float = 0.0


@dataclass
class TrajectoryCandidate:
    key: CandidateKey
    rollout_id: str
    entry_pose: np.ndarray
    exit_pose: np.ndarray
    selected_scan_direction: np.ndarray
    task_space_path: np.ndarray
    joint_space_path: np.ndarray
    spray_state_sequence: np.ndarray
    thickness_delta: np.ndarray
    intrinsic_cost: float
    metrics: CandidateMetrics = CandidateMetrics()
    generation_mode: str = "independent_rollout"
    reverse_variant_of: CandidateKey | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.entry_pose = np.asarray(self.entry_pose, dtype=np.float64)
        self.exit_pose = np.asarray(self.exit_pose, dtype=np.float64)
        self.selected_scan_direction = np.asarray(self.selected_scan_direction, dtype=np.float64)
        self.task_space_path = np.asarray(self.task_space_path, dtype=np.float64)
        self.joint_space_path = np.asarray(self.joint_space_path, dtype=np.float64)
        self.spray_state_sequence = np.asarray(self.spray_state_sequence, dtype=bool)
        self.thickness_delta = np.asarray(self.thickness_delta, dtype=np.float64)
        n = len(self.task_space_path)
        if len(self.joint_space_path) != n or len(self.spray_state_sequence) != n:
            raise ValueError(f"path lengths disagree for {self.key}")
        if self.generation_mode == "array_reverse":
            raise ValueError("reverse candidates must come from an independent rollout")
        if self.reverse_variant_of is not None and self.rollout_id == str(self.reverse_variant_of):
            raise ValueError("reverse candidates must have a distinct rollout_id")

    @property
    def region_id(self) -> str:
        return self.key.region_id
