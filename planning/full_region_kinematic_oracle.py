"""Pure validation and metrics helpers for Gate M6.2.

This module only consumes the frozen M6R archive.  It never imports the search
entry point and cannot regenerate lanes or joint targets.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
)
from planning.diagnostic_spray_path import DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
from planning.rule_based_full_region_path import (
    HASHED_ARRAY_NAMES,
    RuleBasedFullRegionPlan,
    load_rule_based_full_region_plan,
)


FROZEN_PLAN_HASH = "5fe7b5eaaa61a2e325f467522bddc42e1e345da52839e739c0fa70c2b08f3f94"
FROZEN_SEARCH_HASH = "92aa3a3e0c624c0378be16c1f8863cd9897ded7ca29ffe870836d84f033fa356"
FROZEN_REGION_ID = "region_m6_reachable_001"
FROZEN_TOTAL_STEPS = 1623
FROZEN_SPRAY_STEPS = 1360
FROZEN_LANE_COUNT = 5


@dataclass(frozen=True)
class FrozenFullRegionInput:
    source_root: Path
    plan_directory: Path
    plan: RuleBasedFullRegionPlan
    integrity: dict[str, object]


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def phase_and_lane_contract(plan: RuleBasedFullRegionPlan) -> dict[str, object]:
    phases = np.asarray(plan.baseline_phase)
    lanes = np.asarray(plan.lane_index, dtype=np.int32)
    request = np.asarray(plan.spray_request, dtype=bool)
    spray_phase = phases == "spray_lane"
    if not np.array_equal(request, spray_phase):
        raise ValueError("frozen spray_request disagrees with baseline_phase")
    lane_runs: dict[str, list[int]] = {}
    direction_signs: list[int] = []
    direction_reversals: dict[str, int] = {}
    along_axis = 0 if plan.selected_scan_axis == "u_forward" else 1
    for lane in range(FROZEN_LANE_COUNT):
        indices = np.flatnonzero(request & (lanes == lane))
        if len(indices) < 2 or not np.all(np.diff(indices) == 1):
            raise ValueError(f"lane {lane} is not one contiguous spray interval")
        lane_runs[str(lane)] = [int(indices[0]), int(indices[-1])]
        positions = np.asarray(plan.surface_reference_points[indices], dtype=np.float64)
        difference = np.diff(positions, axis=0)
        dominant = difference[:, along_axis]
        nonzero = dominant[np.abs(dominant) > 1.0e-9]
        if not len(nonzero):
            raise ValueError(f"lane {lane} has no along-track motion")
        sign = 1 if float(np.median(nonzero)) > 0.0 else -1
        direction_signs.append(sign)
        direction_reversals[str(lane)] = int(np.count_nonzero(np.sign(nonzero) != sign))
    if any(direction_signs[index] == direction_signs[index - 1] for index in range(1, len(direction_signs))):
        raise ValueError("adjacent frozen lanes do not alternate direction")
    if any(direction_reversals.values()):
        raise ValueError("a frozen lane reverses direction internally")
    off = phases != "spray_lane"
    if np.any(request[off]):
        raise ValueError("an off phase requests spray")
    return {
        "lane_runs_inclusive": lane_runs,
        "lane_direction_signs": direction_signs,
        "lane_internal_direction_reversals": direction_reversals,
        "off_phase_request_count": int(np.count_nonzero(request[off])),
    }


def load_frozen_full_region_input(source_root: str | Path) -> FrozenFullRegionInput:
    root = Path(source_root).resolve()
    plan_directory = root / "rule_based_plan"
    manifest_path = plan_directory / "rule_based_full_region_manifest.json"
    static_validation_path = root / "m6r_static_validation.json"
    if not manifest_path.is_file() or not static_validation_path.is_file():
        raise FileNotFoundError("M6.2 requires the frozen M6R root with rule_based_plan and validation")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    static_validation = json.loads(static_validation_path.read_text(encoding="utf-8"))
    plan = load_rule_based_full_region_plan(plan_directory)
    search_hash = str(manifest.get("search", {}).get("search_hash", ""))
    required = {
        "region_id": (manifest.get("region_id"), FROZEN_REGION_ID),
        "plan_hash": (plan.plan_hash, FROZEN_PLAN_HASH),
        "search_hash": (search_hash, FROZEN_SEARCH_HASH),
        "total_steps": (len(plan.timestamps), FROZEN_TOTAL_STEPS),
        "spray_steps": (int(np.count_nonzero(plan.spray_request)), FROZEN_SPRAY_STEPS),
        "lane_count": (int(manifest.get("lane_count", -1)), FROZEN_LANE_COUNT),
        "entry": (plan.selected_entry, "entry_001"),
        "exit": (plan.selected_exit, "exit_right"),
        "scan_axis": (plan.selected_scan_axis, "u_forward"),
        "tcp_contract": (manifest.get("tcp_frame_contract_hash"), TCP_FRAME_CONTRACT_HASH),
        "deposition_contract": (manifest.get("deposition_model_contract_hash"), DEPOSITION_MODEL_CONTRACT_HASH),
        "static_validation": (static_validation.get("status"), "PASS"),
    }
    mismatches = {name: {"actual": actual, "expected": expected} for name, (actual, expected) in required.items() if actual != expected}
    if mismatches:
        raise ValueError(f"frozen M6.2 input contract mismatch: {mismatches}")
    arrays: dict[str, object] = {}
    for name in HASHED_ARRAY_NAMES:
        value = np.asarray(getattr(plan, name))
        digest = array_sha256(value)
        claimed = str(manifest["array_hashes"][name])
        if digest != claimed:
            raise ValueError(f"frozen M6.2 array hash mismatch: {name}")
        arrays[name] = {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": digest}
    phase_contract = phase_and_lane_contract(plan)
    integrity = {
        "status": "PASS",
        "source_root": str(root),
        "plan_directory": str(plan_directory),
        "region_id": FROZEN_REGION_ID,
        "plan_hash": plan.plan_hash,
        "search_hash": search_hash,
        "total_steps": len(plan.timestamps),
        "spray_steps": int(np.count_nonzero(plan.spray_request)),
        "lane_count": FROZEN_LANE_COUNT,
        "entry_id": plan.selected_entry,
        "exit_id": plan.selected_exit,
        "scan_axis": plan.selected_scan_axis,
        "arrays": arrays,
        "phase_contract": phase_contract,
        "plan_generation_performed": False,
    }
    return FrozenFullRegionInput(root, plan_directory, plan, integrity)


def region_flat_masks(task) -> dict[str, np.ndarray]:
    grid = task.region.grid
    valid = np.asarray(grid["valid_mask"], dtype=bool).reshape(-1)
    target = np.asarray(grid["current_target_mask"], dtype=bool).reshape(-1) & valid
    forbidden = np.asarray(grid["hard_forbidden_mask"], dtype=bool).reshape(-1)
    seam = np.asarray(grid["artificial_seam_mask"], dtype=bool).reshape(-1) & valid & ~target
    neighbor = np.asarray(grid["neighbor_region_mask"], dtype=bool).reshape(-1) & valid & ~target
    allowed = valid & ~forbidden & (target | seam | neighbor)
    distance = np.asarray(grid["boundary_distance_grid"], dtype=np.float64).reshape(-1)
    radius = math.tan(math.radians(CANONICAL_DEPOSITION_MODEL_CONFIG.cone_half_angle_deg)) * CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m
    half_diagonal = 0.5 * math.hypot(float(task.grid_spacing_u), float(task.grid_spacing_v))
    boundary = target & (distance <= radius + half_diagonal + 1.0e-9)
    core = target & ~boundary
    return {
        "valid": valid,
        "target": target,
        "core": core,
        "boundary": boundary,
        "seam": seam,
        "neighbor": neighbor,
        "forbidden": forbidden,
        "allowed": allowed,
        "invalid": ~valid,
        "outside_allowed": valid & ~allowed,
    }


def _mask_quality(values: np.ndarray, mask: np.ndarray) -> dict[str, object]:
    selected = np.asarray(values, dtype=np.float64).reshape(-1)[mask]
    if not len(selected):
        return {"cell_count": 0, "sum": 0.0, "mean": 0.0, "max": 0.0, "coverage": 0.0, "underpaint_ratio": 0.0, "overpaint_ratio": 0.0, "saturation_ratio": 0.0}
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    return {
        "cell_count": int(len(selected)),
        "sum": float(np.sum(selected, dtype=np.float64)),
        "mean": float(np.mean(selected)),
        "max": float(np.max(selected)),
        "coverage": float(np.mean(selected >= config.h_min)),
        "underpaint_ratio": float(np.mean(selected < config.h_min)),
        "overpaint_ratio": float(np.mean(selected > config.h_max)),
        "saturation_ratio": float(np.mean(selected >= config.max_accumulated_thickness)),
    }


def quality_metrics(thickness: np.ndarray, task) -> dict[str, object]:
    masks = region_flat_masks(task)
    values = np.asarray(thickness, dtype=np.float32).reshape(-1)
    result = {name: _mask_quality(values, masks[name]) for name in ("target", "core", "boundary", "seam", "neighbor", "forbidden", "invalid", "outside_allowed")}
    result["all_finite"] = bool(np.isfinite(values).all())
    result["global_max"] = float(np.max(values))
    return result


def angle_error_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(left * right, axis=1), -1.0, 1.0)))


def compare_thickness_maps(expected: np.ndarray, actual: np.ndarray, task, cell_positions: np.ndarray) -> dict[str, object]:
    expected = np.asarray(expected, dtype=np.float32).reshape(-1)
    actual = np.asarray(actual, dtype=np.float32).reshape(-1)
    masks = region_flat_masks(task)
    target = masks["target"]
    difference = actual[target].astype(np.float64) - expected[target].astype(np.float64)
    expected_affected = expected > 0.0
    actual_affected = actual > 0.0
    union = np.count_nonzero(expected_affected | actual_affected)
    intersection = np.count_nonzero(expected_affected & actual_affected)
    def centroid(values: np.ndarray) -> np.ndarray:
        weight = values[target].astype(np.float64)
        return np.average(np.asarray(cell_positions)[target], axis=0, weights=weight)
    expected_quality = quality_metrics(expected, task)
    actual_quality = quality_metrics(actual, task)
    expected_total = float(np.sum(expected[target], dtype=np.float64))
    actual_total = float(np.sum(actual[target], dtype=np.float64))
    return {
        "target_map_rmse": float(np.sqrt(np.mean(difference**2))),
        "target_map_max_abs_difference": float(np.max(np.abs(difference))),
        "target_total_deposition_relative_difference": abs(actual_total - expected_total) / max(abs(expected_total), 1.0e-12),
        "target_mean_relative_difference": abs(float(actual_quality["target"]["mean"]) - float(expected_quality["target"]["mean"])) / max(abs(float(expected_quality["target"]["mean"])), 1.0e-12),
        "affected_cell_jaccard": float(intersection / union) if union else 1.0,
        "deposition_centroid_distance_m": float(np.linalg.norm(centroid(actual) - centroid(expected))),
        "coverage_difference": float(actual_quality["target"]["coverage"]) - float(expected_quality["target"]["coverage"]),
        "underpaint_difference": float(actual_quality["target"]["underpaint_ratio"]) - float(expected_quality["target"]["underpaint_ratio"]),
        "overpaint_difference": float(actual_quality["target"]["overpaint_ratio"]) - float(expected_quality["target"]["overpaint_ratio"]),
        "seam_deposition_difference": float(actual_quality["seam"]["sum"]) - float(expected_quality["seam"]["sum"]),
        "expected_quality": expected_quality,
        "actual_quality": actual_quality,
    }


def runtime_joint_margin(joints: np.ndarray) -> float:
    values = np.asarray(joints, dtype=np.float64)
    contract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
    lower = np.asarray(contract.runtime_lower)
    upper = np.asarray(contract.runtime_upper)
    normalized = np.minimum((values - lower) / (upper - lower), (upper - values) / (upper - lower))
    return float(np.min(normalized))
