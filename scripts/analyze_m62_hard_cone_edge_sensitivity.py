from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.archive_schema import file_hash
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.full_region_kinematic_oracle import (
    angle_error_deg,
    compare_thickness_maps,
    quality_metrics,
    region_flat_masks,
)
from planning.hard_cone_edge_sensitivity import (
    classify_edge_difference,
    classify_edge_ambiguity,
    derived_edge_band,
    hard_cone_geometry,
    integer_step_multiple,
    lane_endpoint_kind,
    recompute_expected_runtime_pair,
    request_without_effective_indices,
    resolution_recommendation,
    stable_cell_metrics,
)


DEFAULT_INPUT = PROJECT_ROOT / "logs" / "gate_m62_20260724_oracle_001"


def _json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    return file_hash(path)


def _array_equal_details(actual: np.ndarray, archived: np.ndarray) -> dict[str, object]:
    difference = np.asarray(actual, dtype=np.float32) - np.asarray(archived, dtype=np.float32)
    return {
        "array_equal": bool(np.array_equal(actual, archived)),
        "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "max_abs_error": float(np.max(np.abs(difference))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Gate M6.2R hard-cone evidence analysis.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    source = Path(args.input_dir).resolve()
    if source != DEFAULT_INPUT.resolve():
        raise ValueError(f"M6.2R input must be the frozen evidence directory: {DEFAULT_INPUT}")
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else PROJECT_ROOT / "logs" / f"gate_m62r_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    if output.exists():
        raise FileExistsError(f"refusing to overwrite M6.2R output: {output}")
    if PROJECT_ROOT.resolve() not in output.resolve().parents:
        raise ValueError("M6.2R output must be inside the migration project")
    output.mkdir(parents=True)

    required_files = (
        "oracle_rollout.npz",
        "expected_thickness_static.npy",
        "oracle_thickness_offline_exact.npy",
        "oracle_thickness_online.npy",
        "expected_vs_runtime_metrics.json",
        "joint_tcp_phase_metrics.json",
        "quality_metrics.json",
        "oracle_validation.json",
    )
    missing = [name for name in required_files if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"M6.2R input is incomplete: {missing}")
    original_validation = _json(source / "oracle_validation.json")
    if original_validation.get("status") != "FAIL" or original_validation.get("failed_checks") != ["expected_runtime_rmse"]:
        raise ValueError("original M6.2 result is not the expected single-check FAIL")

    task = RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_m6_reachable_001",
    )
    masks = region_flat_masks(task)
    cells = task.part.surface_cells
    global_ids = np.asarray(cells["global_cell_id"], dtype=np.int64)
    positions_archive = np.asarray(cells["cell_center"], dtype=np.float64)
    positions_kernel = positions_archive.astype(np.float32)
    normals = np.asarray(cells["cell_normal"], dtype=np.float32)
    if not np.array_equal(
        global_ids,
        np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64).reshape(-1),
    ):
        raise ValueError("RegionTask grid order differs from part surface-cell order")

    with np.load(source / "oracle_rollout.npz", allow_pickle=False) as loaded:
        rollout = {name: loaded[name].copy() for name in loaded.files}
    archived_expected = np.load(source / "expected_thickness_static.npy", allow_pickle=False).astype(np.float32)
    archived_runtime = np.load(source / "oracle_thickness_offline_exact.npy", allow_pickle=False).astype(np.float32)
    pair = recompute_expected_runtime_pair(
        surface_positions=positions_kernel,
        surface_normals=normals,
        allowed_mask=masks["allowed"],
        expected_tcp=rollout["expected_tcp_position"],
        runtime_tcp=rollout["actual_spray_tcp_position"],
        expected_axis=rollout["expected_spray_axis"],
        runtime_axis=rollout["actual_spray_axis"],
        spray_enabled=rollout["spray_enabled"],
        step_dt=rollout["step_dt"],
        initial_thickness=np.zeros(len(global_ids), dtype=np.float32),
    )
    expected = pair.expected.final_thickness[0].cpu().numpy().reshape(archived_expected.shape)
    runtime = pair.runtime.final_thickness[0].cpu().numpy().reshape(archived_runtime.shape)
    expected_match = _array_equal_details(expected, archived_expected)
    runtime_match = _array_equal_details(runtime, archived_runtime)
    if not expected_match["array_equal"] or not runtime_match["array_equal"]:
        raise RuntimeError(
            f"canonical offline recomputation disagrees with M6.2 archive: expected={expected_match}, runtime={runtime_match}"
        )
    np.save(output / "expected_recomputed_thickness.npy", expected)
    np.save(output / "runtime_recomputed_thickness.npy", runtime)

    expected_delta = pair.expected.delta_per_step.cpu().numpy()
    runtime_delta = pair.runtime.delta_per_step.cpu().numpy()
    delta_difference = runtime_delta.astype(np.float64) - expected_delta.astype(np.float64)
    differing_step_cell = delta_difference != 0.0
    step_indices, cell_indices = np.nonzero(differing_step_cell)
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    canonical_step_delta = float(
        np.float32(config.deposition_rate_per_second) * np.float32(config.default_control_dt_s)
    )
    step_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    ambiguous_cells: set[int] = set()
    lane_difference_counts: dict[str, int] = {}
    all_integer_multiples = True
    all_strict_edge_ambiguous = True
    for step, cell_index in zip(step_indices.tolist(), cell_indices.tolist()):
        difference = float(delta_difference[step, cell_index])
        is_multiple, multiple, residual = integer_step_multiple(difference, canonical_step_delta)
        all_integer_multiples &= is_multiple
        lane = int(rollout["lane_index"][step])
        lane_difference_counts[str(lane)] = lane_difference_counts.get(str(lane), 0) + 1
        common = {
            "step": step,
            "lane_index": lane,
            "phase": str(rollout["baseline_phase"][step]),
            "cell_index": cell_index,
            "global_cell_id": int(global_ids[cell_index]),
            "expected_delta": float(expected_delta[step, cell_index]),
            "runtime_delta": float(runtime_delta[step, cell_index]),
            "delta_difference": difference,
            "canonical_step_multiple": multiple,
            "integer_multiple": is_multiple,
            "integer_multiple_residual": residual,
        }
        step_rows.append(common)
        expected_geometry = hard_cone_geometry(
            cell_position=positions_kernel[cell_index],
            cell_normal=normals[cell_index],
            tcp_position=rollout["expected_tcp_position"][step],
            spray_axis=rollout["expected_spray_axis"][step],
        )
        runtime_geometry = hard_cone_geometry(
            cell_position=positions_kernel[cell_index],
            cell_normal=normals[cell_index],
            tcp_position=rollout["actual_spray_tcp_position"][step],
            spray_axis=rollout["actual_spray_axis"][step],
        )
        band = derived_edge_band(
            expected_geometry=expected_geometry,
            runtime_geometry=runtime_geometry,
            expected_tcp=rollout["expected_tcp_position"][step],
            runtime_tcp=rollout["actual_spray_tcp_position"][step],
            cell_position=positions_archive[cell_index],
            cell_position_kernel=positions_kernel[cell_index],
        )
        ambiguous = classify_edge_ambiguity(
            expected_geometry=expected_geometry,
            runtime_geometry=runtime_geometry,
            band=band,
        )
        all_strict_edge_ambiguous &= ambiguous
        if ambiguous:
            ambiguous_cells.add(cell_index)
        delta_tcp = rollout["actual_spray_tcp_position"][step].astype(np.float64) - rollout["expected_tcp_position"][step].astype(np.float64)
        edge_rows.append(
            {
                **common,
                "expected_axial_distance_m": expected_geometry["axial_distance_m"],
                "runtime_axial_distance_m": runtime_geometry["axial_distance_m"],
                "expected_radial_distance_m": expected_geometry["radial_distance_m"],
                "runtime_radial_distance_m": runtime_geometry["radial_distance_m"],
                "expected_effective_radius_m": expected_geometry["effective_radius_m"],
                "runtime_effective_radius_m": runtime_geometry["effective_radius_m"],
                "expected_signed_cone_margin_m": expected_geometry["signed_cone_margin_m"],
                "runtime_signed_cone_margin_m": runtime_geometry["signed_cone_margin_m"],
                "expected_cone_inside": expected_geometry["cone_inside"],
                "runtime_cone_inside": runtime_geometry["cone_inside"],
                "expected_geometry_included": expected_geometry["geometry_included"],
                "runtime_geometry_included": runtime_geometry["geometry_included"],
                "tcp_delta_x_m": float(delta_tcp[0]),
                "tcp_delta_y_m": float(delta_tcp[1]),
                "tcp_delta_z_m": float(delta_tcp[2]),
                "tcp_normal_component_m": float(np.dot(delta_tcp, np.asarray(expected_geometry["normal"]))),
                **band,
                "edge_ambiguous": ambiguous,
            }
        )

    # A cone-edge inclusion switch offsets a cell's accumulated float32 value
    # by one increment.  Later identical raw deposits on that same cell can
    # then differ by a few ULPs in ``next - current`` subtraction.  Preserve
    # those exact differences, but distinguish them from a second geometric
    # cone-edge crossing.
    all_edge_explained = True
    for row in edge_rows:
        row.update(
            classify_edge_difference(
                expected_delta=float(row["expected_delta"]),
                runtime_delta=float(row["runtime_delta"]),
                strict_edge_ambiguous=bool(row["edge_ambiguous"]),
                cell_index=int(row["cell_index"]),
                edge_ambiguous_cells=ambiguous_cells,
                inclusion_state_equal=bool(row["expected_cone_inside"]) == bool(row["runtime_cone_inside"]),
                canonical_step_delta=canonical_step_delta,
            )
        )
        all_edge_explained &= bool(row["edge_explained"])

    step_fields = list(step_rows[0]) if step_rows else [
        "step", "lane_index", "phase", "cell_index", "global_cell_id", "expected_delta", "runtime_delta", "delta_difference", "canonical_step_multiple", "integer_multiple", "integer_multiple_residual"
    ]
    edge_fields = list(edge_rows[0]) if edge_rows else step_fields + ["edge_ambiguous"]
    _write_csv(output / "cell_step_difference.csv", step_rows, step_fields)
    _write_csv(output / "edge_ambiguity_analysis.csv", edge_rows, edge_fields)

    final_difference = runtime.reshape(-1).astype(np.float64) - expected.reshape(-1).astype(np.float64)
    final_indices = np.flatnonzero(final_difference != 0.0)
    final_rows: list[dict[str, object]] = []
    for cell_index in final_indices:
        final_rows.append(
            {
                "cell_index": int(cell_index),
                "global_cell_id": int(global_ids[cell_index]),
                "is_target": bool(masks["target"][cell_index]),
                "is_seam": bool(masks["seam"][cell_index]),
                "is_permitted_neighbor": bool(masks["neighbor"][cell_index]),
                "expected_thickness": float(expected.reshape(-1)[cell_index]),
                "runtime_thickness": float(runtime.reshape(-1)[cell_index]),
                "final_difference": float(final_difference[cell_index]),
                "edge_ambiguous_ever": int(cell_index) in ambiguous_cells,
            }
        )
    final_fields = list(final_rows[0]) if final_rows else ["cell_index", "global_cell_id", "is_target", "is_seam", "is_permitted_neighbor", "expected_thickness", "runtime_thickness", "final_difference", "edge_ambiguous_ever"]
    _write_csv(output / "cell_final_difference.csv", final_rows, final_fields)

    stable_mask = np.ones(len(global_ids), dtype=bool)
    if ambiguous_cells:
        stable_mask[np.fromiter(sorted(ambiguous_cells), dtype=np.int64)] = False
    stable_all = stable_cell_metrics(expected, runtime, stable_mask)
    stable_target = stable_cell_metrics(expected, runtime, stable_mask & masks["target"])
    stable = {
        "edge_ambiguous_cell_count": len(ambiguous_cells),
        "excluded_global_cell_ids": [int(global_ids[index]) for index in sorted(ambiguous_cells)],
        "all_stable_cells": stable_all,
        "stable_target_cells": stable_target,
        "strict_thresholds": {"rmse": 1.0e-6, "max_abs_difference": 1.0e-6},
        "strict_pass": stable_target["map_rmse"] <= 1.0e-6 and stable_target["map_max_abs_difference"] <= 1.0e-6,
    }
    _write_json(output / "stable_cell_metrics.json", stable)

    runtime_effective = np.asarray(rollout["spray_effective"], dtype=bool)
    no_effective = request_without_effective_indices(rollout["spray_request"], runtime_effective)
    lane_runs = {
        lane: np.flatnonzero((rollout["baseline_phase"] == "spray_lane") & (rollout["lane_index"] == lane))
        for lane in sorted(set(int(value) for value in rollout["lane_index"] if int(value) >= 0))
    }
    ineffective_rows: list[dict[str, object]] = []
    for step in no_effective.tolist():
        runtime_geometry = [
            hard_cone_geometry(
                cell_position=positions_kernel[index],
                cell_normal=normals[index],
                tcp_position=rollout["actual_spray_tcp_position"][step],
                spray_axis=rollout["actual_spray_axis"][step],
            )
            for index in range(len(global_ids))
        ]
        included = np.asarray([item["geometry_included"] for item in runtime_geometry], dtype=bool)
        lane = int(rollout["lane_index"][step])
        indices = lane_runs[lane]
        endpoint = lane_endpoint_kind(step, indices)
        tcp = rollout["actual_spray_tcp_position"][step].astype(np.float64)
        cell_distance = np.linalg.norm(positions_kernel.astype(np.float64) - tcp, axis=1)
        nearest = int(np.argmin(cell_distance[masks["valid"]]))
        valid_indices = np.flatnonzero(masks["valid"])
        nearest_index = int(valid_indices[nearest])
        delta_row = rollout["delta_thickness"][step]
        ineffective_rows.append(
            {
                "step": step,
                "lane_index": lane,
                "phase": str(rollout["baseline_phase"][step]),
                "lane_endpoint": endpoint,
                "expected_tcp": rollout["expected_tcp_position"][step].tolist(),
                "runtime_tcp": rollout["actual_spray_tcp_position"][step].tolist(),
                "spray_request": bool(rollout["spray_request"][step]),
                "spray_enabled": bool(rollout["spray_enabled"][step]),
                "spray_effective": bool(runtime_effective[step]),
                "footprint_target_cell_count": int(np.count_nonzero(included & masks["target"])),
                "footprint_artificial_seam_cell_count": int(np.count_nonzero(included & masks["seam"])),
                "footprint_permitted_neighbor_cell_count": int(np.count_nonzero(included & masks["neighbor"])),
                "footprint_any_valid_surface_cell_count": int(np.count_nonzero(included & masks["valid"])),
                "nearest_valid_global_cell_id": int(global_ids[nearest_index]),
                "nearest_valid_surface_center_distance_m": float(cell_distance[nearest_index]),
                "nearest_valid_signed_cone_margin_m": float(runtime_geometry[nearest_index]["signed_cone_margin_m"]),
                "overshoot_and_discrete_sampling": endpoint in {"start", "end"} and not np.any(included & masks["valid"]),
                "surface_deposition_sum": float(np.sum(delta_row, dtype=np.float64)),
                "hard_forbidden_deposition": float(np.sum(delta_row[masks["forbidden"]], dtype=np.float64)),
                "invalid_deposition": float(np.sum(delta_row[masks["invalid"]], dtype=np.float64)),
                "outside_allowed_deposition": float(np.sum(delta_row[masks["outside_allowed"]], dtype=np.float64)),
                "classification": "simulation endpoint discretization",
            }
        )
    no_effective_duration = float(np.sum(rollout["step_dt"][no_effective], dtype=np.float64))
    request_duration = float(np.sum(rollout["step_dt"][rollout["spray_request"]], dtype=np.float64))
    ineffective = {
        "steps": ineffective_rows,
        "step_indices": no_effective.tolist(),
        "count": int(len(no_effective)),
        "each_lane_exactly_one": all(sum(row["lane_index"] == lane for row in ineffective_rows) == 1 for lane in lane_runs),
        "all_lane_endpoints": all(row["lane_endpoint"] in {"start", "end"} for row in ineffective_rows),
        "all_without_surface_deposition": all(row["surface_deposition_sum"] == 0.0 for row in ineffective_rows),
        "no_forbidden_invalid_or_outside_deposition": all(row["hard_forbidden_deposition"] == 0.0 and row["invalid_deposition"] == 0.0 and row["outside_allowed_deposition"] == 0.0 for row in ineffective_rows),
        "spray_request_without_effective_duration_s": no_effective_duration,
        "all_spray_request_duration_s": request_duration,
        "duration_ratio": no_effective_duration / request_duration,
        "future_physical_note": "Real spraying must consider gun response delay and spraying into free space; no compensation is implemented in M6.2R.",
    }
    _write_json(output / "ineffective_step_analysis.json", ineffective)

    original_metrics = _json(source / "expected_vs_runtime_metrics.json")
    runtime_metrics = _json(source / "joint_tcp_phase_metrics.json")
    quality_archive = _json(source / "quality_metrics.json")
    raw_recomputed = compare_thickness_maps(expected, runtime, task, positions_kernel)
    target_final_diff = final_difference[masks["target"]]
    seam_neighbor = (masks["seam"] | masks["neighbor"]) & ~masks["target"]
    positive_count = int(np.count_nonzero(delta_difference > 0.0))
    negative_count = int(np.count_nonzero(delta_difference < 0.0))
    positive_sum = float(np.sum(delta_difference[delta_difference > 0.0], dtype=np.float64))
    negative_sum = float(np.sum(delta_difference[delta_difference < 0.0], dtype=np.float64))
    max_margin_change = max((row["measured_signed_margin_change_m"] for row in edge_rows), default=0.0)
    max_lateral = max((row["tcp_lateral_component_m"] for row in edge_rows), default=0.0)
    strict_rows = [row for row in edge_rows if bool(row["edge_ambiguous"])]
    strict_lane_counts = {
        str(lane): sum(int(row["lane_index"]) == lane for row in strict_rows)
        for lane in sorted(set(int(row["lane_index"]) for row in edge_rows))
    }
    residue_lane_counts = {
        str(lane): sum(
            int(row["lane_index"]) == lane and bool(row["edge_causal_float32_residue"])
            for row in edge_rows
        )
        for lane in sorted(set(int(row["lane_index"]) for row in edge_rows))
    }
    material_differences = np.asarray(
        [float(row["delta_difference"]) for row in strict_rows], dtype=np.float64
    )
    reconstructed_target_rmse = float(
        np.sqrt(np.mean(final_difference[masks["target"]] ** 2))
    )
    raw_edge = {
        "canonical_single_step_delta": canonical_step_delta,
        "raw_target_map_rmse": raw_recomputed["target_map_rmse"],
        "raw_target_map_rmse_archived": original_metrics["target_map_rmse"],
        "raw_target_map_threshold": 0.005,
        "raw_target_map_threshold_pass": raw_recomputed["target_map_rmse"] <= 0.005,
        "target_final_different_cell_count": int(np.count_nonzero(target_final_diff != 0.0)),
        "seam_or_permitted_neighbor_final_different_cell_count": int(np.count_nonzero((final_difference != 0.0) & seam_neighbor)),
        "nonzero_cell_step_difference_count": int(len(step_rows)),
        "positive_cell_step_difference_count": positive_count,
        "negative_cell_step_difference_count": negative_count,
        "positive_difference_sum": positive_sum,
        "negative_difference_sum": negative_sum,
        "net_difference_sum": positive_sum + negative_sum,
        "positive_negative_basic_cancellation_relative_to_total": abs(positive_sum + negative_sum) / max(positive_sum, abs(negative_sum), 1.0e-12),
        "all_differences_integer_single_step_multiples": all_integer_multiples,
        "lane_cell_step_difference_counts": lane_difference_counts,
        "lane_strict_edge_switch_counts": strict_lane_counts,
        "lane_float32_residue_counts": residue_lane_counts,
        "strict_edge_positive_count": int(np.count_nonzero(material_differences > 0.0)),
        "strict_edge_negative_count": int(np.count_nonzero(material_differences < 0.0)),
        "strict_edge_positive_sum": float(np.sum(material_differences[material_differences > 0.0], dtype=np.float64)),
        "strict_edge_negative_sum": float(np.sum(material_differences[material_differences < 0.0], dtype=np.float64)),
        "edge_ambiguous_cell_step_count": int(sum(bool(row["edge_ambiguous"]) for row in edge_rows)),
        "edge_ambiguous_final_cell_count": len(ambiguous_cells),
        "all_exact_differences_strictly_edge_ambiguous": all_strict_edge_ambiguous,
        "all_material_inclusion_switches_edge_ambiguous": all(
            bool(row["edge_ambiguous"])
            for row in edge_rows
            if abs(float(row["delta_difference"])) > float(row["delta_float32_ulp_tolerance"])
        ),
        "edge_causal_float32_accumulation_residue_count": int(sum(bool(row["edge_causal_float32_residue"]) for row in edge_rows)),
        "all_nonzero_differences_edge_explained": all_edge_explained,
        "unexplained_internal_cell_step_difference_count": int(sum(not bool(row["edge_explained"]) for row in edge_rows)),
        "raw_target_rmse_reconstructed_from_final_edge_cell_differences": reconstructed_target_rmse,
        "raw_target_rmse_reconstruction_error": abs(reconstructed_target_rmse - float(original_metrics["target_map_rmse"])),
        "maximum_signed_margin_change_m": float(max_margin_change),
        "maximum_tcp_lateral_perturbation_m": float(max_lateral),
        "stable_cell_metrics": stable,
        "aggregate_metrics": raw_recomputed,
        "runtime_quality": quality_metrics(runtime, task),
    }
    _write_json(output / "raw_and_edge_aware_metrics.json", raw_edge)

    adapter_audit = {
        "file": str(PROJECT_ROOT / "envs" / "region_autonomous" / "isaac_paint_state.py"),
        "change_scope": "deposition allowed-mask selection for reachable-subregion target/seam/neighbor semantics",
        "canonical_kernel_changed": False,
        "spray_request_enabled_effective_semantics_changed": False,
        "deposition_update_count_changed": False,
        "cell_order_changed": False,
        "mask_selection_changed": True,
        "old_mask": "valid_mask",
        "new_mask": "valid & ~hard_forbidden & (target | neighbor | artificial_seam)",
        "region_001_old_new_mask_equal": bool(np.array_equal(
            np.asarray(RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_001").region.grid["valid_mask"], dtype=bool).reshape(-1),
            region_flat_masks(RectangularRegionTaskSpec(archive_root=REGION_ARCHIVE_ROOT, part_id="plane_fixture_001", region_id="region_001"))["allowed"],
        )),
    }
    input_audit = {
        "status": "PASS",
        "source_directory": str(source),
        "source_files": {name: {"sha256": _sha256(source / name), "size": (source / name).stat().st_size} for name in required_files},
        "source_region_archive_hash": task.region_archive_hash,
        "surface_cell_count": len(global_ids),
        "surface_cell_order_matches_region_grid": True,
        "original_m62_status": original_validation["status"],
        "original_m62_failed_checks": original_validation["failed_checks"],
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        "adapter_change_audit": adapter_audit,
        "expected_recomputation": expected_match,
        "runtime_recomputation": runtime_match,
        "authoritative_recomputation": "planning.deposition_kernel.recompute_thickness_exact",
        "isaac_started": False,
    }
    _write_json(output / "input_audit.json", input_audit)

    quality_same = all(
        raw_recomputed[name] == 0.0
        for name in ("coverage_difference", "underpaint_difference", "overpaint_difference")
    )
    checks = {
        "runtime_geometry_pass": runtime_metrics["tcp_position_max_error_m"] <= 0.001 and runtime_metrics["spray_axis_max_error_deg"] <= 0.5 and runtime_metrics["standoff_max_error_m"] <= 0.001,
        "runtime_quality_pass": raw_recomputed["actual_quality"]["target"]["coverage"] >= 0.95 and raw_recomputed["actual_quality"]["target"]["underpaint_ratio"] <= 0.05 and raw_recomputed["actual_quality"]["target"]["overpaint_ratio"] <= 0.05,
        "online_offline_exact_pass": bool(quality_archive["online_offline_exact"]["final_cellwise_equal"] and quality_archive["online_offline_exact"]["rmse"] <= 1.0e-7 and quality_archive["online_offline_exact"]["max_abs_error"] <= 1.0e-6),
        "aggregate_difference_pass": raw_recomputed["target_total_deposition_relative_difference"] <= 0.01 and raw_recomputed["target_mean_relative_difference"] <= 0.01,
        "affected_jaccard_pass": raw_recomputed["affected_cell_jaccard"] >= 0.99,
        "quality_class_unchanged": quality_same,
        "all_differences_edge_explained": all_edge_explained and bool(step_rows),
        "stable_cells_strict_pass": bool(stable["strict_pass"]),
        "forbidden_invalid_outside_zero": raw_recomputed["actual_quality"]["forbidden"]["sum"] == 0.0 and raw_recomputed["actual_quality"]["invalid"]["sum"] == 0.0 and raw_recomputed["actual_quality"]["outside_allowed"]["sum"] == 0.0,
        "recomputations_match_archives": bool(expected_match["array_equal"] and runtime_match["array_equal"]),
        "ineffective_steps_explained": bool(ineffective["each_lane_exactly_one"] and ineffective["all_lane_endpoints"] and ineffective["all_without_surface_deposition"] and ineffective["no_forbidden_invalid_or_outside_deposition"]),
    }
    resolution = resolution_recommendation(checks)
    resolution.update({
        "original_raw_target_rmse": raw_recomputed["target_map_rmse"],
        "original_raw_target_rmse_threshold": 0.005,
        "original_m62_artifact_preserved": True,
        "evaluation_layers": {
            "A_runtime_geometry_and_quality": checks["runtime_geometry_pass"] and checks["runtime_quality_pass"],
            "B_runtime_online_offline_exact": checks["online_offline_exact_pass"],
            "C_expected_runtime_discrete_kernel_consistency": checks["aggregate_difference_pass"] and checks["affected_jaccard_pass"] and checks["quality_class_unchanged"] and checks["all_differences_edge_explained"] and checks["stable_cells_strict_pass"],
        },
        "m63a_started": False,
    })
    _write_json(output / "m62_resolution.json", resolution)
    validation = {
        "status": "PASS" if resolution["m62_resolution_status"] == "resolved_edge_discretization" else "FAIL",
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "original_m62_result_preserved": "FAIL",
        "isaac_started": False,
        "actuator_used": False,
        "frozen_plan_modified": False,
        "region_task_modified": False,
        "contracts_modified": False,
    }
    _write_json(output / "m62r_validation.json", validation)
    print(json.dumps({"output": str(output), "validation": validation["status"], "resolution": resolution["m62_resolution_status"], "recommendation": resolution["recommendation"], "raw_rmse": raw_recomputed["target_map_rmse"], "cell_step_differences": len(step_rows), "edge_ambiguous": sum(bool(row["edge_ambiguous"]) for row in edge_rows), "stable_target_rmse": stable_target["map_rmse"]}, sort_keys=True))
    return 0 if validation["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
