from __future__ import annotations

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
)
from planning.hard_cone_edge_sensitivity import (
    classify_edge_ambiguity,
    classify_edge_difference,
    derived_edge_band,
    hard_cone_geometry,
    integer_step_multiple,
    lane_endpoint_kind,
    recompute_expected_runtime_pair,
    request_without_effective_indices,
    resolution_recommendation,
    stable_cell_metrics,
)


def _geometry(radial: float, tcp_x: float = 0.0):
    return hard_cone_geometry(
        cell_position=np.asarray([0.35, radial, 0.0]),
        cell_normal=np.asarray([1.0, 0.0, 0.0]),
        tcp_position=np.asarray([tcp_x, 0.0, 0.0]),
        spray_axis=np.asarray([1.0, 0.0, 0.0]),
    )


def _all_resolution_checks() -> dict[str, bool]:
    return {
        "runtime_geometry_pass": True,
        "runtime_quality_pass": True,
        "online_offline_exact_pass": True,
        "aggregate_difference_pass": True,
        "affected_jaccard_pass": True,
        "quality_class_unchanged": True,
        "all_differences_edge_explained": True,
        "stable_cells_strict_pass": True,
        "forbidden_invalid_outside_zero": True,
        "recomputations_match_archives": True,
        "ineffective_steps_explained": True,
    }


def test_expected_runtime_recompute_uses_same_exact_kernel():
    radius = 0.35 * np.tan(np.deg2rad(12.0))
    pair = recompute_expected_runtime_pair(
        surface_positions=np.asarray([[0.35, radius - 1.0e-4, 0.0]], dtype=np.float32),
        surface_normals=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        allowed_mask=np.asarray([True]),
        expected_tcp=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        runtime_tcp=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        expected_axis=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        runtime_axis=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        spray_enabled=np.asarray([True]),
        step_dt=np.asarray([0.02], dtype=np.float32),
        initial_thickness=np.asarray([0.0], dtype=np.float32),
    )
    assert np.array_equal(
        pair.expected.delta_per_step.cpu().numpy(),
        pair.runtime.delta_per_step.cpu().numpy(),
    )


def test_recompute_localizes_changed_cell_and_step():
    radius = 0.35 * np.tan(np.deg2rad(12.0))
    pair = recompute_expected_runtime_pair(
        surface_positions=np.asarray([[0.35, radius - 1.0e-5, 0.0], [0.35, 0.0, 0.0]], dtype=np.float32),
        surface_normals=np.asarray([[1.0, 0.0, 0.0]] * 2, dtype=np.float32),
        allowed_mask=np.asarray([True, True]),
        expected_tcp=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        runtime_tcp=np.asarray([[0.0, -2.0e-5, 0.0]], dtype=np.float32),
        expected_axis=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        runtime_axis=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        spray_enabled=np.asarray([True]),
        step_dt=np.asarray([0.02], dtype=np.float32),
        initial_thickness=np.zeros(2, dtype=np.float32),
    )
    changed = np.argwhere(pair.expected.delta_per_step.cpu().numpy() != pair.runtime.delta_per_step.cpu().numpy())
    assert changed.tolist() == [[0, 0]]


def test_integer_single_step_multiple():
    step = float(np.float32(2.04) * np.float32(0.02))
    assert integer_step_multiple(step, step)[:2] == (True, 1)
    assert integer_step_multiple(-step, step)[:2] == (True, -1)


def test_signed_cone_margin_convention():
    radius = 0.35 * np.tan(np.deg2rad(12.0))
    assert _geometry(radius - 1.0e-4)["signed_cone_margin_m"] < 0.0
    assert _geometry(radius + 1.0e-4)["signed_cone_margin_m"] > 0.0


def test_edge_ambiguity_requires_inclusion_switch_in_derived_band():
    radius = 0.35 * np.tan(np.deg2rad(12.0))
    expected = _geometry(radius - 1.0e-5)
    runtime = hard_cone_geometry(
        cell_position=np.asarray([0.35, radius - 1.0e-5, 0.0]),
        cell_normal=np.asarray([1.0, 0.0, 0.0]),
        tcp_position=np.asarray([0.0, -2.0e-5, 0.0]),
        spray_axis=np.asarray([1.0, 0.0, 0.0]),
    )
    band = derived_edge_band(
        expected_geometry=expected,
        runtime_geometry=runtime,
        expected_tcp=np.zeros(3),
        runtime_tcp=np.asarray([0.0, -2.0e-5, 0.0]),
        cell_position=np.asarray([0.35, radius - 1.0e-5, 0.0]),
    )
    assert classify_edge_ambiguity(expected_geometry=expected, runtime_geometry=runtime, band=band)


def test_internal_difference_is_not_mislabeled_edge_ambiguity():
    expected = _geometry(0.01)
    runtime = _geometry(0.011)
    band = {"edge_band_m": 0.01}
    assert not classify_edge_ambiguity(expected_geometry=expected, runtime_geometry=runtime, band=band)


def test_stable_cell_metrics_are_strict_and_preserve_affected_set():
    metrics = stable_cell_metrics(
        np.asarray([0.5, 1.0], dtype=np.float32),
        np.asarray([0.5, 2.0], dtype=np.float32),
        np.asarray([True, False]),
    )
    assert metrics["map_rmse"] == 0.0
    assert metrics["map_max_abs_difference"] == 0.0
    assert metrics["affected_set_equal"] is True


def test_request_without_effective_steps_are_located():
    result = request_without_effective_indices(
        np.asarray([False, True, True, False]),
        np.asarray([False, True, False, False]),
    )
    assert result.tolist() == [2]


def test_lane_endpoint_classification():
    lane = np.asarray([10, 11, 12])
    assert lane_endpoint_kind(10, lane) == "start"
    assert lane_endpoint_kind(11, lane) == "interior"
    assert lane_endpoint_kind(12, lane) == "end"


def test_original_raw_rmse_failure_is_always_preserved():
    result = resolution_recommendation(_all_resolution_checks())
    assert result["m62_original_gate_result"] == "fail_raw_rmse"
    assert result["raw_rmse_threshold_changed"] is False


def test_only_all_resolution_checks_allow_m63a():
    result = resolution_recommendation(_all_resolution_checks())
    assert result["recommendation"] == "allow_m63a"
    assert result["m62_resolution_status"] == "resolved_edge_discretization"


def test_one_failed_resolution_check_blocks_m63a():
    checks = _all_resolution_checks()
    checks["stable_cells_strict_pass"] = False
    result = resolution_recommendation(checks)
    assert result["recommendation"] == "do_not_allow_m63a"
    assert result["m62_resolution_status"] == "unresolved"


def test_edge_causal_float32_residue_is_explicit_not_a_new_edge_crossing():
    step = float(np.float32(2.04) * np.float32(0.02))
    result = classify_edge_difference(
        expected_delta=np.nextafter(np.float32(step), np.float32(np.inf)).item(),
        runtime_delta=np.float32(step).item(),
        strict_edge_ambiguous=False,
        cell_index=7,
        edge_ambiguous_cells={7},
        inclusion_state_equal=True,
        canonical_step_delta=step,
    )
    assert result["edge_causal_float32_residue"] is True
    assert result["edge_explained"] is True
    assert result["difference_classification"] == "edge_causal_float32_accumulation_residue"


def test_unrelated_internal_numeric_difference_remains_unexplained():
    result = classify_edge_difference(
        expected_delta=0.04,
        runtime_delta=0.03,
        strict_edge_ambiguous=False,
        cell_index=2,
        edge_ambiguous_cells={7},
        inclusion_state_equal=True,
        canonical_step_delta=0.0408,
    )
    assert result["edge_explained"] is False


def test_physical_contract_hashes_remain_frozen():
    assert TCP_FRAME_CONTRACT_HASH == "9b218a97583ba3522c122662043d83e95660860891298e6963734fac244f9e38"
    assert DEPOSITION_MODEL_CONTRACT_HASH == "8a4cda10cd19c9493ebcfc266d4cb7356d97b620408cc99e4d394c497c77ede5"
    assert CANONICAL_DEPOSITION_MODEL_CONFIG.schema_version == "hard_cone_uniform_v1"
