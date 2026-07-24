from __future__ import annotations

import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.full_region_kinematic_oracle import (
    FROZEN_PLAN_HASH,
    FROZEN_SEARCH_HASH,
    load_frozen_full_region_input,
    phase_and_lane_contract,
    region_flat_masks,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_ROOT = PROJECT_ROOT / "logs" / "gate_m6r_20260724_static_final_v2"


@pytest.fixture(scope="module")
def frozen():
    return load_frozen_full_region_input(FROZEN_ROOT)


def test_frozen_plan_and_search_hashes(frozen) -> None:
    assert frozen.plan.plan_hash == FROZEN_PLAN_HASH
    assert frozen.integrity["search_hash"] == FROZEN_SEARCH_HASH
    assert frozen.integrity["plan_generation_performed"] is False


def test_oracle_module_does_not_import_search_entry_point() -> None:
    import planning.full_region_kinematic_oracle as module

    assert "search_rule_based_baseline" not in inspect.getsource(module)


def test_frozen_step_and_spray_counts(frozen) -> None:
    assert len(frozen.plan.timestamps) == 1623
    assert int(np.count_nonzero(frozen.plan.spray_request)) == 1360


def test_five_lanes_each_have_one_contiguous_spray_interval(frozen) -> None:
    contract = phase_and_lane_contract(frozen.plan)
    assert len(contract["lane_runs_inclusive"]) == 5
    for lane, (start, stop) in contract["lane_runs_inclusive"].items():
        indices = np.flatnonzero(frozen.plan.spray_request & (frozen.plan.lane_index == int(lane)))
        assert start == int(indices[0]) and stop == int(indices[-1])
        assert np.all(np.diff(indices) == 1)


def test_lane_directions_alternate_without_internal_reversal(frozen) -> None:
    contract = phase_and_lane_contract(frozen.plan)
    assert contract["lane_direction_signs"] in ([1, -1, 1, -1, 1], [-1, 1, -1, 1, -1])
    assert set(contract["lane_internal_direction_reversals"].values()) == {0}


def test_turn_and_all_off_phases_do_not_request_spray(frozen) -> None:
    off = frozen.plan.baseline_phase != "spray_lane"
    assert not np.any(frozen.plan.spray_request[off])
    assert not np.any(frozen.plan.spray_request[frozen.plan.baseline_phase == "turn_off"])


def test_runtime_link5_data_is_authoritative_for_deposition() -> None:
    source = (PROJECT_ROOT / "scripts" / "run_m62_full_region_kinematic_oracle.py").read_text(encoding="utf-8")
    assert "updater.update(env" in source
    assert "actual_spray_tcp_position=actual_tcp" in source
    assert "actual_spray_axis=actual_axis" in source
    assert "deposition_tcp_source=actual_runtime_link5_plus_canonical_contract" in source


def test_expected_tcp_is_only_used_for_static_comparison() -> None:
    source = (PROJECT_ROOT / "scripts" / "run_m62_full_region_kinematic_oracle.py").read_text(encoding="utf-8")
    assert "expected_result = recompute_thickness_exact" in source
    assert "online = env.autonomous_paint_grid" in source
    assert source.index("online = env.autonomous_paint_grid") < source.index("expected_result = recompute_thickness_exact")


def test_artificial_seam_and_allowed_mask_semantics() -> None:
    task = RectangularRegionTaskSpec(region_id="region_m6_reachable_001")
    masks = region_flat_masks(task)
    assert np.any(masks["seam"])
    assert np.array_equal(masks["seam"], masks["neighbor"])
    assert np.array_equal(masks["allowed"], masks["target"] | masks["seam"] | masks["neighbor"])
    assert not np.any(masks["allowed"] & masks["forbidden"])


def test_offline_exact_consumes_actual_rollout() -> None:
    source = (PROJECT_ROOT / "scripts" / "run_m62_full_region_kinematic_oracle.py").read_text(encoding="utf-8")
    assert "actual_spray_tcp_position=actual_tcp" in source
    assert "spray_enabled=enabled" in source
    assert "step_dt=plan.step_dt" in source


def test_full_region_means_region_not_full_part() -> None:
    task = RectangularRegionTaskSpec(region_id="region_m6_reachable_001")
    assert task.region.manifest["task_scope"] == "reachable_subregion_baseline"
    assert task.region.manifest["full_part_coverage"] is False
    assert int(np.count_nonzero(task.region.grid["current_target_mask"])) == 555


def test_region_or_contract_mismatch_is_rejected(tmp_path) -> None:
    copied = tmp_path / "tampered"
    shutil.copytree(FROZEN_ROOT, copied)
    manifest_path = copied / "rule_based_plan" / "rule_based_full_region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["region_id"] = "region_001"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen_full_region_input(copied)
