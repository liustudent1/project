from __future__ import annotations

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.region_task_archive import RegionTaskLoader
from scripts.generate_plane_region_fixture import (
    GRID_SHAPE,
    PART_ID,
    REGION_ID,
    STABLE_PLANE_SURFACE,
    build_plane_fixture,
    validate_plane_fixture,
)


def test_plane_fixture_40x40_round_trip_and_online_grid_alignment(tmp_path) -> None:
    source_root = tmp_path / "source"
    output_root = tmp_path / "parts"
    archive = build_plane_fixture(source_root, output_root)
    assert archive == output_root / PART_ID

    loader = RegionTaskLoader(output_root)
    part = loader.load_part(PART_ID)
    region = loader.load_region(PART_ID, REGION_ID)
    episode = loader.build_episode_task(PART_ID, REGION_ID)

    assert part.manifest["fixture_purpose"] == "isaac_region_smoke"
    assert part.manifest["isaac_compatible"] is True
    assert part.manifest["coordinate_frame"] == "robot_base"
    assert part.manifest["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
    assert part.manifest["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert region.manifest["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
    assert region.manifest["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert part.manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert part.manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert region.manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert region.manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert region.manifest["grid_shape"] == list(GRID_SHAPE)
    assert region.manifest["grid_schema_version"] == 1
    assert region.manifest["grid_spacing_u"] == float(
        STABLE_PLANE_SURFACE["extent_u"]
    ) / GRID_SHAPE[0]
    assert region.manifest["grid_spacing_v"] == float(
        STABLE_PLANE_SURFACE["extent_v"]
    ) / GRID_SHAPE[1]

    ids = part.surface_cells["global_cell_id"]
    mapping = region.grid["global_cell_id_grid"]
    assert ids.shape == (1600,)
    assert np.unique(ids).size == ids.size
    assert np.array_equal(mapping.reshape(-1), ids)
    assert int(region.grid["current_target_mask"].sum()) == 1600
    assert not np.any(region.grid["neighbor_region_mask"])
    assert not np.any(region.grid["artificial_seam_mask"])
    assert not np.any(region.grid["hard_forbidden_mask"])
    assert np.all(region.grid["reachability_grid"] == 1.0)
    assert np.isclose(
        float(part.surface_cells["cell_area"].sum()),
        float(STABLE_PLANE_SURFACE["extent_u"])
        * float(STABLE_PLANE_SURFACE["extent_v"]),
    )
    assert np.all(region.grid["boundary_distance_grid"] >= 0.0)
    assert not np.any(episode.current_thickness)
    assert episode.current_global_thickness is None
    assert episode.repair is False
    assert not {
        "current_thickness",
        "current_global_thickness",
        "delta_thickness",
        "residual_underpaint_mask",
        "forbidden_thickening_mask",
    }.intersection(region.grid)

    entry = region.entry_exit["entries"]
    exits = region.entry_exit["exits"]
    assert [item["entry_id"] for item in entry] == ["entry_001"]
    assert [item["exit_id"] for item in exits] == ["exit_left", "exit_right"]
    assert entry[0]["scan_direction_local"] == [1.0, 0.0]
    for item in entry + exits:
        assert item["reachable"] is True
        assert len(item["absolute_joint_state"]) == 5
        assert item["position_tolerance_m"] == 0.04
        assert item["direction_tolerance_deg"] == 10.0
        assert item["continuous_steps"] == 3

    metrics = validate_plane_fixture(output_root)
    assert metrics == {
        "cell_center_rmse": 0.0,
        "cell_center_max_error": 0.0,
        "cell_normal_max_angle_deg": 0.0,
        "cell_area_sum_error": 0.0,
    }
