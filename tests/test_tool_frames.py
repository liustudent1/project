from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pytest
import torch

from envs.tool_frames import (
    LEGACY_UNSPECIFIED_TCP_FRAME_SCHEMA_VERSION,
    SPRAY_AXIS_TCP,
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_SCHEMA_VERSION,
    T_LINK5_SPRAY_TCP_QUAT_WXYZ,
    T_LINK5_SPRAY_TCP_TRANSLATION_M,
    canonical_tcp_frame_json,
    link5_legacy_sensor_matrix_numpy,
    link5_spray_tcp_matrix_numpy,
    link5_spray_tcp_matrix_torch,
    link5_spray_tcp_pose_torch,
    quat_xyzw_to_wxyz_numpy,
    quat_xyzw_to_wxyz_torch,
    quat_wxyz_to_xyzw_numpy,
    quat_wxyz_to_xyzw_torch,
    require_matching_tcp_frame_contracts,
)
from planning.archive_schema import ArchiveMetadata, canonical_config_hash


def _metadata(**overrides) -> ArchiveMetadata:
    values = {
        "control_dt": 0.02,
        "config_hash": canonical_config_hash({"test": "tool_frame_contract"}),
    }
    values.update(overrides)
    return ArchiveMetadata(**values)


def test_link5_spray_tcp_matrix_is_candidate_a() -> None:
    expected = np.eye(4, dtype=np.float64)
    expected[:3, 3] = (0.0655, 0.1019, 0.0)
    assert T_LINK5_SPRAY_TCP_TRANSLATION_M == (0.0655, 0.1019, 0.0)
    assert T_LINK5_SPRAY_TCP_QUAT_WXYZ == (1.0, 0.0, 0.0, 0.0)
    assert np.array_equal(link5_spray_tcp_matrix_numpy(), expected)


def test_canonical_spray_axis_is_tcp_positive_x() -> None:
    assert SPRAY_AXIS_TCP == (1.0, 0.0, 0.0)


def test_legacy_sensor_chain_reproduces_candidate_c() -> None:
    sensor_to_legacy_pattern_origin = np.eye(4, dtype=np.float64)
    sensor_to_legacy_pattern_origin[:3, 3] = (0.0655, 0.1019, 0.0)
    candidate_c = (
        link5_legacy_sensor_matrix_numpy() @ sensor_to_legacy_pattern_origin
    )
    assert np.allclose(candidate_c[:3, 3], (0.0, 0.0655, -0.1739), atol=1.0e-15)
    assert np.allclose(candidate_c[:3, 0], (0.0, 1.0, 0.0), atol=1.0e-15)


def test_spray_tcp_runtime_helper_has_no_legacy_sensor_dependency() -> None:
    source = inspect.getsource(link5_spray_tcp_pose_torch).lower()
    assert "legacy" not in source
    assert "sensor" not in source
    assert "raycaster" not in source


def test_numpy_and_torch_transform_results_match() -> None:
    torch_matrix = link5_spray_tcp_matrix_torch(dtype=torch.float64).cpu().numpy()
    assert np.array_equal(torch_matrix, link5_spray_tcp_matrix_numpy())


def test_wxyz_xyzw_conversions_match_and_round_trip() -> None:
    wxyz_np = np.asarray((0.5, -0.5, -0.5, 0.5), dtype=np.float64)
    xyzw_np = quat_wxyz_to_xyzw_numpy(wxyz_np)
    assert np.array_equal(quat_xyzw_to_wxyz_numpy(xyzw_np), wxyz_np)
    wxyz_torch = torch.as_tensor(wxyz_np)
    xyzw_torch = quat_wxyz_to_xyzw_torch(wxyz_torch)
    assert np.array_equal(xyzw_torch.numpy(), xyzw_np)
    assert torch.equal(quat_xyzw_to_wxyz_torch(xyzw_torch), wxyz_torch)


def test_contract_hash_is_deterministic_canonical_json_sha256() -> None:
    assert TCP_FRAME_SCHEMA_VERSION == "spray_tcp_link5_A_v1"
    assert TCP_FRAME_CONTRACT_HASH == hashlib.sha256(
        canonical_tcp_frame_json().encode("utf-8")
    ).hexdigest()
    assert len(TCP_FRAME_CONTRACT_HASH) == 64


def test_contract_mismatch_is_rejected() -> None:
    canonical = _metadata()
    mismatch = _metadata(tcp_frame_contract_hash="f" * 64)
    with pytest.raises(ValueError, match="TCP frame contract mismatch"):
        require_matching_tcp_frame_contracts(
            canonical.tcp_frame_metadata,
            mismatch.tcp_frame_metadata,
        )


def test_legacy_unspecified_is_offline_readable_but_replay_rejected() -> None:
    data = _metadata().to_dict()
    for name in (
        "tcp_frame_schema_version",
        "tcp_frame_contract_hash",
        "tcp_frame_source",
        "tcp_frame_physical_confirmation",
    ):
        data.pop(name)
    legacy = ArchiveMetadata.from_dict(data)
    assert legacy.tcp_frame_schema_version == LEGACY_UNSPECIFIED_TCP_FRAME_SCHEMA_VERSION
    assert legacy.physical_replay_allowed is False
    with pytest.raises(ValueError, match="offline-readable"):
        legacy.require_physical_replay()
