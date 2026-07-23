from __future__ import annotations

import ast
import inspect
import math
import textwrap
from dataclasses import replace

import numpy as np
import pytest
import torch

from envs.region_autonomous.isaac_paint_state import (
    AutonomousIsaacPaintConfig,
    IsaacPaintStateUpdater,
)
from planning.archive_schema import ArchiveMetadata
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION,
    DEPOSITION_MODEL_CONTRACT_HASH,
    deposition_model_metadata_from_mapping,
    require_deposition_model_exact_replay,
    require_matching_deposition_model_contracts,
)
from planning.deposition_kernel import (
    canonical_deposition_step,
    recompute_thickness_exact,
)


def _surface(
    lateral: tuple[float, ...] = (0.0,),
    *,
    axial: float = 0.35,
    normal_angle_deg: float = 0.0,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positions = torch.tensor(
        [[axial, value, 0.0] for value in lateral],
        dtype=torch.float32,
        device=device,
    )
    angle = math.radians(normal_angle_deg)
    normal = [math.cos(angle), math.sin(angle), 0.0]
    normals = torch.tensor(
        [normal for _ in lateral], dtype=torch.float32, device=device
    )
    valid = torch.ones(len(lateral), dtype=torch.bool, device=device)
    return positions, normals, valid


def _step(
    *,
    lateral: tuple[float, ...] = (0.0,),
    axial: float = 0.35,
    normal_angle_deg: float = 0.0,
    enabled: bool = True,
    dt: float = 0.02,
    current: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    device: str = "cpu",
):
    positions, normals, default_valid = _surface(
        lateral,
        axial=axial,
        normal_angle_deg=normal_angle_deg,
        device=device,
    )
    if valid is None:
        valid = default_valid
    if current is None:
        current = torch.zeros((1, len(lateral)), dtype=torch.float32, device=device)
    return canonical_deposition_step(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        tcp_position=torch.zeros((1, 3), dtype=torch.float32, device=device),
        spray_axis=torch.tensor([[1.0, 0.0, 0.0]], device=device),
        spray_enabled=torch.tensor([enabled], device=device),
        dt=dt,
        current_thickness=current,
    )


def test_single_step_disabled_and_zero_dt_are_exactly_zero() -> None:
    disabled = _step(enabled=False)
    zero_dt = _step(dt=0.0)
    assert torch.count_nonzero(disabled.delta_thickness).item() == 0
    assert torch.count_nonzero(zero_dt.delta_thickness).item() == 0
    assert disabled.spray_effective.tolist() == [False]
    assert zero_dt.spray_effective.tolist() == [False]


def test_single_cell_center_hit_uses_frozen_rate_times_dt() -> None:
    result = _step()
    expected = 2.04 * 0.02
    assert result.delta_thickness.dtype == torch.float32
    assert result.delta_thickness.item() == pytest.approx(expected, abs=1.0e-7)
    assert result.active_cell_mask.tolist() == [[True]]
    assert result.spray_effective.tolist() == [True]


def test_uniform_profile_hits_multiple_cells_equally() -> None:
    result = _step(lateral=(0.0, 0.02, -0.02))
    assert result.active_cell_mask.tolist() == [[True, True, True]]
    torch.testing.assert_close(
        result.delta_thickness,
        result.delta_thickness[:, :1].expand_as(result.delta_thickness),
        rtol=0.0,
        atol=0.0,
    )


def test_footprint_boundary_inside_and_outside() -> None:
    radius = math.tan(math.radians(12.0)) * 0.35
    result = _step(lateral=(radius - 1.0e-5, radius + 1.0e-5))
    assert result.active_cell_mask.tolist() == [[True, False]]


@pytest.mark.parametrize("axial", [0.279, 0.701])
def test_standoff_outside_allowed_range_has_no_deposition(axial: float) -> None:
    result = _step(axial=axial)
    assert result.delta_thickness.item() == 0.0
    assert result.spray_effective.tolist() == [False]


def test_alignment_below_cosine_threshold_has_no_deposition() -> None:
    result = _step(normal_angle_deg=10.1)
    assert result.delta_thickness.item() == 0.0


def test_invalid_cell_has_no_deposition() -> None:
    result = _step(valid=torch.tensor([False]))
    assert result.delta_thickness.item() == 0.0


def test_sequential_clamp_is_exact_and_effective_depends_on_positive_delta() -> None:
    near = _step(current=torch.tensor([[1.99]], dtype=torch.float32))
    full = _step(current=torch.tensor([[2.0]], dtype=torch.float32))
    assert near.next_thickness.item() == 2.0
    assert near.delta_thickness.item() == pytest.approx(0.01, abs=1.0e-7)
    assert near.spray_effective.tolist() == [True]
    assert full.delta_thickness.item() == 0.0
    assert full.spray_effective.tolist() == [False]


def test_outputs_are_finite_and_inputs_are_not_mutated() -> None:
    current = torch.tensor([[0.25]], dtype=torch.float32)
    before = current.clone()
    result = _step(current=current)
    torch.testing.assert_close(current, before, rtol=0.0, atol=0.0)
    for value in (
        result.delta_thickness,
        result.next_thickness,
        result.standoff_per_cell,
        result.alignment_per_cell,
        result.footprint_radius,
        result.deposition_sum,
    ):
        assert torch.isfinite(value).all()


def test_batch_env_and_request_enabled_effective_semantics() -> None:
    positions, normals, valid = _surface()
    result = canonical_deposition_step(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        tcp_position=torch.zeros((2, 3), dtype=torch.float32),
        spray_axis=torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1),
        spray_enabled=torch.tensor([True, False]),
        dt=torch.tensor([0.02, 0.02]),
        current_thickness=torch.zeros((2, 1), dtype=torch.float32),
    )
    assert result.spray_effective.tolist() == [True, False]
    assert result.affected_cell_count.tolist() == [1, 0]


def test_exact_replay_supports_variable_dt_and_switching() -> None:
    positions, normals, valid = _surface()
    replay = recompute_thickness_exact(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        actual_spray_tcp_position=np.zeros((4, 3), dtype=np.float32),
        actual_spray_axis=np.tile(
            np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1)
        ),
        spray_enabled=np.asarray([False, True, True, False]),
        initial_thickness=np.zeros(1, dtype=np.float32),
        step_dt=np.asarray([0.01, 0.02, 0.03, 0.04], dtype=np.float32),
    )
    assert replay.spray_effective.tolist() == [False, True, True, False]
    assert replay.final_thickness.item() == pytest.approx(2.04 * 0.05, abs=1.0e-7)
    assert replay.active_cell_mask_per_step[:, 0].tolist() == [False, True, True, False]


def test_online_step_loop_and_offline_exact_are_bit_identical() -> None:
    positions, normals, valid = _surface((0.0, 0.02, 0.09))
    tcp = torch.zeros((5, 3), dtype=torch.float32)
    axis = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).expand(5, -1)
    enabled = torch.tensor([False, True, True, False, True])
    dt = torch.tensor([0.02, 0.01, 0.03, 0.02, 0.04], dtype=torch.float32)
    current = torch.zeros((1, 3), dtype=torch.float32)
    online_masks = []
    online_effective = []
    for index in range(5):
        result = canonical_deposition_step(
            surface_positions=positions,
            surface_normals=normals,
            valid_cell_mask=valid,
            tcp_position=tcp[index : index + 1],
            spray_axis=axis[index : index + 1],
            spray_enabled=enabled[index : index + 1],
            dt=dt[index : index + 1],
            current_thickness=current,
        )
        current = result.next_thickness
        online_masks.append(result.active_cell_mask[0])
        online_effective.append(result.spray_effective[0])
    offline = recompute_thickness_exact(
        surface_positions=positions,
        surface_normals=normals,
        valid_cell_mask=valid,
        actual_spray_tcp_position=tcp,
        actual_spray_axis=axis,
        spray_enabled=enabled,
        initial_thickness=torch.zeros(3),
        step_dt=dt,
    )
    error = offline.final_thickness - current
    assert torch.sqrt(torch.mean(error.square())).item() <= 1.0e-7
    assert torch.max(torch.abs(error)).item() <= 1.0e-6
    assert torch.equal(torch.stack(online_masks), offline.active_cell_mask_per_step)
    assert torch.equal(torch.stack(online_effective), offline.spray_effective)


def test_cpu_float32_contract() -> None:
    result = _step(device="cpu")
    assert result.delta_thickness.device.type == "cpu"
    assert result.delta_thickness.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_float32_matches_cpu_single_step() -> None:
    cpu = _step(device="cpu")
    cuda = _step(device="cuda")
    torch.testing.assert_close(
        cuda.next_thickness.cpu(), cpu.next_thickness, rtol=0.0, atol=1.0e-7
    )
    assert cuda.active_cell_mask.cpu().equal(cpu.active_cell_mask)
    assert cuda.spray_effective.cpu().equal(cpu.spray_effective)


def test_contract_hash_is_deterministic_and_sensitive_to_physics_and_tcp() -> None:
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    assert config.contract_hash == DEPOSITION_MODEL_CONTRACT_HASH
    assert config.contract_hash == config.contract_hash
    assert replace(config, deposition_rate_per_second=2.05).contract_hash != config.contract_hash
    assert replace(config, tcp_frame_contract_hash="different").contract_hash != config.contract_hash


def test_contract_mismatch_and_legacy_exact_replay_are_rejected() -> None:
    canonical = CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata()
    different = replace(
        CANONICAL_DEPOSITION_MODEL_CONFIG, deposition_rate_per_second=2.05
    ).archive_metadata()
    with pytest.raises(ValueError, match="contract mismatch"):
        require_matching_deposition_model_contracts(canonical, different)
    legacy = deposition_model_metadata_from_mapping({})
    assert legacy["deposition_model_schema_version"] == (
        DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION
    )
    with pytest.raises(ValueError, match="cannot enter physical or offline exact replay"):
        require_deposition_model_exact_replay(legacy)


def test_archive_metadata_roundtrip_and_legacy_policy() -> None:
    metadata = ArchiveMetadata(control_dt=0.02, config_hash="m5p")
    restored = ArchiveMetadata.from_dict(metadata.to_dict())
    assert restored == metadata
    payload = metadata.to_dict()
    for key in tuple(payload):
        if key.startswith("deposition_"):
            payload.pop(key)
    legacy = ArchiveMetadata.from_dict(payload)
    assert legacy.deposition_model_schema_version == (
        DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION
    )
    assert legacy.physical_replay_allowed is False
    with pytest.raises(ValueError, match="cannot enter physical or offline exact replay"):
        legacy.require_physical_replay()


def test_online_adapter_authority_is_runtime_link5_not_analytic_or_commanded() -> None:
    source = inspect.getsource(IsaacPaintStateUpdater.update)
    tree = ast.parse(textwrap.dedent(source))
    keyword_names = {
        keyword.arg
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg is not None
    }
    assert "body_pos_w" in source and "body_quat_w" in source
    assert "link5_spray_tcp_pose_torch" in source
    assert "joint_positions_to_spray_tcp_pose" not in source
    assert "command_joint" not in source and "commanded" not in source
    assert "legacy" not in source.lower() and "sensor" not in source.lower()
    assert "spray_effective" not in keyword_names
    assert "spray_enabled" in keyword_names


def test_adapter_contract_check_accepts_archive_roundoff_only() -> None:
    updater = object.__new__(IsaacPaintStateUpdater)
    updater.config = replace(
        AutonomousIsaacPaintConfig(), target_standoff=0.3500000000000001
    )
    updater._validate_deposition_config()
    updater.config = replace(AutonomousIsaacPaintConfig(), target_standoff=0.351)
    with pytest.raises(ValueError, match="frozen deposition contract"):
        updater._validate_deposition_config()
