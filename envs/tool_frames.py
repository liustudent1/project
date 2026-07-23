"""Canonical spray-tool and legacy RayCaster frame contracts.

The physical spray TCP contract is intentionally independent from the legacy
RayCaster/GridPattern frame.  Isaac runtime quaternions enter this module as
``xyzw``; the project and every archive continue to use ``wxyz``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

import numpy as np
import torch


TCP_FRAME_SCHEMA_VERSION = "spray_tcp_link5_A_v1"
TCP_FRAME_SOURCE = (
    "analytic_chain_mesh_diagnostic_provisional_physical_confirmation_pending"
)
TCP_FRAME_PHYSICAL_CONFIRMATION = False
TCP_FRAME_SIMULATION_CANONICAL = True

T_LINK5_SPRAY_TCP_TRANSLATION_M = (0.0655, 0.1019, 0.0)
T_LINK5_SPRAY_TCP_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)
SPRAY_AXIS_TCP = (1.0, 0.0, 0.0)

# This mechanical dimension is already included in the analytic Link_5/frame6
# origin.  It is named without legacy/sensor semantics so analytic FK never
# consumes a legacy transform.  The legacy RayCaster happens to use the same
# displacement from the current Link_5 prim.
ANALYTIC_FRAME5_TO_LINK5_Z_M = -0.072

LEGACY_SENSOR_FRAME_SCHEMA_VERSION = "raycaster_sensor_legacy_v1"
T_LINK5_LEGACY_SENSOR_TRANSLATION_M = (
    0.0,
    0.0,
    ANALYTIC_FRAME5_TO_LINK5_Z_M,
)
T_LINK5_LEGACY_SENSOR_QUAT_WXYZ = (0.5, -0.5, -0.5, 0.5)
LEGACY_SENSOR_RAY_AXIS = (1.0, 0.0, 0.0)

LEGACY_UNSPECIFIED_TCP_FRAME_SCHEMA_VERSION = "legacy_unspecified"
LEGACY_UNSPECIFIED_TCP_FRAME_CONTRACT_HASH = "legacy_unspecified"
LEGACY_UNSPECIFIED_TCP_FRAME_SOURCE = "legacy_unspecified"


def canonical_tcp_frame_payload() -> dict[str, object]:
    """Return the canonical JSON-safe physical spray TCP contract."""

    return {
        "physical_confirmation": TCP_FRAME_PHYSICAL_CONFIRMATION,
        "quaternion_order": "wxyz",
        "simulation_canonical": TCP_FRAME_SIMULATION_CANONICAL,
        "source": TCP_FRAME_SOURCE,
        "spray_axis_tcp": list(SPRAY_AXIS_TCP),
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "t_link5_spray_tcp": {
            "quaternion_wxyz": list(T_LINK5_SPRAY_TCP_QUAT_WXYZ),
            "translation_m": list(T_LINK5_SPRAY_TCP_TRANSLATION_M),
        },
    }


def canonical_tcp_frame_json() -> str:
    return json.dumps(
        canonical_tcp_frame_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


TCP_FRAME_CONTRACT_HASH = hashlib.sha256(
    canonical_tcp_frame_json().encode("utf-8")
).hexdigest()


def canonical_tcp_frame_metadata() -> dict[str, object]:
    return {
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "tcp_frame_source": TCP_FRAME_SOURCE,
        "tcp_frame_physical_confirmation": TCP_FRAME_PHYSICAL_CONFIRMATION,
    }


def legacy_unspecified_tcp_frame_metadata() -> dict[str, object]:
    return {
        "tcp_frame_schema_version": LEGACY_UNSPECIFIED_TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": LEGACY_UNSPECIFIED_TCP_FRAME_CONTRACT_HASH,
        "tcp_frame_source": LEGACY_UNSPECIFIED_TCP_FRAME_SOURCE,
        "tcp_frame_physical_confirmation": False,
    }


def tcp_frame_metadata_from_mapping(data: Mapping[str, object]) -> dict[str, object]:
    """Normalize new and pre-contract manifests without blocking offline reads."""

    if "tcp_frame_schema_version" not in data:
        return legacy_unspecified_tcp_frame_metadata()
    confirmation = data.get("tcp_frame_physical_confirmation", False)
    if isinstance(confirmation, str):
        confirmation = confirmation.strip().lower() in {"1", "true", "yes"}
    return {
        "tcp_frame_schema_version": str(data["tcp_frame_schema_version"]),
        "tcp_frame_contract_hash": str(
            data.get(
                "tcp_frame_contract_hash",
                LEGACY_UNSPECIFIED_TCP_FRAME_CONTRACT_HASH,
            )
        ),
        "tcp_frame_source": str(
            data.get("tcp_frame_source", LEGACY_UNSPECIFIED_TCP_FRAME_SOURCE)
        ),
        "tcp_frame_physical_confirmation": bool(confirmation),
    }


def tcp_frame_allows_physical_replay(data: Mapping[str, object]) -> bool:
    normalized = tcp_frame_metadata_from_mapping(data)
    return (
        normalized["tcp_frame_schema_version"]
        != LEGACY_UNSPECIFIED_TCP_FRAME_SCHEMA_VERSION
        and normalized["tcp_frame_contract_hash"]
        != LEGACY_UNSPECIFIED_TCP_FRAME_CONTRACT_HASH
    )


def require_tcp_frame_physical_replay(data: Mapping[str, object]) -> None:
    if not tcp_frame_allows_physical_replay(data):
        raise ValueError(
            "legacy_unspecified TCP frame archives are offline-readable but "
            "cannot be used for Isaac physical replay"
        )


def require_matching_tcp_frame_contracts(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> None:
    left = tcp_frame_metadata_from_mapping(first)
    right = tcp_frame_metadata_from_mapping(second)
    if (
        left["tcp_frame_schema_version"]
        != right["tcp_frame_schema_version"]
        or left["tcp_frame_contract_hash"]
        != right["tcp_frame_contract_hash"]
    ):
        raise ValueError(
            "TCP frame contract mismatch: "
            f"left={left['tcp_frame_schema_version']}/"
            f"{left['tcp_frame_contract_hash']} right="
            f"{right['tcp_frame_schema_version']}/"
            f"{right['tcp_frame_contract_hash']}"
        )


def quat_wxyz_to_xyzw_numpy(quaternion_wxyz: np.ndarray | Sequence[float]) -> np.ndarray:
    value = np.asarray(quaternion_wxyz)
    return np.concatenate((value[..., 1:4], value[..., 0:1]), axis=-1)


def quat_xyzw_to_wxyz_numpy(quaternion_xyzw: np.ndarray | Sequence[float]) -> np.ndarray:
    value = np.asarray(quaternion_xyzw)
    return np.concatenate((value[..., 3:4], value[..., 0:3]), axis=-1)


def quat_wxyz_to_xyzw_torch(quaternion_wxyz: torch.Tensor) -> torch.Tensor:
    return torch.cat((quaternion_wxyz[..., 1:4], quaternion_wxyz[..., 0:1]), dim=-1)


def quat_xyzw_to_wxyz_torch(quaternion_xyzw: torch.Tensor) -> torch.Tensor:
    return torch.cat((quaternion_xyzw[..., 3:4], quaternion_xyzw[..., 0:3]), dim=-1)


def _quat_wxyz_matrix_numpy(quaternion_wxyz: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def transform_matrix_numpy(
    translation_m: Sequence[float],
    quaternion_wxyz: Sequence[float],
    *,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = _quat_wxyz_matrix_numpy(quaternion_wxyz)
    result[:3, 3] = np.asarray(translation_m, dtype=np.float64)
    return result.astype(dtype, copy=False)


def transform_matrix_torch(
    translation_m: Sequence[float],
    quaternion_wxyz: Sequence[float],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    return torch.as_tensor(
        transform_matrix_numpy(translation_m, quaternion_wxyz),
        dtype=dtype,
        device=device,
    )


def link5_spray_tcp_matrix_numpy(
    *, dtype: np.dtype | type = np.float64
) -> np.ndarray:
    return transform_matrix_numpy(
        T_LINK5_SPRAY_TCP_TRANSLATION_M,
        T_LINK5_SPRAY_TCP_QUAT_WXYZ,
        dtype=dtype,
    )


def link5_spray_tcp_matrix_torch(
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    return transform_matrix_torch(
        T_LINK5_SPRAY_TCP_TRANSLATION_M,
        T_LINK5_SPRAY_TCP_QUAT_WXYZ,
        dtype=dtype,
        device=device,
    )


def link5_legacy_sensor_matrix_numpy(
    *, dtype: np.dtype | type = np.float64
) -> np.ndarray:
    return transform_matrix_numpy(
        T_LINK5_LEGACY_SENSOR_TRANSLATION_M,
        T_LINK5_LEGACY_SENSOR_QUAT_WXYZ,
        dtype=dtype,
    )


def link5_legacy_sensor_matrix_torch(
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    return transform_matrix_torch(
        T_LINK5_LEGACY_SENSOR_TRANSLATION_M,
        T_LINK5_LEGACY_SENSOR_QUAT_WXYZ,
        dtype=dtype,
        device=device,
    )


def quat_multiply_wxyz_torch(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def quat_rotate_wxyz_torch(quaternion_wxyz: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    vector = vector.to(dtype=quaternion_wxyz.dtype, device=quaternion_wxyz.device)
    xyz = quaternion_wxyz[..., 1:4]
    w = quaternion_wxyz[..., 0:1]
    t = 2.0 * torch.linalg.cross(xyz, vector.expand_as(xyz), dim=-1)
    return vector.expand_as(xyz) + w * t + torch.linalg.cross(xyz, t, dim=-1)


def link5_spray_tcp_pose_torch(
    link5_position: torch.Tensor,
    link5_quaternion_xyzw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose the canonical TCP from an Isaac ``Link_5`` pose.

    Args use the Isaac boundary convention ``xyzw``.  The returned quaternion
    uses the project/archive convention ``wxyz``.
    """

    link5_quaternion_wxyz = quat_xyzw_to_wxyz_torch(link5_quaternion_xyzw)
    translation = torch.as_tensor(
        T_LINK5_SPRAY_TCP_TRANSLATION_M,
        dtype=link5_position.dtype,
        device=link5_position.device,
    )
    tcp_position = link5_position + quat_rotate_wxyz_torch(
        link5_quaternion_wxyz,
        translation,
    )
    local_quaternion = torch.as_tensor(
        T_LINK5_SPRAY_TCP_QUAT_WXYZ,
        dtype=link5_quaternion_wxyz.dtype,
        device=link5_quaternion_wxyz.device,
    ).expand_as(link5_quaternion_wxyz)
    tcp_quaternion_wxyz = quat_multiply_wxyz_torch(
        link5_quaternion_wxyz,
        local_quaternion,
    )
    tcp_quaternion_wxyz = tcp_quaternion_wxyz / torch.linalg.norm(
        tcp_quaternion_wxyz,
        dim=-1,
        keepdim=True,
    ).clamp_min(1.0e-12)
    return tcp_position, tcp_quaternion_wxyz
