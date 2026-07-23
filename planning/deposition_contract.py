"""Canonical deposition-model contract and archive compatibility helpers."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Mapping

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION


DEPOSITION_MODEL_SCHEMA_VERSION = "hard_cone_uniform_v1"
DEPOSITION_MODEL_SOURCE = "canonical_torch_step_kernel"
DEPOSITION_MODEL_DTYPE = "float32"
DEPOSITION_ACCUMULATION = "sequential_per_step_clamp"
DEPOSITION_MAX_THICKNESS = 2.0

DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION = "deposition_legacy_unspecified"
DEPOSITION_LEGACY_UNSPECIFIED_CONTRACT_HASH = "deposition_legacy_unspecified"
DEPOSITION_LEGACY_UNSPECIFIED_SOURCE = "deposition_legacy_unspecified"


@dataclass(frozen=True)
class DepositionModelConfig:
    """Frozen physical semantics for online and exact offline deposition."""

    schema_version: str = DEPOSITION_MODEL_SCHEMA_VERSION
    source: str = DEPOSITION_MODEL_SOURCE
    dtype: str = DEPOSITION_MODEL_DTYPE
    accumulation_semantics: str = DEPOSITION_ACCUMULATION
    target_thickness: float = 1.0
    h_min: float = 0.8
    h_max: float = 1.25
    standard_standoff_m: float = 0.35
    allowed_standoff_min_m: float = 0.28
    allowed_standoff_max_m: float = 0.70
    cone_half_angle_deg: float = 12.0
    footprint_radius_min_m: float = 0.03
    footprint_radius_max_m: float = 0.20
    deposition_rate_per_second: float = 2.04
    alignment_threshold: float = math.cos(math.radians(10.0))
    distance_quality_sigma_m: float = 0.20
    alignment_quality_floor: float = 0.10
    alignment_quality_scale: float = 0.90
    radial_profile: str = "uniform_inside_hard_cone"
    max_accumulated_thickness: float = DEPOSITION_MAX_THICKNESS
    default_control_dt_s: float = 0.02
    tcp_frame_schema_version: str = TCP_FRAME_SCHEMA_VERSION
    tcp_frame_contract_hash: str = TCP_FRAME_CONTRACT_HASH

    def __post_init__(self) -> None:
        if self.dtype != "float32":
            raise ValueError("the authoritative deposition dtype must be float32")
        if self.accumulation_semantics != DEPOSITION_ACCUMULATION:
            raise ValueError("unsupported deposition accumulation semantics")
        if self.radial_profile != "uniform_inside_hard_cone":
            raise ValueError("unsupported radial profile")
        if not 0.0 < self.allowed_standoff_min_m < self.allowed_standoff_max_m:
            raise ValueError("invalid standoff range")
        if self.deposition_rate_per_second < 0.0 or self.default_control_dt_s <= 0.0:
            raise ValueError("deposition rate and control dt must be valid")
        if self.max_accumulated_thickness <= 0.0:
            raise ValueError("maximum accumulated thickness must be positive")

    def canonical_dict(self) -> dict[str, object]:
        # asdict preserves declaration order; JSON additionally sorts keys so
        # the hash is independent of Python/device execution details.
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    @property
    def contract_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def archive_metadata(self) -> dict[str, object]:
        return {
            "deposition_model_schema_version": self.schema_version,
            "deposition_model_contract_hash": self.contract_hash,
            "deposition_model_source": self.source,
            "deposition_model_dtype": self.dtype,
            "deposition_accumulation_semantics": self.accumulation_semantics,
            "deposition_max_thickness": self.max_accumulated_thickness,
        }


CANONICAL_DEPOSITION_MODEL_CONFIG = DepositionModelConfig()
DEPOSITION_MODEL_CONTRACT_HASH = CANONICAL_DEPOSITION_MODEL_CONFIG.contract_hash


def canonical_deposition_model_metadata() -> dict[str, object]:
    return CANONICAL_DEPOSITION_MODEL_CONFIG.archive_metadata()


def deposition_legacy_unspecified_metadata() -> dict[str, object]:
    return {
        "deposition_model_schema_version": DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION,
        "deposition_model_contract_hash": DEPOSITION_LEGACY_UNSPECIFIED_CONTRACT_HASH,
        "deposition_model_source": DEPOSITION_LEGACY_UNSPECIFIED_SOURCE,
        "deposition_model_dtype": DEPOSITION_LEGACY_UNSPECIFIED_SOURCE,
        "deposition_accumulation_semantics": DEPOSITION_LEGACY_UNSPECIFIED_SOURCE,
        "deposition_max_thickness": DEPOSITION_MAX_THICKNESS,
    }


def deposition_model_metadata_from_mapping(
    data: Mapping[str, object],
) -> dict[str, object]:
    if "deposition_model_schema_version" not in data:
        return deposition_legacy_unspecified_metadata()
    return {
        "deposition_model_schema_version": str(data["deposition_model_schema_version"]),
        "deposition_model_contract_hash": str(
            data.get(
                "deposition_model_contract_hash",
                DEPOSITION_LEGACY_UNSPECIFIED_CONTRACT_HASH,
            )
        ),
        "deposition_model_source": str(
            data.get("deposition_model_source", DEPOSITION_LEGACY_UNSPECIFIED_SOURCE)
        ),
        "deposition_model_dtype": str(
            data.get("deposition_model_dtype", DEPOSITION_LEGACY_UNSPECIFIED_SOURCE)
        ),
        "deposition_accumulation_semantics": str(
            data.get(
                "deposition_accumulation_semantics",
                DEPOSITION_LEGACY_UNSPECIFIED_SOURCE,
            )
        ),
        "deposition_max_thickness": float(
            data.get("deposition_max_thickness", DEPOSITION_MAX_THICKNESS)
        ),
    }


def require_matching_deposition_model_contracts(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> None:
    left = deposition_model_metadata_from_mapping(first)
    right = deposition_model_metadata_from_mapping(second)
    if (
        left["deposition_model_schema_version"]
        != right["deposition_model_schema_version"]
        or left["deposition_model_contract_hash"]
        != right["deposition_model_contract_hash"]
    ):
        raise ValueError(
            "deposition model contract mismatch: "
            f"left={left['deposition_model_schema_version']}/"
            f"{left['deposition_model_contract_hash']} right="
            f"{right['deposition_model_schema_version']}/"
            f"{right['deposition_model_contract_hash']}"
        )


def require_deposition_model_exact_replay(
    data: Mapping[str, object],
    *,
    expected: Mapping[str, object] | None = None,
) -> None:
    normalized = deposition_model_metadata_from_mapping(data)
    if normalized["deposition_model_schema_version"] == (
        DEPOSITION_LEGACY_UNSPECIFIED_SCHEMA_VERSION
    ):
        raise ValueError(
            "deposition_legacy_unspecified archives are metadata-readable but "
            "cannot enter physical or offline exact replay"
        )
    require_matching_deposition_model_contracts(
        canonical_deposition_model_metadata() if expected is None else expected,
        normalized,
    )
