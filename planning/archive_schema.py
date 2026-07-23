from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from envs.tool_frames import (
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_PHYSICAL_CONFIRMATION,
    TCP_FRAME_SCHEMA_VERSION,
    TCP_FRAME_SOURCE,
    require_tcp_frame_physical_replay,
    tcp_frame_metadata_from_mapping,
)
from planning.deposition_contract import (
    DEPOSITION_ACCUMULATION,
    DEPOSITION_MAX_THICKNESS,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_DTYPE,
    DEPOSITION_MODEL_SCHEMA_VERSION,
    DEPOSITION_MODEL_SOURCE,
    deposition_model_metadata_from_mapping,
    require_deposition_model_exact_replay,
)


SCHEMA_VERSION = 1
SI_UNITS = {
    "length": "m",
    "angle": "rad",
    "time": "s",
    "film_thickness": "normalized",
}


def canonical_config_hash(config: Mapping[str, object] | str) -> str:
    if isinstance(config, str):
        payload = config
    else:
        payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ArchiveMetadata:
    control_dt: float
    config_hash: str
    base_frame: str = "robot_base"
    region_frame: str = "region_local"
    quaternion_order: str = "wxyz"
    schema_version: int = SCHEMA_VERSION
    units: dict[str, str] = field(default_factory=lambda: dict(SI_UNITS))
    tcp_frame_schema_version: str = TCP_FRAME_SCHEMA_VERSION
    tcp_frame_contract_hash: str = TCP_FRAME_CONTRACT_HASH
    tcp_frame_source: str = TCP_FRAME_SOURCE
    tcp_frame_physical_confirmation: bool = TCP_FRAME_PHYSICAL_CONFIRMATION
    deposition_model_schema_version: str = DEPOSITION_MODEL_SCHEMA_VERSION
    deposition_model_contract_hash: str = DEPOSITION_MODEL_CONTRACT_HASH
    deposition_model_source: str = DEPOSITION_MODEL_SOURCE
    deposition_model_dtype: str = DEPOSITION_MODEL_DTYPE
    deposition_accumulation_semantics: str = DEPOSITION_ACCUMULATION
    deposition_max_thickness: float = DEPOSITION_MAX_THICKNESS

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version: {self.schema_version}")
        if self.control_dt <= 0.0:
            raise ValueError("control_dt must be positive")
        if self.quaternion_order != "wxyz":
            raise ValueError("the archive quaternion order must be wxyz")
        if not self.config_hash:
            raise ValueError("config_hash is required")
        if not self.tcp_frame_schema_version or not self.tcp_frame_contract_hash:
            raise ValueError("TCP frame schema version and contract hash are required")
        if (
            not self.deposition_model_schema_version
            or not self.deposition_model_contract_hash
        ):
            raise ValueError(
                "deposition model schema version and contract hash are required"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "units": self.units,
            "coordinate_frames": {
                "base": self.base_frame,
                "region": self.region_frame,
            },
            "quaternion_order": self.quaternion_order,
            "control_dt": self.control_dt,
            "config_hash": self.config_hash,
            **self.tcp_frame_metadata,
            **self.deposition_model_metadata,
        }

    def to_npz_fields(self) -> dict[str, np.ndarray]:
        return {
            "schema_version": np.asarray(self.schema_version, dtype=np.int32),
            "units_json": np.asarray(json.dumps(self.units, sort_keys=True)),
            "base_frame": np.asarray(self.base_frame),
            "region_frame": np.asarray(self.region_frame),
            "quaternion_order": np.asarray(self.quaternion_order),
            "control_dt": np.asarray(self.control_dt, dtype=np.float64),
            "config_hash": np.asarray(self.config_hash),
            "tcp_frame_schema_version": np.asarray(
                self.tcp_frame_schema_version
            ),
            "tcp_frame_contract_hash": np.asarray(
                self.tcp_frame_contract_hash
            ),
            "tcp_frame_source": np.asarray(self.tcp_frame_source),
            "tcp_frame_physical_confirmation": np.asarray(
                self.tcp_frame_physical_confirmation,
                dtype=np.bool_,
            ),
            "deposition_model_schema_version": np.asarray(
                self.deposition_model_schema_version
            ),
            "deposition_model_contract_hash": np.asarray(
                self.deposition_model_contract_hash
            ),
            "deposition_model_source": np.asarray(self.deposition_model_source),
            "deposition_model_dtype": np.asarray(self.deposition_model_dtype),
            "deposition_accumulation_semantics": np.asarray(
                self.deposition_accumulation_semantics
            ),
            "deposition_max_thickness": np.asarray(
                self.deposition_max_thickness, dtype=np.float64
            ),
        }

    @property
    def tcp_frame_metadata(self) -> dict[str, object]:
        return {
            "tcp_frame_schema_version": self.tcp_frame_schema_version,
            "tcp_frame_contract_hash": self.tcp_frame_contract_hash,
            "tcp_frame_source": self.tcp_frame_source,
            "tcp_frame_physical_confirmation": (
                self.tcp_frame_physical_confirmation
            ),
        }

    @property
    def physical_replay_allowed(self) -> bool:
        try:
            require_tcp_frame_physical_replay(self.tcp_frame_metadata)
            require_deposition_model_exact_replay(self.deposition_model_metadata)
        except ValueError:
            return False
        return True

    def require_physical_replay(self) -> None:
        require_tcp_frame_physical_replay(self.tcp_frame_metadata)
        require_deposition_model_exact_replay(self.deposition_model_metadata)

    @property
    def deposition_model_metadata(self) -> dict[str, object]:
        return {
            "deposition_model_schema_version": self.deposition_model_schema_version,
            "deposition_model_contract_hash": self.deposition_model_contract_hash,
            "deposition_model_source": self.deposition_model_source,
            "deposition_model_dtype": self.deposition_model_dtype,
            "deposition_accumulation_semantics": (
                self.deposition_accumulation_semantics
            ),
            "deposition_max_thickness": self.deposition_max_thickness,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ArchiveMetadata":
        frames = data["coordinate_frames"]
        if not isinstance(frames, Mapping):
            raise ValueError("coordinate_frames must be a mapping")
        units = data["units"]
        if not isinstance(units, Mapping):
            raise ValueError("units must be a mapping")
        tcp_frame = tcp_frame_metadata_from_mapping(data)
        deposition_model = deposition_model_metadata_from_mapping(data)
        return cls(
            control_dt=float(data["control_dt"]),
            config_hash=str(data["config_hash"]),
            base_frame=str(frames["base"]),
            region_frame=str(frames["region"]),
            quaternion_order=str(data["quaternion_order"]),
            schema_version=int(data["schema_version"]),
            units={str(key): str(value) for key, value in units.items()},
            **tcp_frame,
            **deposition_model,
        )

    @classmethod
    def from_npz(cls, archive: Mapping[str, np.ndarray]) -> "ArchiveMetadata":
        if "tcp_frame_schema_version" in archive:
            tcp_frame = {
                "tcp_frame_schema_version": str(
                    np.asarray(archive["tcp_frame_schema_version"]).item()
                ),
                "tcp_frame_contract_hash": str(
                    np.asarray(archive["tcp_frame_contract_hash"]).item()
                ),
                "tcp_frame_source": str(
                    np.asarray(archive["tcp_frame_source"]).item()
                ),
                "tcp_frame_physical_confirmation": bool(
                    np.asarray(
                        archive["tcp_frame_physical_confirmation"]
                    ).item()
                ),
            }
        else:
            tcp_frame = tcp_frame_metadata_from_mapping({})
        if "deposition_model_schema_version" in archive:
            deposition_model = {
                "deposition_model_schema_version": str(
                    np.asarray(archive["deposition_model_schema_version"]).item()
                ),
                "deposition_model_contract_hash": str(
                    np.asarray(archive["deposition_model_contract_hash"]).item()
                ),
                "deposition_model_source": str(
                    np.asarray(archive["deposition_model_source"]).item()
                ),
                "deposition_model_dtype": str(
                    np.asarray(archive["deposition_model_dtype"]).item()
                ),
                "deposition_accumulation_semantics": str(
                    np.asarray(
                        archive["deposition_accumulation_semantics"]
                    ).item()
                ),
                "deposition_max_thickness": float(
                    np.asarray(archive["deposition_max_thickness"]).item()
                ),
            }
        else:
            deposition_model = deposition_model_metadata_from_mapping({})
        return cls(
            control_dt=float(np.asarray(archive["control_dt"]).item()),
            config_hash=str(np.asarray(archive["config_hash"]).item()),
            base_frame=str(np.asarray(archive["base_frame"]).item()),
            region_frame=str(np.asarray(archive["region_frame"]).item()),
            quaternion_order=str(np.asarray(archive["quaternion_order"]).item()),
            schema_version=int(np.asarray(archive["schema_version"]).item()),
            units=json.loads(str(np.asarray(archive["units_json"]).item())),
            **tcp_frame,
            **deposition_model,
        )


def write_json_atomic(path: str | Path, payload: Mapping[str, object]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, output)
    return output


def write_npz_atomic(path: str | Path, **arrays: np.ndarray) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, output)
    return output


def validate_metadata(expected: ArchiveMetadata, actual: ArchiveMetadata) -> None:
    if expected != actual:
        raise ValueError(f"archive metadata mismatch: expected={expected} actual={actual}")
