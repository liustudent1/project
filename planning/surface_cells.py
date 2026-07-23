from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from planning.archive_schema import ArchiveMetadata, array_hash, validate_metadata, write_npz_atomic


@dataclass(frozen=True)
class GlobalSurfaceCellTable:
    global_surface_cell_id: np.ndarray
    position_base: np.ndarray
    normal_base: np.ndarray
    area: np.ndarray
    source_geometry_hash: str
    mesh_hash: str = ""
    subdivision_config_hash: str = ""
    coordinate_frame: str = "robot_base"
    schema_version: int = 1

    def __post_init__(self) -> None:
        ids = np.asarray(self.global_surface_cell_id, dtype=np.int64).reshape(-1)
        positions = np.asarray(self.position_base, dtype=np.float64)
        normals = np.asarray(self.normal_base, dtype=np.float64)
        area = np.asarray(self.area, dtype=np.float64).reshape(-1)
        count = len(ids)
        if positions.shape != (count, 3) or normals.shape != (count, 3) or area.shape != (count,):
            raise ValueError("surface cell arrays have incompatible shapes")
        if len(np.unique(ids)) != count:
            raise ValueError("global_surface_cell_id values must be unique")
        if np.any(area <= 0.0):
            raise ValueError("surface cell areas must be positive")
        if self.schema_version != 1:
            raise ValueError(f"unsupported surface cell schema version: {self.schema_version}")
        if not self.coordinate_frame:
            raise ValueError("surface cell coordinate frame is required")
        object.__setattr__(self, "global_surface_cell_id", ids)
        object.__setattr__(self, "position_base", positions)
        object.__setattr__(self, "normal_base", normals)
        object.__setattr__(self, "area", area)
        if not self.mesh_hash:
            object.__setattr__(self, "mesh_hash", self.source_geometry_hash)
        if not self.source_geometry_hash:
            object.__setattr__(self, "source_geometry_hash", self.mesh_hash)
        if not self.subdivision_config_hash:
            object.__setattr__(self, "subdivision_config_hash", "unspecified")

    @classmethod
    def from_unordered_cells(
        cls,
        position_base: np.ndarray,
        normal_base: np.ndarray,
        area: np.ndarray,
        *,
        source_geometry_hash: str,
        mesh_hash: str | None = None,
        subdivision_config_hash: str = "unspecified",
        coordinate_frame: str = "robot_base",
        quantization_m: float = 1.0e-6,
    ) -> "GlobalSurfaceCellTable":
        positions = np.asarray(position_base, dtype=np.float64)
        normals = np.asarray(normal_base, dtype=np.float64)
        areas = np.asarray(area, dtype=np.float64).reshape(-1)
        if positions.ndim != 2 or positions.shape[1] != 3 or normals.shape != positions.shape:
            raise ValueError("positions and normals must have shape [N, 3]")
        if len(areas) != len(positions):
            raise ValueError("area length must match positions")
        quantized = np.round(positions / quantization_m).astype(np.int64)
        normal_quantized = np.round(normals / 1.0e-6).astype(np.int64)
        ordering = np.lexsort(
            (
                normal_quantized[:, 2],
                normal_quantized[:, 1],
                normal_quantized[:, 0],
                quantized[:, 2],
                quantized[:, 1],
                quantized[:, 0],
            )
        )
        canonical_keys = np.concatenate((quantized[ordering], normal_quantized[ordering]), axis=1)
        if len(canonical_keys) > 1 and np.any(np.all(np.diff(canonical_keys, axis=0) == 0, axis=1)):
            raise ValueError("surface discretization contains duplicate canonical cells")
        return cls(
            global_surface_cell_id=np.arange(len(positions), dtype=np.int64),
            position_base=positions[ordering],
            normal_base=normals[ordering],
            area=areas[ordering],
            source_geometry_hash=source_geometry_hash,
            mesh_hash=mesh_hash or source_geometry_hash,
            subdivision_config_hash=subdivision_config_hash,
            coordinate_frame=coordinate_frame,
        )

    @property
    def cell_count(self) -> int:
        return len(self.global_surface_cell_id)

    @property
    def content_hash(self) -> str:
        payload = np.column_stack(
            (
                self.global_surface_cell_id,
                self.position_base,
                self.normal_base,
                self.area,
            )
        )
        return array_hash(payload)

    @property
    def binding_hash(self) -> str:
        payload = "|".join(
            (
                str(self.schema_version),
                self.mesh_hash,
                self.subdivision_config_hash,
                self.coordinate_frame,
                self.content_hash,
            )
        )
        return array_hash(np.frombuffer(payload.encode("utf-8"), dtype=np.uint8))

    def dense_index(self) -> dict[int, int]:
        return {int(cell_id): index for index, cell_id in enumerate(self.global_surface_cell_id)}

    def lookup_ids(
        self,
        position_base: np.ndarray,
        normal_base: np.ndarray,
        *,
        quantization_m: float = 1.0e-6,
    ) -> np.ndarray:
        positions = np.asarray(position_base, dtype=np.float64)
        normals = np.asarray(normal_base, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or normals.shape != positions.shape:
            raise ValueError("lookup positions and normals must have shape [N, 3]")

        def keys(pos: np.ndarray, normal: np.ndarray) -> np.ndarray:
            return np.concatenate(
                (
                    np.round(pos / quantization_m).astype(np.int64),
                    np.round(normal / 1.0e-6).astype(np.int64),
                ),
                axis=1,
            )

        table_keys = keys(self.position_base, self.normal_base)
        lookup = {tuple(row.tolist()): int(cell_id) for row, cell_id in zip(table_keys, self.global_surface_cell_id)}
        result = []
        for row in keys(positions, normals):
            key = tuple(row.tolist())
            if key not in lookup:
                raise KeyError(f"surface cell is not present in the stable global table: {key}")
            result.append(lookup[key])
        return np.asarray(result, dtype=np.int64)

    def save(self, path: str | Path, metadata: ArchiveMetadata) -> Path:
        return write_npz_atomic(
            path,
            **metadata.to_npz_fields(),
            global_surface_cell_id=self.global_surface_cell_id,
            position_base=self.position_base,
            normal_base=self.normal_base,
            area=self.area,
            source_geometry_hash=np.asarray(self.source_geometry_hash),
            mesh_hash=np.asarray(self.mesh_hash),
            subdivision_config_hash=np.asarray(self.subdivision_config_hash),
            coordinate_frame=np.asarray(self.coordinate_frame),
            surface_cell_schema_version=np.asarray(self.schema_version, dtype=np.int32),
            cell_table_hash=np.asarray(self.content_hash),
            surface_binding_hash=np.asarray(self.binding_hash),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_metadata: ArchiveMetadata | None = None,
    ) -> tuple["GlobalSurfaceCellTable", ArchiveMetadata]:
        with np.load(path, allow_pickle=False) as archive:
            metadata = ArchiveMetadata.from_npz(archive)
            if expected_metadata is not None:
                validate_metadata(expected_metadata, metadata)
            table = cls(
                archive["global_surface_cell_id"],
                archive["position_base"],
                archive["normal_base"],
                archive["area"],
                str(archive["source_geometry_hash"].item()),
                str(archive["mesh_hash"].item())
                if "mesh_hash" in archive.files
                else str(archive["source_geometry_hash"].item()),
                str(archive["subdivision_config_hash"].item())
                if "subdivision_config_hash" in archive.files
                else "unspecified",
                str(archive["coordinate_frame"].item())
                if "coordinate_frame" in archive.files
                else metadata.base_frame,
                int(archive["surface_cell_schema_version"].item())
                if "surface_cell_schema_version" in archive.files
                else 1,
            )
            stored_hash = str(archive["cell_table_hash"].item())
            stored_binding_hash = (
                str(archive["surface_binding_hash"].item())
                if "surface_binding_hash" in archive.files
                else table.binding_hash
            )
        if table.content_hash != stored_hash:
            raise ValueError("global surface cell table hash mismatch")
        if table.binding_hash != stored_binding_hash:
            raise ValueError("global surface cell binding hash mismatch")
        return table, metadata
