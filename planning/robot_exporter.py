from __future__ import annotations

import csv
import os
from pathlib import Path

from planning.archive_schema import ArchiveMetadata
from planning.global_plan_archive import LoadedGlobalPlan


class RobotExporter:
    FIELDNAMES = (
        "time",
        "move1",
        "move2",
        "move3",
        "rotate1",
        "rotate2",
        "spray",
        "schema_version",
        "units",
        "base_frame",
        "quaternion_order",
        "control_dt",
        "config_hash",
        "tcp_frame_schema_version",
        "tcp_frame_contract_hash",
        "tcp_frame_source",
        "tcp_frame_physical_confirmation",
        "deposition_model_schema_version",
        "deposition_model_contract_hash",
        "deposition_model_source",
        "deposition_model_dtype",
        "deposition_accumulation_semantics",
        "deposition_max_thickness",
    )

    def export_csv(self, plan: LoadedGlobalPlan, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        trajectory = plan.trajectory.trajectory
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            writer.writeheader()
            for timestamp, joints, spray in zip(
                trajectory.timestamps,
                trajectory.actual_joint_state,
                trajectory.spray_state,
            ):
                writer.writerow(
                    {
                        "time": float(timestamp),
                        "move1": float(joints[0]),
                        "move2": float(joints[1]),
                        "move3": float(joints[2]),
                        "rotate1": float(joints[3]),
                        "rotate2": float(joints[4]),
                        "spray": int(bool(spray)),
                        **_metadata_columns(plan.metadata),
                    }
                )
        os.replace(temporary, output)
        return output


def _metadata_columns(metadata: ArchiveMetadata) -> dict[str, object]:
    return {
        "schema_version": metadata.schema_version,
        "units": "SI",
        "base_frame": metadata.base_frame,
        "quaternion_order": metadata.quaternion_order,
        "control_dt": metadata.control_dt,
        "config_hash": metadata.config_hash,
        **metadata.tcp_frame_metadata,
        **metadata.deposition_model_metadata,
    }
