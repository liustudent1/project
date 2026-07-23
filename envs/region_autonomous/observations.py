from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RegionObservationInput:
    target_mask: torch.Tensor
    forbidden_mask: torch.Tensor
    thickness: torch.Tensor
    boundary_distance: torch.Tensor
    reachability: torch.Tensor
    joint_position: torch.Tensor
    joint_lower: torch.Tensor
    joint_upper: torch.Tensor
    tcp_local: torch.Tensor
    orientation_error: torch.Tensor
    scan_direction: torch.Tensor
    exit_local: torch.Tensor
    exit_mask: torch.Tensor
    previous_action: torch.Tensor
    spray_on: torch.Tensor
    remaining_fraction: torch.Tensor


def build_region_observation(
    data: RegionObservationInput,
    *,
    target_film: float,
    minimum_film: float,
    maximum_film: float,
) -> dict[str, torch.Tensor]:
    shape = data.thickness.shape
    for field in (
        data.target_mask,
        data.forbidden_mask,
        data.boundary_distance,
        data.reachability,
    ):
        if field.shape != shape:
            raise ValueError("all grid observation fields must share one shape")
    if data.exit_local.shape != (2, 5) or data.exit_mask.shape != (2,):
        raise ValueError("the minimal task requires exactly two five-dimensional exit descriptors")

    thickness_norm = torch.clamp(data.thickness / maximum_film, 0.0, 2.0)
    deficit = torch.clamp((minimum_film - data.thickness) / minimum_film, 0.0, 1.0)
    grid = torch.stack(
        (
            data.target_mask.to(data.thickness.dtype),
            data.forbidden_mask.to(data.thickness.dtype),
            thickness_norm,
            deficit,
            data.boundary_distance,
            data.reachability,
        ),
        dim=0,
    )
    joint_span = torch.clamp(data.joint_upper - data.joint_lower, min=1.0e-6)
    joint_norm = 2.0 * (data.joint_position - data.joint_lower) / joint_span - 1.0
    target = data.target_mask.to(torch.bool)
    target_count = torch.clamp(target.sum(), min=1)
    coverage = ((data.thickness >= minimum_film) & target).sum() / target_count
    underpaint = ((data.thickness < minimum_film) & target).sum() / target_count
    overpaint = ((data.thickness > maximum_film) & target).sum() / target_count
    process = torch.as_tensor(
        [target_film, minimum_film, maximum_film],
        dtype=data.thickness.dtype,
        device=data.thickness.device,
    ) / maximum_film
    robot = torch.cat(
        (
            joint_norm.reshape(-1),
            data.tcp_local.reshape(-1),
            data.orientation_error.reshape(-1),
            data.scan_direction.reshape(-1),
            data.exit_local.reshape(-1),
            data.exit_mask.to(data.thickness.dtype).reshape(-1),
            process,
            data.remaining_fraction.reshape(-1),
            data.previous_action.reshape(-1),
            data.spray_on.to(data.thickness.dtype).reshape(-1),
            torch.stack((coverage, underpaint, overpaint)),
        )
    )
    return {"grid": grid, "robot": robot}
