from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PaintTransition:
    before: torch.Tensor
    after: torch.Tensor
    applied_delta: torch.Tensor
    useful_deposit: torch.Tensor
    deficit_reduction: torch.Tensor
    new_overpaint: torch.Tensor
    forbidden_deposition_ratio: torch.Tensor
    forbidden_affected_area_ratio: torch.Tensor
    cross_region_deposition: torch.Tensor
    cross_region_deposition_ratio: torch.Tensor


def apply_thickness_delta(
    thickness: torch.Tensor,
    deposit_delta: torch.Tensor,
    target_mask: torch.Tensor,
    forbidden_mask: torch.Tensor,
    *,
    target_film: float,
    maximum_film: float,
    neighbor_region_mask: torch.Tensor | None = None,
    forbidden_cell_threshold: float = 0.01,
) -> PaintTransition:
    if thickness.shape != deposit_delta.shape:
        raise ValueError("thickness and deposit_delta must have the same shape")
    if target_mask.shape != thickness.shape or forbidden_mask.shape != thickness.shape:
        raise ValueError("paint masks must match thickness shape")
    if torch.any(deposit_delta < 0.0):
        raise ValueError("deposit_delta must be non-negative")

    target = target_mask.to(dtype=torch.bool)
    forbidden = forbidden_mask.to(dtype=torch.bool)
    neighbor = (
        torch.zeros_like(target)
        if neighbor_region_mask is None
        else neighbor_region_mask.to(dtype=torch.bool)
    )
    if neighbor.shape != thickness.shape:
        raise ValueError("neighbor_region_mask must match thickness shape")
    if torch.any(target & neighbor) or torch.any(neighbor & forbidden):
        raise ValueError("neighbor region cells must be distinct from target and forbidden cells")
    before = thickness
    after = before + deposit_delta
    deficit_before = torch.clamp(target_film - before, min=0.0)
    deficit_after = torch.clamp(target_film - after, min=0.0)
    useful = torch.where(target, torch.minimum(deposit_delta, deficit_before), torch.zeros_like(deposit_delta))
    deficit_reduction = torch.where(target, deficit_before - deficit_after, torch.zeros_like(deposit_delta))
    over_before = torch.clamp(before - maximum_film, min=0.0)
    over_after = torch.clamp(after - maximum_film, min=0.0)
    new_overpaint = torch.where(target, over_after - over_before, torch.zeros_like(deposit_delta))
    target_deposition = torch.where(target, deposit_delta, torch.zeros_like(deposit_delta)).sum()
    forbidden_deposition = torch.where(
        forbidden, deposit_delta, torch.zeros_like(deposit_delta)
    ).sum()
    cross_region_deposition = torch.where(
        neighbor, deposit_delta, torch.zeros_like(deposit_delta)
    ).sum()
    deposition_denominator = torch.clamp(target_deposition, min=1.0e-8)
    forbidden_affected_area_ratio = (
        ((after >= forbidden_cell_threshold) & forbidden).sum()
        / torch.clamp(forbidden.sum(), min=1)
    )
    return PaintTransition(
        before=before,
        after=after,
        applied_delta=deposit_delta,
        useful_deposit=useful,
        deficit_reduction=deficit_reduction,
        new_overpaint=new_overpaint,
        forbidden_deposition_ratio=forbidden_deposition / deposition_denominator,
        forbidden_affected_area_ratio=forbidden_affected_area_ratio,
        cross_region_deposition=cross_region_deposition,
        cross_region_deposition_ratio=cross_region_deposition
        / deposition_denominator,
    )
