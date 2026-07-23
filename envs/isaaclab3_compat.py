"""Small, explicit Isaac Lab 3.0 tensor and quaternion boundary helpers."""

from __future__ import annotations

from typing import Any

import torch


def torch_view(value: Any, *, name: str = "value") -> torch.Tensor:
    """Return a live Torch view from a Tensor or Isaac Lab 3 ProxyArray."""

    if isinstance(value, torch.Tensor):
        return value
    tensor = getattr(value, "torch", None)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} is neither torch.Tensor nor a ProxyArray with .torch")
    return tensor


def torch_snapshot(value: Any, *, name: str = "value") -> torch.Tensor:
    """Detach and clone state that must survive later simulation updates."""

    return torch_view(value, name=name).detach().clone()


def quat_xyzw_to_wxyz(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert Isaac runtime ``xyzw`` quaternions to internal/archive ``wxyz``."""

    if quat_xyzw.shape[-1] != 4:
        raise ValueError("xyzw quaternion tensor must have a final dimension of 4")
    return torch.cat((quat_xyzw[..., 3:4], quat_xyzw[..., 0:3]), dim=-1)


def quat_wxyz_to_xyzw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert internal/archive ``wxyz`` quaternions to Isaac runtime ``xyzw``."""

    if quat_wxyz.shape[-1] != 4:
        raise ValueError("wxyz quaternion tensor must have a final dimension of 4")
    return torch.cat((quat_wxyz[..., 1:4], quat_wxyz[..., 0:1]), dim=-1)
