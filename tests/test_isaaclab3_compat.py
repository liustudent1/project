from __future__ import annotations

import pytest
import torch

from envs.isaaclab3_compat import (
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    torch_snapshot,
    torch_view,
)


class _ProxyArrayStub:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


def test_proxy_array_torch_view_and_snapshot_contract() -> None:
    source = torch.tensor([[1.0, 2.0]])
    proxy = _ProxyArrayStub(source)

    live = torch_view(proxy, name="joint_pos")
    snapshot = torch_snapshot(proxy, name="joint_pos")

    assert live.data_ptr() == source.data_ptr()
    assert snapshot.data_ptr() != source.data_ptr()
    source[0, 0] = 9.0
    assert live[0, 0].item() == 9.0
    assert snapshot[0, 0].item() == 1.0


def test_torch_view_rejects_non_tensor_state() -> None:
    with pytest.raises(TypeError, match="neither torch.Tensor nor a ProxyArray"):
        torch_view(object(), name="bad_state")


def test_quaternion_order_round_trip_and_known_identity() -> None:
    quat_wxyz = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.5, -0.5, -0.5, 0.5]],
        dtype=torch.float64,
    )
    quat_xyzw = quat_wxyz_to_xyzw(quat_wxyz)

    assert torch.equal(quat_xyzw[0], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64))
    assert torch.equal(quat_xyzw[1], torch.tensor([-0.5, -0.5, 0.5, 0.5], dtype=torch.float64))
    assert torch.equal(quat_xyzw_to_wxyz(quat_xyzw), quat_wxyz)


def test_quaternion_conversion_requires_four_components() -> None:
    with pytest.raises(ValueError, match="final dimension of 4"):
        quat_xyzw_to_wxyz(torch.zeros(2, 3))
    with pytest.raises(ValueError, match="final dimension of 4"):
        quat_wxyz_to_xyzw(torch.zeros(2, 5))
