"""Gantry spray-arm kinematic constants and lightweight inverse mapping.

The CAD/URDF frame convention used by this project keeps all frame axes aligned
at the zero pose:

- move1 translates along base +Y.
- move2 translates along base +X.
- move3 translates along base +Z.
- rotate1 rotates about local/world Z at the zero pose.
- rotate2 rotates about local Y after rotate1.
- the spray/nozzle forward axis is local +X.
- Link_5/RayCaster provides the legacy sensor frame; the physical nozzle mouth is ``spray_tcp``.

All distances are in meters and joint angles are in radians.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from envs.isaaclab3_compat import torch_view
from envs.tool_frames import (
    ANALYTIC_FRAME5_TO_LINK5_Z_M,
    SPRAY_AXIS_TCP,
    T_LINK5_LEGACY_SENSOR_TRANSLATION_M,
    T_LINK5_SPRAY_TCP_QUAT_WXYZ,
    T_LINK5_SPRAY_TCP_TRANSLATION_M,
    link5_spray_tcp_pose_torch,
    quat_multiply_wxyz_torch,
)


JOINT_NAMES = ("move1", "move2", "move3", "rotate1", "rotate2")
# Scene key of the legacy RayCaster frame; ``spray_tcp`` itself is analytical.
SENSOR_FRAME_NAME = "spray_gun_sensor"
SPRAY_TCP_FRAME_NAME = "spray_tcp"
SPRAY_AXIS_LOCAL = SPRAY_AXIS_TCP


@dataclass(frozen=True)
class GantryKinematics:
    base_z: float = 2.48
    frame1_to_2_y: float = 0.9175
    frame2_to_3_x: float = 1.06375
    frame3_to_4_y: float = 0.548
    frame4_to_5_z: float = -0.81446
    frame5_to_6_z: float = ANALYTIC_FRAME5_TO_LINK5_Z_M
    # Isaac/USD positive prismatic joint values move the TCP along -Y/-X/-Z.
    move1_sign: float = -1.0
    move2_sign: float = -1.0
    move3_sign: float = -1.0
    rotate1_sign: float = -1.0
    rotate2_sign: float = 1.0

    @property
    def zero_frame6_offset(self) -> torch.Tensor:
        """Frame 6/Link_5 sensor origin at zero joints, relative to robot root/world axes."""
        return torch.tensor(
            [
                self.frame2_to_3_x,
                self.frame1_to_2_y + self.frame3_to_4_y,
                self.frame4_to_5_z + self.frame5_to_6_z,
            ],
            dtype=torch.float32,
        )

    @property
    def spray_tcp_offset_from_link5(self) -> tuple[float, float, float]:
        """Canonical physical ``Link_5 -> spray_tcp`` translation."""
        return T_LINK5_SPRAY_TCP_TRANSLATION_M

    @property
    def frame6_to_7_y(self) -> float:
        """Deprecated mechanical-chain alias for the canonical TCP Y offset."""
        return T_LINK5_SPRAY_TCP_TRANSLATION_M[1]

    @property
    def frame7_to_nozzle_x(self) -> float:
        """Deprecated mechanical-chain alias for the canonical TCP X offset."""
        return T_LINK5_SPRAY_TCP_TRANSLATION_M[0]

    @property
    def tcp_offset_from_frame6(self) -> tuple[float, float, float]:
        """Backward-compatible mechanical alias for the canonical Link_5 TCP."""
        return self.spray_tcp_offset_from_link5

    @property
    def zero_nozzle_offset(self) -> torch.Tensor:
        """Backward-compatible alias for :attr:`zero_spray_tcp_offset`."""
        return self.zero_spray_tcp_offset

    @property
    def zero_spray_tcp_offset(self) -> torch.Tensor:
        """``spray_tcp`` position at zero joints, relative to robot root/world axes."""
        return self.zero_frame6_offset + torch.tensor(
            self.spray_tcp_offset_from_link5, dtype=torch.float32
        )

    @property
    def raycaster_offset_from_link5_prim(self) -> tuple[float, float, float]:
        """Deprecated access to the separately-versioned legacy sensor frame."""
        return T_LINK5_LEGACY_SENSOR_TRANSLATION_M

    @property
    def sensor_offset_from_link5(self) -> tuple[float, float, float]:
        """Backward-compatible alias for the RayCaster frame-6 offset."""
        return self.raycaster_offset_from_link5_prim


DEFAULT_KINEMATICS = GantryKinematics()


JOINT_LIMITS = {
    "move1": (-4.300, 0.800),
    "move2": (-2.200, 0.600),
    "move3": (0.000, 0.750),
    "rotate1": (-3.140, 3.140),
    "rotate2": (-3.140, 3.140),
}


def normalize_rows(vec: torch.Tensor) -> torch.Tensor:
    return vec / (torch.linalg.norm(vec, dim=1, keepdim=True) + 1e-8)


def quat_rotate_wxyz(
    quat_wxyz: torch.Tensor,
    vector: torch.Tensor | tuple[float, float, float],
) -> torch.Tensor:
    """Rotate a vector by an internal/archive ``wxyz`` quaternion."""

    q = quat_wxyz
    v = vector
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v, dtype=q.dtype, device=q.device)
    else:
        v = v.to(device=q.device, dtype=q.dtype)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return torch.stack([rx, ry, rz], dim=1)


def quat_rotate(
    quat_wxyz: torch.Tensor,
    vector: torch.Tensor | tuple[float, float, float],
) -> torch.Tensor:
    """Backward-compatible alias for :func:`quat_rotate_wxyz`."""

    return quat_rotate_wxyz(quat_wxyz, vector)


def spray_tcp_from_sensor_data(
    sensor_data,
    env_origins: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
):
    """Reject the retired sensor-as-spray-TCP chain.

    RayCaster data describes the separately-versioned legacy sensor frame.  It
    must never be promoted to the canonical physical spray TCP.
    """

    del sensor_data, env_origins, kin
    raise RuntimeError(
        "legacy RayCaster sensor data cannot define canonical spray_tcp; "
        "use spray_tcp_from_robot_data()"
    )


def nozzle_tcp_from_sensor_data(
    sensor_data,
    env_origins: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
):
    """Backward-compatible alias for :func:`spray_tcp_from_sensor_data`."""
    return spray_tcp_from_sensor_data(sensor_data, env_origins, kin)


def spray_tcp_from_robot_data(
    robot,
    env_origins: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the canonical TCP from the Isaac ``Link_5`` rigid-body pose.

    Isaac body quaternions are read as ``xyzw``.  The returned quaternion is
    normalized project/archive ``wxyz``.
    """

    if "Link_5" not in robot.body_names:
        raise ValueError(f"Link_5 is absent from articulation bodies: {robot.body_names}")
    link_index = robot.body_names.index("Link_5")
    link_position_world = torch_view(
        robot.data.body_pos_w,
        name="robot.data.body_pos_w",
    )[:, link_index]
    link_quaternion_xyzw = torch_view(
        robot.data.body_quat_w,
        name="robot.data.body_quat_w",
    )[:, link_index]
    return link5_spray_tcp_pose_torch(
        link_position_world - env_origins,
        link_quaternion_xyzw,
    )


def rotary_joints_to_tcp_offset(rotary_joints: torch.Tensor, kin: GantryKinematics = DEFAULT_KINEMATICS) -> torch.Tensor:
    """Rotate the local frame6->nozzle offset into world axes for [rotate1, rotate2]."""
    rotate1 = rotary_joints[:, 0]
    rotate2 = rotary_joints[:, 1]
    yaw = rotate1 / kin.rotate1_sign
    pitch = rotate2 / kin.rotate2_sign
    local = torch.tensor(
        kin.spray_tcp_offset_from_link5,
        dtype=rotary_joints.dtype,
        device=rotary_joints.device,
    )
    lx, ly, lz = local[0], local[1], local[2]

    cp = torch.cos(pitch)
    sp = torch.sin(pitch)
    cy = torch.cos(yaw)
    sy = torch.sin(yaw)

    x_after_pitch = cp * lx + sp * lz
    y_after_pitch = ly + torch.zeros_like(x_after_pitch)
    z_after_pitch = -sp * lx + cp * lz

    x_world = cy * x_after_pitch - sy * y_after_pitch
    y_world = sy * x_after_pitch + cy * y_after_pitch
    z_world = z_after_pitch
    return torch.stack([x_world, y_world, z_world], dim=1)


def frame6_position_to_prismatic_joints(frame6_pos: torch.Tensor, kin: GantryKinematics = DEFAULT_KINEMATICS) -> torch.Tensor:
    """Map frame-6 world/env position to move1/move2/move3."""
    offset = kin.zero_frame6_offset.to(frame6_pos.device)
    move1 = kin.move1_sign * (frame6_pos[:, 1] - offset[1])
    move2 = kin.move2_sign * (frame6_pos[:, 0] - offset[0])
    move3 = kin.move3_sign * (frame6_pos[:, 2] - kin.base_z - offset[2])
    return torch.stack([move1, move2, move3], dim=1)


def joint_positions_to_spray_tcp_position(
    joint_positions: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> torch.Tensor:
    """Forward kinematics for ``spray_tcp`` in environment coordinates."""
    zero = kin.zero_frame6_offset.to(joint_positions.device)
    move1 = joint_positions[:, 0]
    move2 = joint_positions[:, 1]
    move3 = joint_positions[:, 2]
    frame6_pos = torch.stack(
        [
            zero[0] + move2 / kin.move2_sign,
            zero[1] + move1 / kin.move1_sign,
            kin.base_z + zero[2] + move3 / kin.move3_sign,
        ],
        dim=1,
    )
    return frame6_pos + rotary_joints_to_tcp_offset(joint_positions[:, 3:5], kin)


def joint_positions_to_nozzle_position(
    joint_positions: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> torch.Tensor:
    """Backward-compatible alias for :func:`joint_positions_to_spray_tcp_position`."""
    return joint_positions_to_spray_tcp_position(joint_positions, kin)


def joint_positions_to_spray_tcp_pose(
    joint_positions: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``spray_tcp`` position and quaternion [w,x,y,z] from actual joints."""
    position = joint_positions_to_spray_tcp_position(joint_positions, kin)
    yaw = joint_positions[:, 3] / kin.rotate1_sign
    pitch = joint_positions[:, 4] / kin.rotate2_sign
    cy = torch.cos(0.5 * yaw)
    sy = torch.sin(0.5 * yaw)
    cp = torch.cos(0.5 * pitch)
    sp = torch.sin(0.5 * pitch)
    wrist_quat_wxyz = torch.stack(
        (
            cy * cp,
            -sy * sp,
            cy * sp,
            sy * cp,
        ),
        dim=1,
    )
    canonical_local_quat_wxyz = torch.tensor(
        T_LINK5_SPRAY_TCP_QUAT_WXYZ,
        dtype=wrist_quat_wxyz.dtype,
        device=wrist_quat_wxyz.device,
    ).expand_as(wrist_quat_wxyz)
    quat_wxyz = quat_multiply_wxyz_torch(
        normalize_rows(wrist_quat_wxyz),
        canonical_local_quat_wxyz,
    )
    return position, normalize_rows(quat_wxyz)


def joint_positions_to_nozzle_pose(
    joint_positions: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible alias for :func:`joint_positions_to_spray_tcp_pose`."""
    return joint_positions_to_spray_tcp_pose(joint_positions, kin)


def spray_tcp_position_to_prismatic_joints(
    spray_tcp_pos: torch.Tensor,
    rotary_joints: torch.Tensor | None = None,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> torch.Tensor:
    """Map ``spray_tcp`` world/env position to move1/move2/move3.

    If rotary_joints is omitted, zero wrist angles are assumed. For spraying
    paths prefer surface_targets_to_joints(), which computes rotary first.
    """
    if rotary_joints is None:
        rotary_joints = torch.zeros(
            (spray_tcp_pos.shape[0], 2),
            dtype=spray_tcp_pos.dtype,
            device=spray_tcp_pos.device,
        )
    frame6_pos = spray_tcp_pos - rotary_joints_to_tcp_offset(rotary_joints, kin)
    return frame6_position_to_prismatic_joints(frame6_pos, kin)


def nozzle_position_to_prismatic_joints(
    nozzle_pos: torch.Tensor,
    rotary_joints: torch.Tensor | None = None,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> torch.Tensor:
    """Backward-compatible alias for :func:`spray_tcp_position_to_prismatic_joints`."""
    return spray_tcp_position_to_prismatic_joints(nozzle_pos, rotary_joints, kin)


def normal_to_rotary_joints(
    target_normal: torch.Tensor,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
    preferred_tool_y: torch.Tensor | None = None,
    vertical_yaw_threshold: float = 0.99995,
) -> torch.Tensor:
    """Map desired spray direction to rotate1/rotate2 for a local +X nozzle.

    With only two rotary joints, yaw is fixed by the horizontal component of
    the desired spray normal. Only for an almost exactly vertical normal is yaw
    truly singular; in that narrow case we can choose yaw to place tool local
    +Y along the raster sweep direction without changing local +X alignment.
    """
    normal = normalize_rows(target_normal)
    yaw = torch.atan2(normal[:, 1], normal[:, 0])
    pitch = torch.asin(torch.clamp(-normal[:, 2], -1.0, 1.0))

    if preferred_tool_y is not None:
        pref = normalize_rows(preferred_tool_y.to(device=normal.device, dtype=normal.dtype))
        pref_xy_norm = torch.linalg.norm(pref[:, :2], dim=1)
        preferred_yaw = torch.atan2(-pref[:, 0], pref[:, 1])
        normal_xy_norm = torch.linalg.norm(normal[:, :2], dim=1)
        near_vertical = (
            (torch.abs(normal[:, 2]) > vertical_yaw_threshold)
            & (normal_xy_norm < 1e-4)
            & (pref_xy_norm > 1e-4)
        )
        yaw = torch.where(near_vertical, preferred_yaw, yaw)

    rotate1 = kin.rotate1_sign * yaw
    rotate2 = kin.rotate2_sign * pitch
    return torch.stack([rotate1, rotate2], dim=1)


def surface_targets_to_joints(
    target_pos: torch.Tensor,
    target_normal: torch.Tensor,
    standoff: float = 0.35,
    positions_are: str = "surface",
    kin: GantryKinematics = DEFAULT_KINEMATICS,
    preferred_tool_y: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert target surface/nozzle poses to [move1, move2, move3, rotate1, rotate2]."""
    normal = normalize_rows(target_normal)
    nozzle_pos = target_pos.clone()
    if positions_are == "surface":
        nozzle_pos = target_pos - normal * standoff
    elif positions_are != "nozzle":
        raise ValueError(f"positions_are must be 'surface' or 'nozzle', got {positions_are!r}")
    rotary = normal_to_rotary_joints(normal, kin, preferred_tool_y=preferred_tool_y)
    prismatic = spray_tcp_position_to_prismatic_joints(nozzle_pos, rotary, kin)
    return torch.cat([prismatic, rotary], dim=1)


def limit_report(joint_positions: torch.Tensor) -> list[str]:
    """Return human-readable limit warnings for a [N,5] joint trajectory."""
    warnings = []
    for i, name in enumerate(JOINT_NAMES):
        lower, upper = JOINT_LIMITS[name]
        values = joint_positions[:, i]
        min_v = values.min().item()
        max_v = values.max().item()
        if min_v < lower or max_v > upper:
            warnings.append(
                f"{name}: range=[{min_v:.6f}, {max_v:.6f}], limit=[{lower:.6f}, {upper:.6f}]"
            )
    return warnings


def print_kinematic_summary(prefix: str = "[KIN]") -> None:
    kin = DEFAULT_KINEMATICS
    frame6 = kin.zero_frame6_offset.tolist()
    offset = kin.zero_spray_tcp_offset.tolist()
    tcp = kin.spray_tcp_offset_from_link5
    ray = kin.raycaster_offset_from_link5_prim
    signs = (kin.move1_sign, kin.move2_sign, kin.move3_sign, kin.rotate1_sign, kin.rotate2_sign)
    print(f"{prefix} zero frame-6 offset from robot root [x,y,z] = [{frame6[0]:.6f}, {frame6[1]:.6f}, {frame6[2]:.6f}] m")
    print(f"{prefix} zero spray_tcp offset from robot root [x,y,z] = [{offset[0]:.6f}, {offset[1]:.6f}, {offset[2]:.6f}] m")
    print(f"{prefix} canonical Link_5->spray_tcp translation = {tcp} m")
    print(f"{prefix} RayCaster offset from current Link_5 prim to frame6 = {ray} m")
    print(f"{prefix} joint signs [move1,move2,move3,rotate1,rotate2] = {signs}")
    print(f"{prefix} move axes: move1=Y, move2=X, move3=Z; spray_axis=local +X")
