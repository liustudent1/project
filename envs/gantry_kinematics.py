"""Gantry spray-arm kinematic constants and lightweight inverse mapping.

The CAD/URDF frame convention used by this project keeps all frame axes aligned
at the zero pose:

- move1 translates along base +Y.
- move2 translates along base +X.
- move3 translates along base +Z.
- rotate1 rotates about local/world Z at the zero pose.
- rotate2 rotates about local Y after rotate1.
- the spray/nozzle forward axis is local +X.
- Link_5/RayCaster is treated as frame 6; the physical nozzle mouth is frame 8.

All distances are in meters and joint angles are in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


JOINT_NAMES = ("move1", "move2", "move3", "rotate1", "rotate2")


@dataclass(frozen=True)
class GantryKinematics:
    base_z: float = 2.48
    frame1_to_2_y: float = 0.9175
    frame2_to_3_x: float = 1.06375
    frame3_to_4_y: float = 0.548
    frame4_to_5_z: float = -0.81446
    frame5_to_6_z: float = -0.072
    frame6_to_7_y: float = 0.1019
    frame7_to_nozzle_x: float = 0.0655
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
    def tcp_offset_from_frame6(self) -> tuple[float, float, float]:
        """Physical nozzle mouth/frame 8 offset from frame 6 in the local tool frame."""
        return (self.frame7_to_nozzle_x, self.frame6_to_7_y, 0.0)

    @property
    def zero_nozzle_offset(self) -> torch.Tensor:
        """Nozzle mouth/frame 8 position at zero joints, relative to robot root/world axes."""
        return self.zero_frame6_offset + torch.tensor(self.tcp_offset_from_frame6, dtype=torch.float32)

    @property
    def raycaster_offset_from_link5_prim(self) -> tuple[float, float, float]:
        """Offset used to place the RayCaster at frame 6 from the current USD Link_5 prim."""
        return (0.0, 0.0, self.frame5_to_6_z)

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


def quat_rotate(q: torch.Tensor, v: torch.Tensor | tuple[float, float, float]) -> torch.Tensor:
    """Rotate vector v by quaternion q. q is [N,4] in [w,x,y,z] order."""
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


def nozzle_tcp_from_sensor_data(sensor_data, env_origins: torch.Tensor, kin: GantryKinematics = DEFAULT_KINEMATICS):
    """Return physical nozzle mouth position in env coordinates and the sensor/tool quaternion."""
    frame6_pos_env = sensor_data.pos_w - env_origins
    offset = quat_rotate(sensor_data.quat_w, kin.tcp_offset_from_frame6)
    return frame6_pos_env + offset, sensor_data.quat_w


def rotary_joints_to_tcp_offset(rotary_joints: torch.Tensor, kin: GantryKinematics = DEFAULT_KINEMATICS) -> torch.Tensor:
    """Rotate the local frame6->nozzle offset into world axes for [rotate1, rotate2]."""
    rotate1 = rotary_joints[:, 0]
    rotate2 = rotary_joints[:, 1]
    yaw = rotate1 / kin.rotate1_sign
    pitch = rotate2 / kin.rotate2_sign
    local = torch.tensor(kin.tcp_offset_from_frame6, dtype=rotary_joints.dtype, device=rotary_joints.device)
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


def joint_positions_to_nozzle_position(joint_positions: torch.Tensor, kin: GantryKinematics = DEFAULT_KINEMATICS) -> torch.Tensor:
    """Forward kinematics for the physical nozzle mouth/frame 8 in env coordinates."""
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


def nozzle_position_to_prismatic_joints(
    nozzle_pos: torch.Tensor,
    rotary_joints: torch.Tensor | None = None,
    kin: GantryKinematics = DEFAULT_KINEMATICS,
) -> torch.Tensor:
    """Map nozzle world/env position to move1/move2/move3.

    If rotary_joints is omitted, zero wrist angles are assumed. For spraying
    paths prefer surface_targets_to_joints(), which computes rotary first.
    """
    if rotary_joints is None:
        rotary_joints = torch.zeros((nozzle_pos.shape[0], 2), dtype=nozzle_pos.dtype, device=nozzle_pos.device)
    frame6_pos = nozzle_pos - rotary_joints_to_tcp_offset(rotary_joints, kin)
    return frame6_position_to_prismatic_joints(frame6_pos, kin)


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
    prismatic = nozzle_position_to_prismatic_joints(nozzle_pos, rotary, kin)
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
    offset = kin.zero_nozzle_offset.tolist()
    tcp = kin.tcp_offset_from_frame6
    ray = kin.raycaster_offset_from_link5_prim
    signs = (kin.move1_sign, kin.move2_sign, kin.move3_sign, kin.rotate1_sign, kin.rotate2_sign)
    print(f"{prefix} zero frame-6 offset from robot root [x,y,z] = [{frame6[0]:.6f}, {frame6[1]:.6f}, {frame6[2]:.6f}] m")
    print(f"{prefix} zero nozzle offset from robot root [x,y,z] = [{offset[0]:.6f}, {offset[1]:.6f}, {offset[2]:.6f}] m")
    print(f"{prefix} TCP offset frame6->frame8/nozzle = {tcp} m")
    print(f"{prefix} RayCaster offset from current Link_5 prim to frame6 = {ray} m")
    print(f"{prefix} joint signs [move1,move2,move3,rotate1,rotate2] = {signs}")
    print(f"{prefix} move axes: move1=Y, move2=X, move3=Z; nozzle forward=local +X")
