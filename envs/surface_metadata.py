"""Shared parametric-surface helpers for static and dynamic workpieces.

Plane and low-curvature cylinder patches share the same ``(u, v)`` paint-grid
coordinates.  Keeping geometry behind this module prevents rewards, safety
checks, observations, and visualization from silently using different surfaces.
"""

import torch


DEFAULT_DYNAMIC_WORKPIECE_POS = (1.5, 2.0, 1.0)


STATIC_SURFACE = {
    "surface_center": [1.5, 1.975, 1.24],
    "surface_normal": [0.0, 1.0, 0.0],
    "tangent_u": [1.0, 0.0, 0.0],
    "tangent_v": [0.0, 0.0, -1.0],
    "extent_u": 2.5,
    "extent_v": 1.5,
    "surface_mode": "plane",
    # Legacy aliases kept while older code still refers to board_*.
    "board_x": 1.5,
    "board_y": 2.0,
    "board_z": 1.24,
    "board_surface_y": 1.975,
    "board_w": 2.5,
    "board_h": 1.5,
}


def _normalize_list(vec):
    length = sum(v * v for v in vec) ** 0.5
    if length < 1e-8:
        return [0.0, 1.0, 0.0]
    return [float(v / length) for v in vec]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def tangent_frame_from_normal(normal):
    n = _normalize_list(normal)
    ref = [1.0, 0.0, 0.0]
    if abs(_dot(ref, n)) > 0.95:
        ref = [0.0, 0.0, 1.0]
    proj = _dot(ref, n)
    u = _normalize_list([ref[i] - proj * n[i] for i in range(3)])
    v = _normalize_list(_cross(n, u))
    return u, v


def static_surface_metadata():
    return dict(STATIC_SURFACE)


def surface_metadata_from_block_info(info, workpiece_pos=(0.0, 2.0, 0.0)):
    """Build normalized surface metadata from current or future block_info.json.

    If point-cloud preprocessing later writes surface_center/tangent_u/tangent_v,
    those values are used directly. Otherwise this derives a conservative plane
    from the block AABB and desired spray normal.
    """
    bbox = info.get("bounding_box", {})
    size = [float(v) for v in bbox.get("size", [1.0, 0.05, 1.0])]
    bbox_center = [float(v) for v in bbox.get("center", [0.0, 0.0, 0.0])]

    normal = _normalize_list(info.get("surface_normal", [0.0, 1.0, 0.0]))
    tangent_u = info.get("tangent_u")
    tangent_v = info.get("tangent_v")
    if tangent_u is None or tangent_v is None:
        tangent_u, tangent_v = tangent_frame_from_normal(normal)
    else:
        tangent_u = _normalize_list(tangent_u)
        tangent_v = _normalize_list(tangent_v)

    if "surface_center" in info:
        center_local = [float(v) for v in info["surface_center"]]
    elif "spray_plane_point" in info:
        center_local = [float(v) for v in info["spray_plane_point"]]
    else:
        # surface_normal here means desired spray direction. The accessible
        # surface is on the negative side of that direction.
        half_extent_n = 0.5 * sum(abs(normal[i]) * size[i] for i in range(3))
        center_local = [bbox_center[i] - normal[i] * half_extent_n for i in range(3)]

    center = [float(workpiece_pos[i] + center_local[i]) for i in range(3)]
    extent_u = float(info.get("extent_u", sum(abs(tangent_u[i]) * size[i] for i in range(3))))
    extent_v = float(info.get("extent_v", sum(abs(tangent_v[i]) * size[i] for i in range(3))))

    meta = {
        "surface_center": center,
        "surface_normal": normal,
        "tangent_u": tangent_u,
        "tangent_v": tangent_v,
        "extent_u": extent_u,
        "extent_v": extent_v,
        "surface_mode": info.get("surface_mode", "plane"),
        "bbox_size": size,
        # Legacy aliases.
        "board_x": center[0],
        "board_y": float(workpiece_pos[1]),
        "board_z": center[2],
        "board_surface_y": center[1],
        "board_w": extent_u,
        "board_h": extent_v,
    }
    if "internal_seams" in info:
        meta["internal_seams"] = info["internal_seams"]
    if "diagnostic_only" in info:
        meta["diagnostic_only"] = bool(info["diagnostic_only"])
        meta["diagnostic_reason"] = str(info.get("diagnostic_reason", ""))
    if meta["surface_mode"] == "cylinder":
        axis_point_local = [float(v) for v in info["cylinder_axis_point"]]
        meta.update(
            {
                "cylinder_axis_point": [
                    float(workpiece_pos[i] + axis_point_local[i]) for i in range(3)
                ],
                "cylinder_axis": _normalize_list(info.get("cylinder_axis", tangent_u)),
                "cylinder_radius": float(info["cylinder_radius"]),
                "cylinder_angle_min": float(info.get("cylinder_angle_min", -0.25)),
                "cylinder_angle_max": float(info.get("cylinder_angle_max", 0.25)),
            }
        )
    return meta


def get_surface_metadata(env):
    if hasattr(env, "board_constants") and env.board_constants:
        return env.board_constants
    return STATIC_SURFACE


def _tensor(values, device):
    return torch.tensor(values, device=device, dtype=torch.float32)


def surface_center(env):
    meta = get_surface_metadata(env)
    if "surface_center" in meta:
        return _tensor(meta["surface_center"], env.device)
    return _tensor([meta["board_x"], meta.get("board_surface_y", meta["board_y"]), meta["board_z"]], env.device)


def surface_normal(env):
    meta = get_surface_metadata(env)
    normal = _tensor(meta.get("surface_normal", [0.0, 1.0, 0.0]), env.device)
    return normal / (torch.linalg.norm(normal) + 1e-8)


def surface_frame(env):
    meta = get_surface_metadata(env)
    normal = surface_normal(env)
    if "tangent_u" in meta and "tangent_v" in meta:
        u_axis = _tensor(meta["tangent_u"], env.device)
        v_axis = _tensor(meta["tangent_v"], env.device)
        u_axis = u_axis / (torch.linalg.norm(u_axis) + 1e-8)
        v_axis = v_axis / (torch.linalg.norm(v_axis) + 1e-8)
        return u_axis, v_axis

    ref = _tensor([1.0, 0.0, 0.0], env.device)
    if torch.abs(torch.dot(ref, normal)) > 0.95:
        ref = _tensor([0.0, 0.0, 1.0], env.device)
    u_axis = ref - torch.dot(ref, normal) * normal
    u_axis = u_axis / (torch.linalg.norm(u_axis) + 1e-8)
    v_axis = torch.cross(normal, u_axis, dim=0)
    v_axis = v_axis / (torch.linalg.norm(v_axis) + 1e-8)
    return u_axis, v_axis


def surface_extents(env):
    meta = get_surface_metadata(env)
    return float(meta.get("extent_u", meta.get("board_w", 2.5))), float(meta.get("extent_v", meta.get("board_h", 1.5)))


def surface_mode(env):
    return str(get_surface_metadata(env).get("surface_mode", "plane"))


def _expand_axis(axis, reference):
    shape = [1] * (reference.ndim - 1) + [3]
    return axis.reshape(shape)


def surface_properties_at(env, pos):
    """Return closest point, spray normal, tangent frame, coordinates and curvature.

    ``pos`` may be ``[N, 3]`` or an arbitrary ``[..., 3]`` tensor. Curvatures
    are magnitudes in 1/m; the cylinder uses ``k_u=0`` and ``k_v=1/R``.
    """
    if surface_mode(env) != "cylinder":
        center = surface_center(env)
        normal = surface_normal(env)
        u_axis, v_axis = surface_frame(env)
        center_b = _expand_axis(center, pos)
        normal_b = _expand_axis(normal, pos)
        u_b = _expand_axis(u_axis, pos).expand_as(pos)
        v_b = _expand_axis(v_axis, pos).expand_as(pos)
        signed = torch.sum((center_b - pos) * normal_b, dim=-1)
        closest = pos + signed.unsqueeze(-1) * normal_b
        rel = closest - center_b
        coord_u = torch.sum(rel * u_b, dim=-1)
        coord_v = torch.sum(rel * v_b, dim=-1)
        curvature = torch.zeros((*pos.shape[:-1], 2), device=pos.device, dtype=pos.dtype)
        return closest, normal_b.expand_as(pos), u_b, v_b, coord_u, coord_v, signed, curvature

    meta = get_surface_metadata(env)
    axis_point = _tensor(meta["cylinder_axis_point"], env.device).to(dtype=pos.dtype)
    axis = _tensor(meta["cylinder_axis"], env.device).to(dtype=pos.dtype)
    axis = axis / (torch.linalg.norm(axis) + 1e-8)
    center_normal = surface_normal(env).to(dtype=pos.dtype)
    outward_ref = -center_normal
    tangent_v_ref = _tensor(meta["tangent_v"], env.device).to(dtype=pos.dtype)
    tangent_v_ref = tangent_v_ref / (torch.linalg.norm(tangent_v_ref) + 1e-8)
    radius = float(meta["cylinder_radius"])

    axis_b = _expand_axis(axis, pos)
    point_b = _expand_axis(axis_point, pos)
    rel = pos - point_b
    coord_u = torch.sum(rel * axis_b, dim=-1)
    radial = rel - coord_u.unsqueeze(-1) * axis_b
    radial_norm = torch.linalg.norm(radial, dim=-1, keepdim=True)
    outward_b = _expand_axis(outward_ref, pos).expand_as(pos)
    outward = torch.where(radial_norm > 1e-8, radial / torch.clamp(radial_norm, min=1e-8), outward_b)
    normal = -outward
    closest = point_b + coord_u.unsqueeze(-1) * axis_b + radius * outward
    signed = radial_norm.squeeze(-1) - radius

    tangent_v = torch.cross(outward, axis_b.expand_as(pos), dim=-1)
    tangent_v = tangent_v / (torch.linalg.norm(tangent_v, dim=-1, keepdim=True) + 1e-8)
    sin_theta = torch.sum(outward * _expand_axis(tangent_v_ref, pos), dim=-1)
    cos_theta = torch.sum(outward * _expand_axis(outward_ref, pos), dim=-1)
    coord_v = radius * torch.atan2(sin_theta, cos_theta)
    curvature = torch.zeros((*pos.shape[:-1], 2), device=pos.device, dtype=pos.dtype)
    curvature[..., 1] = 1.0 / radius
    return closest, normal, axis_b.expand_as(pos), tangent_v, coord_u, coord_v, signed, curvature


def surface_normal_at(env, pos):
    return surface_properties_at(env, pos)[1]


def surface_frame_at(env, pos):
    props = surface_properties_at(env, pos)
    return props[2], props[3]


def surface_curvatures_at(env, pos):
    return surface_properties_at(env, pos)[-1]


def surface_coordinates_at(env, pos):
    props = surface_properties_at(env, pos)
    return props[4], props[5]


def boundary_distance_at(env, pos):
    coord_u, coord_v = surface_coordinates_at(env, pos)
    extent_u, extent_v = surface_extents(env)
    return torch.minimum(extent_u * 0.5 - torch.abs(coord_u), extent_v * 0.5 - torch.abs(coord_v))


def surface_point_from_uv(env, coord_u, coord_v):
    """Map paint-grid coordinates to points on the configured surface."""
    coord_u = torch.as_tensor(coord_u, device=env.device, dtype=torch.float32)
    coord_v = torch.as_tensor(coord_v, device=env.device, dtype=torch.float32)
    coord_u, coord_v = torch.broadcast_tensors(coord_u, coord_v)
    if surface_mode(env) != "cylinder":
        center = surface_center(env)
        u_axis, v_axis = surface_frame(env)
        return center + coord_u.unsqueeze(-1) * u_axis + coord_v.unsqueeze(-1) * v_axis

    meta = get_surface_metadata(env)
    axis_point = _tensor(meta["cylinder_axis_point"], env.device)
    axis = _tensor(meta["cylinder_axis"], env.device)
    axis = axis / (torch.linalg.norm(axis) + 1e-8)
    outward_ref = -surface_normal(env)
    tangent_v_ref = _tensor(meta["tangent_v"], env.device)
    tangent_v_ref = tangent_v_ref / (torch.linalg.norm(tangent_v_ref) + 1e-8)
    radius = float(meta["cylinder_radius"])
    theta = coord_v / radius
    outward = torch.cos(theta).unsqueeze(-1) * outward_ref + torch.sin(theta).unsqueeze(-1) * tangent_v_ref
    return axis_point + coord_u.unsqueeze(-1) * axis + radius * outward


def signed_distance_to_surface(env, pos):
    return surface_properties_at(env, pos)[6]


def project_ray_to_surface(env, origin, direction, min_denom=1e-4):
    if surface_mode(env) == "cylinder":
        meta = get_surface_metadata(env)
        axis_point = _tensor(meta["cylinder_axis_point"], env.device)
        axis = _tensor(meta["cylinder_axis"], env.device)
        axis = axis / (torch.linalg.norm(axis) + 1e-8)
        radius = float(meta["cylinder_radius"])
        rel = origin - axis_point.unsqueeze(0)
        rel_perp = rel - torch.sum(rel * axis.unsqueeze(0), dim=1, keepdim=True) * axis.unsqueeze(0)
        dir_perp = direction - torch.sum(direction * axis.unsqueeze(0), dim=1, keepdim=True) * axis.unsqueeze(0)
        qa = torch.sum(dir_perp.square(), dim=1)
        qb = 2.0 * torch.sum(rel_perp * dir_perp, dim=1)
        qc = torch.sum(rel_perp.square(), dim=1) - radius * radius
        discriminant = qb.square() - 4.0 * qa * qc
        sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
        denom_q = torch.clamp(2.0 * qa, min=1e-8)
        t_near = (-qb - sqrt_disc) / denom_q
        t_far = (-qb + sqrt_disc) / denom_q
        t = torch.where(t_near > 1e-5, t_near, t_far)
        valid_hit = (qa > 1e-8) & (discriminant >= 0.0) & (t > 1e-5)
        t = torch.where(valid_hit, t, torch.full_like(t, -1.0))
        hit = origin + t.unsqueeze(1) * direction
        props = surface_properties_at(env, hit)
        hit_u, hit_v = props[4], props[5]
        denom = torch.sum(direction * props[1], dim=1)
        return t, hit, hit_u, hit_v, denom

    center = surface_center(env)
    normal = surface_normal(env)
    u_axis, v_axis = surface_frame(env)
    denom = torch.sum(direction * normal.unsqueeze(0), dim=1)
    denom_safe = torch.where(
        torch.abs(denom) >= min_denom,
        denom,
        torch.where(denom >= 0.0, torch.full_like(denom, min_denom), torch.full_like(denom, -min_denom)),
    )
    t = torch.sum((center.unsqueeze(0) - origin) * normal.unsqueeze(0), dim=1) / denom_safe
    hit = origin + t.unsqueeze(1) * direction
    rel = hit - center.unsqueeze(0)
    hit_u = torch.sum(rel * u_axis.unsqueeze(0), dim=1)
    hit_v = torch.sum(rel * v_axis.unsqueeze(0), dim=1)
    return t, hit, hit_u, hit_v, denom
