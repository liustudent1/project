"""Shared surface metadata helpers for static boards and dynamic blocks.

The current reward model uses a local tangent plane as a light-weight paint
surface. Later point-cloud paint cells can be added behind this same interface.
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


def signed_distance_to_surface(env, pos):
    center = surface_center(env).unsqueeze(0)
    normal = surface_normal(env).unsqueeze(0)
    return torch.sum((center - pos) * normal, dim=1)


def project_ray_to_surface(env, origin, direction, min_denom=1e-4):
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
