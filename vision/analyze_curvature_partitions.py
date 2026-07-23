"""Analyze curvature regions without physically splitting the source mesh.

This diagnostic samples one continuous mesh/point cloud, estimates a local
2-D shape operator from neighboring positions and normals, and writes a
conceptual partition manifest. Geometry is never cropped or duplicated here;
the result is intended to justify later region-specific planning parameters.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate curvature partitions on one continuous surface.")
    parser.add_argument("--input", required=True, help="OBJ/PLY mesh or point cloud path.")
    parser.add_argument("--output", default=None, help="Output manifest. Defaults beside the input file.")
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42, help="Open3D sampling seed for reproducible partitions.")
    parser.add_argument("--knn", type=int, default=28)
    parser.add_argument(
        "--curvature_jump_threshold",
        type=float,
        default=0.04,
        help="Minimum robust curvature-center difference required for two regions (1/m).",
    )
    parser.add_argument("--min_region_fraction", type=float, default=0.10)
    parser.add_argument("--smooth_knn", type=int, default=9)
    parser.add_argument(
        "--outward_normal_hint",
        default=None,
        help="Optional comma-separated accessible outward normal. Defaults to sibling block_info.json.",
    )
    parser.add_argument("--max_normal_angle_deg", type=float, default=40.0)
    parser.add_argument(
        "--boundary_trim",
        type=float,
        default=0.04,
        help="Exclude this boundary width from curvature fitting (m); source geometry is unchanged.",
    )
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_vector(text: str):
    values = np.asarray([float(value.strip()) for value in text.split(",")], dtype=np.float64)
    if values.shape != (3,) or np.linalg.norm(values) < 1e-8:
        raise ValueError("Normal hints must contain three non-zero comma-separated values.")
    return values / np.linalg.norm(values)


def accessible_normal_hint(path: Path, explicit_hint: str | None):
    if explicit_hint:
        return parse_vector(explicit_hint)
    info_path = path.with_name("block_info.json")
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    values = info.get("surface_outward_normal")
    if values is None and "surface_normal" in info:
        values = [-float(value) for value in info["surface_normal"]]
    if values is None:
        return None
    hint = np.asarray(values, dtype=np.float64)
    return hint / (np.linalg.norm(hint) + 1e-12)


def load_surface(path: Path, samples: int, seed: int, normal_hint, max_normal_angle_deg: float):
    import open3d as o3d

    o3d.utility.random.seed(seed)

    if path.suffix.lower() == ".obj":
        # The generated panels use quad faces. Parse and triangulate them here
        # so Open3D does not discard them as non-triangle primitives.
        vertices = []
        triangles = []
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split()
            if not fields:
                continue
            if fields[0] == "v" and len(fields) >= 4:
                vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
            elif fields[0] == "f" and len(fields) >= 4:
                face = [int(value.split("/")[0]) - 1 for value in fields[1:]]
                for offset in range(1, len(face) - 1):
                    triangles.append([face[0], face[offset], face[offset + 1]])
        if not vertices or not triangles:
            raise RuntimeError(f"OBJ contains no usable vertices/faces: {path}")
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32)),
        )
        mesh.compute_vertex_normals()
        pcd = mesh.sample_points_uniformly(number_of_points=samples, use_triangle_normal=False)
    elif path.suffix.lower() == ".ply":
        pcd = o3d.io.read_point_cloud(str(path))
        if not pcd.has_points():
            raise RuntimeError(f"Point cloud is empty: {path}")
        if len(pcd.points) > samples:
            ratio = max(0.001, samples / len(pcd.points))
            pcd = pcd.random_down_sample(ratio)
        if not pcd.has_normals():
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
            pcd.orient_normals_consistent_tangent_plane(20)
    else:
        raise ValueError("--input must be an OBJ mesh or PLY point cloud.")

    points = np.asarray(pcd.points, dtype=np.float64)
    normals = np.asarray(pcd.normals, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    if normal_hint is not None:
        minimum_dot = math.cos(math.radians(max_normal_angle_deg))
        keep = np.flatnonzero(normals @ normal_hint >= minimum_dot)
        if len(keep) < 500:
            raise RuntimeError(
                f"Accessible-normal filter retained only {len(keep)} points; "
                "check --outward_normal_hint/--max_normal_angle_deg."
            )
        pcd = pcd.select_by_index(keep.tolist())
        points = np.asarray(pcd.points, dtype=np.float64)
        normals = np.asarray(pcd.normals, dtype=np.float64)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    return pcd, points, normals


def trim_metadata_boundary(path: Path, pcd, points, boundary_trim: float):
    if boundary_trim <= 0.0:
        return pcd, points
    info_path = path.with_name("block_info.json")
    if not info_path.exists():
        return pcd, points
    info = json.loads(info_path.read_text(encoding="utf-8"))
    required = ("surface_center", "tangent_u", "tangent_v", "extent_u", "extent_v")
    if any(key not in info for key in required):
        return pcd, points
    center = np.asarray(info["surface_center"], dtype=np.float64)
    tangent_u = np.asarray(info["tangent_u"], dtype=np.float64)
    tangent_v = np.asarray(info["tangent_v"], dtype=np.float64)
    tangent_u /= np.linalg.norm(tangent_u) + 1e-12
    tangent_v /= np.linalg.norm(tangent_v) + 1e-12
    relative = points - center
    coord_u = relative @ tangent_u
    coord_v = relative @ tangent_v
    keep = np.flatnonzero(
        (np.abs(coord_u) <= 0.5 * float(info["extent_u"]) - boundary_trim)
        & (np.abs(coord_v) <= 0.5 * float(info["extent_v"]) - boundary_trim)
    )
    if len(keep) < 500:
        raise RuntimeError(f"Boundary trim retained only {len(keep)} points; reduce --boundary_trim.")
    return pcd.select_by_index(keep.tolist()), points[keep]


def tangent_frame(normal: np.ndarray):
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(ref, normal))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    tangent_0 = ref - np.dot(ref, normal) * normal
    tangent_0 /= np.linalg.norm(tangent_0) + 1e-12
    tangent_1 = np.cross(normal, tangent_0)
    tangent_1 /= np.linalg.norm(tangent_1) + 1e-12
    return tangent_0, tangent_1


def neighbor_indices(pcd, knn: int):
    import open3d as o3d

    tree = o3d.geometry.KDTreeFlann(pcd)
    result = []
    for point in pcd.points:
        _, indices, _ = tree.search_knn_vector_3d(point, knn + 1)
        result.append(np.asarray(indices[1:], dtype=np.int64))
    return result


def estimate_principal_curvatures(points, normals, neighbors):
    curvatures = np.zeros((len(points), 2), dtype=np.float64)
    residuals = np.zeros(len(points), dtype=np.float64)
    for index, adjacent in enumerate(neighbors):
        if len(adjacent) < 6:
            continue
        normal = normals[index]
        tangent_0, tangent_1 = tangent_frame(normal)
        delta_p = points[adjacent] - points[index]
        adjacent_normals = normals[adjacent].copy()
        flip = np.sum(adjacent_normals * normal, axis=1) < 0.0
        adjacent_normals[flip] *= -1.0
        delta_n = adjacent_normals - normal
        tangent_positions = np.column_stack((delta_p @ tangent_0, delta_p @ tangent_1))
        tangent_normals = np.column_stack((delta_n @ tangent_0, delta_n @ tangent_1))
        radial = np.linalg.norm(tangent_positions, axis=1)
        valid = radial > 1e-6
        if int(valid.sum()) < 6:
            continue
        design = tangent_positions[valid]
        target = tangent_normals[valid]
        operator, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        shape = -0.5 * (operator + operator.T)
        curvatures[index] = np.linalg.eigvalsh(shape)
        prediction = design @ operator
        residuals[index] = float(np.sqrt(np.mean((prediction - target) ** 2)))
    return curvatures, residuals


def median_smooth(values, neighbors, count: int):
    if count <= 1:
        return values.copy()
    result = np.empty_like(values)
    for index, adjacent in enumerate(neighbors):
        local = adjacent[: max(1, count - 1)]
        result[index] = np.median(np.concatenate(([values[index]], values[local])))
    return result


def two_cluster(values, threshold: float, min_fraction: float):
    low, high = np.percentile(values, [25.0, 75.0])
    if high - low < threshold:
        return np.zeros(len(values), dtype=np.int64), [float(np.median(values))]
    centers = np.array([low, high], dtype=np.float64)
    labels = np.zeros(len(values), dtype=np.int64)
    for _ in range(30):
        updated_labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        updated_centers = np.array(
            [np.median(values[updated_labels == group]) if np.any(updated_labels == group) else centers[group]
             for group in range(2)]
        )
        if np.array_equal(updated_labels, labels) and np.allclose(updated_centers, centers):
            break
        labels, centers = updated_labels, updated_centers
    fractions = np.array([(labels == group).mean() for group in range(2)])
    order = np.argsort(centers)
    remapped = np.zeros_like(labels)
    for new_id, old_id in enumerate(order):
        remapped[labels == old_id] = new_id
    centers = centers[order]
    if centers[1] - centers[0] < threshold or float(fractions.min()) < min_fraction:
        return np.zeros(len(values), dtype=np.int64), [float(np.median(values))]
    return remapped, [float(value) for value in centers]


def repair_spatial_labels(values, labels, centers, neighbors, threshold: float):
    """Repair curvature-fit outliers using nearby reliable region labels."""
    if len(centers) < 2:
        return labels, np.ones(len(labels), dtype=bool), None
    center_gap = centers[-1] - centers[0]
    outlier_limit = centers[-1] + max(threshold, 0.75 * center_gap)
    reliable = values <= outlier_limit
    repaired = labels.copy()
    for index in np.flatnonzero(~reliable):
        adjacent = neighbors[index]
        votes = repaired[adjacent[reliable[adjacent]]]
        if len(votes):
            repaired[index] = int(np.bincount(votes, minlength=len(centers)).argmax())

    # One conservative majority pass removes isolated one-point islands while
    # preserving a genuine region boundary.
    updated = repaired.copy()
    for index, adjacent in enumerate(neighbors):
        votes = repaired[adjacent]
        counts = np.bincount(votes, minlength=len(centers))
        winner = int(counts.argmax())
        if counts[winner] >= max(3, int(math.ceil(0.75 * len(votes)))):
            updated[index] = winner
    return updated, reliable, float(outlier_limit)


def fit_contiguous_partition(points, labels, neighbors):
    """Fit a robust separating slab for two spatially contiguous regions."""
    if int(labels.max()) + 1 != 2:
        return labels, None

    centroid_0 = np.median(points[labels == 0], axis=0)
    centroid_1 = np.median(points[labels == 1], axis=0)
    axis = centroid_1 - centroid_0
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8:
        return labels, None
    axis /= axis_norm
    projection = points @ axis

    # Curvature region 1 must lie on the high side of this oriented axis.
    if np.median(projection[labels == 1]) < np.median(projection[labels == 0]):
        axis *= -1.0
        projection *= -1.0
    candidates = np.quantile(projection, np.linspace(0.05, 0.95, 512))
    best_threshold = float(candidates[0])
    best_accuracy = -1.0
    best_labels = labels
    for threshold in candidates:
        predicted = (projection >= threshold).astype(np.int64)
        accuracy = float(np.mean(predicted == labels))
        if accuracy > best_accuracy:
            best_threshold = float(threshold)
            best_accuracy = accuracy
            best_labels = predicted

    nearest_spacing = np.median(
        [
            np.linalg.norm(points[index] - points[adjacent[0]])
            for index, adjacent in enumerate(neighbors)
            if len(adjacent)
        ]
    )
    model = {
        "type": "robust_linear_separator",
        "normal": axis.tolist(),
        "threshold": best_threshold,
        "label_agreement": best_accuracy,
        "transition_half_width": float(max(0.015, 1.5 * nearest_spacing)),
        "contiguity_cleanup_applied": bool(best_accuracy >= 0.85),
    }
    return (best_labels if best_accuracy >= 0.85 else labels), model


def region_summary(region_id, labels, points, curvature, reliable):
    mask = labels == region_id
    selected_points = points[mask]
    fit_mask = mask & reliable
    selected_curvature = curvature[fit_mask] if np.any(fit_mask) else curvature[mask]
    return {
        "region_id": int(region_id),
        "point_count": int(mask.sum()),
        "fraction": float(mask.mean()),
        "curvature_fit_point_count": int(fit_mask.sum()),
        "curvature_magnitude": {
            "p10": float(np.percentile(selected_curvature, 10.0)),
            "median": float(np.median(selected_curvature)),
            "p90": float(np.percentile(selected_curvature, 90.0)),
        },
        "centroid": selected_points.mean(axis=0).tolist(),
        "bounding_box": {
            "min": selected_points.min(axis=0).tolist(),
            "max": selected_points.max(axis=0).tolist(),
        },
    }


def transition_summary(labels, points, neighbors, partition_model):
    transition_points = []
    edge_count = 0
    for index, adjacent in enumerate(neighbors):
        crossed = adjacent[labels[adjacent] != labels[index]]
        if len(crossed) == 0:
            continue
        edge_count += len(crossed)
        transition_points.append(0.5 * (points[index] + points[crossed[0]]))
    if not transition_points:
        return []
    transition_points = np.asarray(transition_points)
    if partition_model is not None:
        normal = np.asarray(partition_model["normal"], dtype=np.float64)
        distance = np.abs(transition_points @ normal - partition_model["threshold"])
        local = distance <= partition_model["transition_half_width"]
        if int(local.sum()) >= 10:
            transition_points = transition_points[local]
    return [
        {
            "region_ids": [0, 1],
            "adjacency_edges": int(edge_count // 2),
            "centroid": transition_points.mean(axis=0).tolist(),
            "bounding_box": {
                "min": transition_points.min(axis=0).tolist(),
                "max": transition_points.max(axis=0).tolist(),
            },
            "boundary_model": partition_model,
            "physical_gap": False,
        }
    ]


def main():
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output) if args.output else input_path.with_name("curvature_partition.json")
    if args.samples < 500:
        raise ValueError("--samples must be at least 500.")
    if args.knn < 8:
        raise ValueError("--knn must be at least 8.")

    normal_hint = accessible_normal_hint(input_path, args.outward_normal_hint)
    pcd, points, normals = load_surface(
        input_path,
        args.samples,
        seed=args.seed,
        normal_hint=normal_hint,
        max_normal_angle_deg=args.max_normal_angle_deg,
    )
    pcd, points = trim_metadata_boundary(input_path, pcd, points, args.boundary_trim)
    normals = np.asarray(pcd.normals, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    neighbors = neighbor_indices(pcd, args.knn)
    principal, residual = estimate_principal_curvatures(points, normals, neighbors)
    magnitude = np.max(np.abs(principal), axis=1)
    smoothed = median_smooth(magnitude, neighbors, args.smooth_knn)
    labels, centers = two_cluster(
        smoothed,
        threshold=args.curvature_jump_threshold,
        min_fraction=args.min_region_fraction,
    )
    labels, reliable_fit, outlier_limit = repair_spatial_labels(
        smoothed,
        labels,
        centers,
        neighbors,
        threshold=args.curvature_jump_threshold,
    )
    labels, partition_model = fit_contiguous_partition(points, labels, neighbors)
    region_count = int(labels.max()) + 1
    report_values = smoothed[reliable_fit] if np.any(reliable_fit) else smoothed
    robust_low, robust_high = np.percentile(report_values, [10.0, 90.0])
    decision = "PARTITION_JUSTIFIED" if region_count > 1 else "SINGLE_REGION_OK"
    regions = [
        region_summary(region_id, labels, points, smoothed, reliable_fit)
        for region_id in range(region_count)
    ]
    transitions = (
        transition_summary(labels, points, neighbors, partition_model)
        if region_count > 1
        else []
    )
    manifest = {
        "schema_version": 1,
        "source": str(input_path),
        "geometry_preserved": True,
        "physical_mesh_split": False,
        "point_count": int(len(points)),
        "estimator": {
            "type": "local_shape_operator",
            "sampling_seed": int(args.seed),
            "knn": int(args.knn),
            "smooth_knn": int(args.smooth_knn),
            "median_normal_fit_residual": float(np.median(residual)),
            "fit_outlier_limit": outlier_limit,
            "fit_outlier_fraction": float((~reliable_fit).mean()),
            "outward_normal_hint": normal_hint.tolist() if normal_hint is not None else None,
            "max_normal_angle_deg": float(args.max_normal_angle_deg),
            "boundary_trim": float(args.boundary_trim),
        },
        "curvature_magnitude": {
            "p10": float(robust_low),
            "median": float(np.median(report_values)),
            "p90": float(robust_high),
            "robust_range": float(robust_high - robust_low),
        },
        "partition": {
            "decision": decision,
            "jump_threshold": float(args.curvature_jump_threshold),
            "region_count": region_count,
            "cluster_centers": centers,
            "spatial_separator": partition_model,
            "regions": regions,
            "transitions": transitions,
        },
    }
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[INFO] Input: {input_path}")
    print(f"[INFO] Samples: {len(points)}, knn={args.knn}")
    print(
        "[INFO] Curvature magnitude p10/median/p90="
        f"{robust_low:.4f}/{np.median(report_values):.4f}/{robust_high:.4f} 1/m"
    )
    if outlier_limit is not None:
        print(
            f"[INFO] Curvature-fit outliers: {(~reliable_fit).mean() * 100.0:.2f}% "
            f"above {outlier_limit:.4f} 1/m; labels repaired from spatial neighbors"
        )
    print(f"[INFO] Cluster centers: {'/'.join(f'{value:.4f}' for value in centers)} 1/m")
    if partition_model is not None:
        print(
            f"[INFO] Spatial separator agreement={partition_model['label_agreement'] * 100.0:.2f}% "
            f"cleanup={partition_model['contiguity_cleanup_applied']}"
        )
    for region in regions:
        stats = region["curvature_magnitude"]
        print(
            f"[REGION {region['region_id']}] fraction={region['fraction']:.3f} "
            f"curvature p10/median/p90={stats['p10']:.4f}/{stats['median']:.4f}/{stats['p90']:.4f}"
        )
    for transition in transitions:
        bbox = transition["bounding_box"]
        print(
            f"[TRANSITION] adjacency_edges={transition['adjacency_edges']} "
            f"bbox_min={'/'.join(f'{value:.4f}' for value in bbox['min'])} "
            f"bbox_max={'/'.join(f'{value:.4f}' for value in bbox['max'])}"
        )
    print(f"[DECISION] {decision}")
    print(f"[OUTPUT] {output_path}")
    if decision == "PARTITION_JUSTIFIED":
        print("[NEXT] Keep one physical mesh; use the manifest only for region-aware planning and transition metrics.")


if __name__ == "__main__":
    main()
