"""
=============================================================================
前端感知模块：离线点云分层切块预处理 (Open3D)
=============================================================================

架构：RANSAC 底座剥离 → Region Growing 特征分块 → 逐个输出 sub-block

功能：
  1. 读取 .ply / .obj 点云文件
  2. 统计滤波 + 体素下采样
  3. RANSAC 拟合最大平面（底座）并剔除
  4. Region Growing 分割工件为多个子区域 (flat / curve)
  5. 逐个子区域提取 → block_X.obj + block_X_info.json
  6. 输出 global_meta.json 总控清单

用法：
  python vision/process_pointcloud.py --input data/meshes/part.obj --voxel 0.005

输出：data/blocks/<part_name>/
  ├── global_meta.json          # 总控清单 (block 列表 + 全局参数)
  ├── sub_00_flat/
  │   ├── block_local.obj
  │   ├── block_info.json
  │   └── block_local.usd       (需单独运行 convert_obj_to_usd)
  ├── sub_01_curve/
  │   └── ...
  └── ...
=============================================================================
"""

import argparse
import json
import os
import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "blocks"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from envs.surface_metadata import tangent_frame_from_normal


def parse_args():
    parser = argparse.ArgumentParser(description="离线点云分层切块预处理")
    parser.add_argument("--input", type=str, required=True, help="输入 .ply 或 .obj 文件路径")
    parser.add_argument("--voxel", type=float, default=0.005, help="体素下采样尺寸 (m)")
    parser.add_argument("--nb_neighbors", type=int, default=20, help="统计滤波邻域点数")
    parser.add_argument("--std_ratio", type=float, default=2.0, help="统计滤波标准差倍数")
    parser.add_argument("--output_name", type=str, default=None, help="输出目录名，默认使用输入文件名")
    # Region Growing 参数
    parser.add_argument("--rg_normals_radius", type=float, default=0.02, help="法向量估计搜索半径 (m)")
    parser.add_argument("--rg_min_cluster", type=int, default=100, help="最小聚类点数")
    parser.add_argument("--rg_max_cluster", type=int, default=1000000, help="最大聚类点数")
    parser.add_argument("--rg_angle_threshold", type=float, default=15.0, help="法向量角度阈值 (度)")
    parser.add_argument("--rg_curvature_threshold", type=float, default=0.05, help="曲率阈值 (区分平面/曲面)")
    return parser.parse_args()


def load_pointcloud(path: str):
    import open3d as o3d
    ext = Path(path).suffix.lower()
    if ext == ".ply":
        pcd = o3d.io.read_point_cloud(path)
    elif ext == ".obj":
        mesh = o3d.io.read_triangle_mesh(path)
        pcd = mesh.sample_points_uniformly(number_of_points=50000)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")
    if not pcd.has_points():
        raise RuntimeError(f"点云为空: {path}")
    print(f"[INFO] 加载点云: {path} ({len(pcd.points)} 点)")
    return pcd


def preprocess(pcd, voxel_size, nb_neighbors, std_ratio):
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    print(f"[INFO] 统计滤波 → {len(pcd.points)} 点")
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"[INFO] 体素下采样 (voxel={voxel_size}m) → {len(pcd.points)} 点")
    return pcd


def ransac_remove_base(pcd, distance_threshold=0.01):
    if len(pcd.points) < 6:
        return pcd
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold, ransac_n=3, num_iterations=1000
    )
    outlier_pcd = pcd.select_by_index(inliers, invert=True)
    a, b, c, d = plane_model
    print(f"[INFO] RANSAC 底座平面: {a:.3f}x + {b:.3f}y + {c:.3f}z + {d:.3f} = 0")
    print(f"[INFO] 底座内点: {len(inliers)} (已剔除) | 工件外点: {len(outlier_pcd.points)} (保留)")
    return outlier_pcd


def estimate_normals(pcd, radius=0.02):
    import open3d as o3d
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    pcd.orient_normals_towards_camera_location([0, 0, 100])
    return pcd


def region_growing_segmentation(pcd, args):
    """Region Growing 分割：按法向量 + 曲率将工件拆分为多个子区域。

    Returns:
        segments: list of (indices, curvature_score, label)
    """
    import open3d as o3d

    n_pts = len(pcd.points)
    print(f"[INFO] Region Growing 分割 ({n_pts} 点)...")

    # 计算法向量和曲率
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.rg_normals_radius, max_nn=30
        )
    )
    # 曲率估计 (用小 PCA 特征值比)
    if not hasattr(pcd, 'curvatures'):
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20)
        )

    # 使用 Clustering + 法向量聚类 作为简化版 Region Growing
    # (Open3D 的 region_growing 需要三角网格，我们做基于点云的近似)
    labels = np.array(pcd.cluster_dbscan(
        eps=args.voxel * 3, min_points=args.rg_min_cluster, print_progress=False
    ))
    unique_labels = sorted(set(labels) - {-1})
    print(f"[INFO] DBSCAN 初始聚类: {len(unique_labels)} 个簇")

    # 对每个簇计算平均法向量方差 → 分类为 flat / curve
    normals = np.asarray(pcd.normals)
    segments = []
    for lbl in unique_labels:
        mask = labels == lbl
        idx = np.where(mask)[0]
        if len(idx) < args.rg_min_cluster:
            continue
        cluster_normals = normals[idx]
        # 法向量方差 (0 = 完全平坦, 1 = 极度弯曲)
        normal_variance = np.var(cluster_normals, axis=0).mean()
        seg_type = "flat" if normal_variance < args.rg_curvature_threshold else "curve"
        segments.append((idx, normal_variance, seg_type))
        print(f"  簇 {lbl}: {len(idx)} 点 | normal_var={normal_variance:.4f} | {seg_type}")

    if not segments:
        print("[WARN] Region Growing 未找到簇，整块作为单一 flat 区域输出。")
        segments.append((np.arange(n_pts), 0.0, "flat"))

    return segments


def extract_subblock(pcd, indices, sub_name, output_parent, global_info):
    """提取单个子区域为独立 .obj + .json。"""
    import open3d as o3d

    sub_pcd = pcd.select_by_index(indices)
    points = np.asarray(sub_pcd.points)
    normals = np.asarray(sub_pcd.normals) if sub_pcd.has_normals() else np.zeros_like(points)

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    center = (bbox_min + bbox_max) / 2.0
    size = bbox_max - bbox_min

    sub_dir = output_parent / sub_name
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 平移至原点
    transform = np.eye(4)
    transform[:3, 3] = -center
    pcd_local = o3d.geometry.PointCloud()
    pcd_local.points = o3d.utility.Vector3dVector(points - center)
    if normals.shape[0] == len(points):
        pcd_local.normals = o3d.utility.Vector3dVector(normals)

    # Poisson 重建
    try:
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_local, depth=8, width=0, scale=1.1, linear_fit=False
        )
        local_aabb = pcd_local.get_axis_aligned_bounding_box()
        local_aabb = local_aabb.scale(1.2, local_aabb.get_center())
        mesh = mesh.crop(local_aabb)
    except Exception:
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd_local, o3d.utility.DoubleVector([0.005, 0.01, 0.02])
        )

    obj_path = sub_dir / "block_local.obj"
    o3d.io.write_triangle_mesh(str(obj_path), mesh)

    # 平均几何外法向由点云估计得到；喷涂方向与几何外法向相反。
    outward_normal = normals.mean(axis=0) if len(normals) > 0 else np.array([0, -1, 0])
    outward_normal = outward_normal / (np.linalg.norm(outward_normal) + 1e-8)
    spray_direction = -outward_normal
    tangent_u, tangent_v = tangent_frame_from_normal(spray_direction.tolist())
    tangent_u_np = np.asarray(tangent_u, dtype=np.float64)
    tangent_v_np = np.asarray(tangent_v, dtype=np.float64)
    extent_u = float(np.sum(np.abs(tangent_u_np) * size))
    extent_v = float(np.sum(np.abs(tangent_v_np) * size))
    bbox_center_local = ((bbox_min - center) + (bbox_max - center)) / 2.0
    half_extent_n = 0.5 * float(np.sum(np.abs(spray_direction) * size))
    surface_center = bbox_center_local - spray_direction * half_extent_n

    info = {
        "schema_version": 2,
        "sub_name": sub_name,
        "original_center": center.tolist(),
        "transform_matrix": transform.tolist(),
        "surface_mode": "plane",
        "surface_center": surface_center.tolist(),
        "surface_outward_normal": outward_normal.tolist(),
        "surface_normal_source": "mean_open3d_point_normals",
        "surface_normal_semantics": "desired spray direction in block-local coordinates; opposite of surface_outward_normal",
        "bounding_box": {
            "min": (points.min(axis=0) - center).tolist(),
            "max": (points.max(axis=0) - center).tolist(),
            "center": bbox_center_local.tolist(),
            "size": size.tolist(),
        },
        "surface_normal": spray_direction.tolist(),
        "tangent_u": tangent_u,
        "tangent_v": tangent_v,
        "extent_u": extent_u,
        "extent_v": extent_v,
        "coordinate_frame": {
            "local_origin": "block_local mesh is centered at bounding_box.center",
            "surface_normal": "desired spray direction in block-local coordinates",
            "tangent_u": "first paint-grid tangent axis",
            "tangent_v": "second paint-grid tangent axis",
        },
        "paint_model": {
            "type": "plane_gaussian_footprint",
            "supports_future_point_cells": True,
        },
        "num_points": len(points),
    }

    with open(sub_dir / "block_info.json", "w") as f:
        json.dump(info, f, indent=2)

    return info, size, center


def main():
    args = parse_args()

    input_path = args.input
    if not os.path.isabs(input_path):
        input_path = str(PROJECT_ROOT / input_path)

    # 1. 加载 + 预处理
    pcd = load_pointcloud(input_path)
    pcd = preprocess(pcd, args.voxel, args.nb_neighbors, args.std_ratio)

    # 2. RANSAC 底座剥离
    pcd = ransac_remove_base(pcd)
    if len(pcd.points) == 0:
        raise RuntimeError("底座剥离后点云为空。")

    # 3. 法向量全局统一
    pcd = estimate_normals(pcd)

    # 4. Region Growing 分块
    segments = region_growing_segmentation(pcd, args)

    # 5. 输出
    part_name = args.output_name or Path(input_path).stem
    output_parent = DATA_DIR / part_name
    output_parent.mkdir(parents=True, exist_ok=True)

    global_blocks = []
    for seg_i, (indices, variance, seg_type) in enumerate(segments):
        sub_name = f"sub_{seg_i:02d}_{seg_type}"
        info, size, center = extract_subblock(pcd, indices, sub_name, output_parent, {})
        global_blocks.append({
            "sub_dir": sub_name,
            "type": seg_type,
            "normal_variance": float(variance),
            "bounding_box_size": size.tolist(),
            "original_center": center.tolist(),
            "surface_normal": info["surface_normal"],
            "surface_center": info["surface_center"],
            "tangent_u": info["tangent_u"],
            "tangent_v": info["tangent_v"],
            "extent_u": info["extent_u"],
            "extent_v": info["extent_v"],
            "surface_mode": info["surface_mode"],
            "num_points": info["num_points"],
        })
        print(f"  ✅ {sub_name}: {size[0]:.3f}×{size[1]:.3f}×{size[2]:.3f} | {seg_type}")

    # 6. global_meta.json
    global_meta = {
        "schema_version": 2,
        "part_name": part_name,
        "num_sub_blocks": len(global_blocks),
        "surface_fields": ["surface_center", "surface_normal", "tangent_u", "tangent_v", "extent_u", "extent_v"],
        "sub_blocks": global_blocks,
    }
    meta_path = output_parent / "global_meta.json"
    with open(meta_path, "w") as f:
        json.dump(global_meta, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 分层切块完成！共 {len(global_blocks)} 个子模块")
    print(f"   输出目录: {output_parent}")
    print(f"   总控清单: {meta_path}")
    print()
    print("⚠️ 下一步：对每个 sub_block 运行 USD 转换")
    print(f"   D:\\IsaacLab\\isaaclab.bat -p vision/convert_obj_to_usd.py --block {part_name}/sub_00_flat")
    print(f"   D:\\IsaacLab\\isaaclab.bat -p vision/convert_obj_to_usd.py --block {part_name}/sub_01_curve")
    print("   ...")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
