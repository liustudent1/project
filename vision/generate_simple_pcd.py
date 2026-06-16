"""
=============================================================================
基准点云生成器：创建含底座 + 方块 + 圆柱的测试场景点云
=============================================================================

用法：
  python vision/generate_simple_pcd.py

输出：
  data/meshes/simple_test_part.ply — 组合场景点云 (Poisson Disk 采样, 30000 点)
=============================================================================
"""

from pathlib import Path

import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "meshes" / "simple_test_part.ply"


def create_combined_mesh():
    """创建组合场景网格：底座平板 + 方块 + 圆柱。"""
    # ---- 1. 底座平板 (宽 2m, 长 2m, 高 0.02m, 放在 z=-0.02) ----
    base = o3d.geometry.TriangleMesh.create_box(width=2.0, height=2.0, depth=0.02)
    base.translate([-1.0, -1.0, -0.02])  # 中心在原点
    base.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色

    # ---- 2. 小方块 (宽 0.4m, 长 0.3m, 高 0.1m, 放在底座上面) ----
    box = o3d.geometry.TriangleMesh.create_box(width=0.4, height=0.3, depth=0.1)
    box.translate([-0.2, -0.15, 0.0])  # 放在底座表面
    box.paint_uniform_color([0.2, 0.6, 0.2])  # 绿色

    # ---- 3. 圆柱体 (半径 0.1m, 高 0.3m, 放在方块旁边) ----
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=0.1, height=0.3, resolution=32)
    cylinder.translate([0.3, 0.0, 0.0])  # 放在方块右边
    cylinder.paint_uniform_color([0.2, 0.2, 0.8])  # 蓝色

    # ---- 4. 组合 ----
    combined = base + box + cylinder
    print(f"[INFO] 组合网格: 底座(2×2×0.02) + 方块(0.4×0.3×0.1) + 圆柱(r=0.1,h=0.3)")
    print(f"       顶点: {len(combined.vertices)}, 三角面: {len(combined.triangles)}")

    return combined


def mesh_to_pointcloud(mesh, num_points=30000):
    """Poisson Disk 采样将 mesh 转为点云。"""
    pcd = mesh.sample_points_poisson_disk(number_of_points=num_points)
    print(f"[INFO] Poisson Disk 采样 → {len(pcd.points)} 点 (请求 {num_points})")
    # 估计法向量
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
    )
    pcd.orient_normals_towards_camera_location([0, 0, 100])
    return pcd


def main():
    mesh = create_combined_mesh()
    pcd = mesh_to_pointcloud(mesh)

    # 保存
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(OUTPUT_PATH), pcd)
    print(f"[SUCCESS] 点云已保存: {OUTPUT_PATH}")

    # 可视化
    print("[INFO] 正在打开可视化窗口……")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Simple Test Part — 底座+方块+圆柱",
        point_show_normal=False,
        width=1024,
        height=768,
    )


if __name__ == "__main__":
    main()
