import open3d as o3d
import numpy as np
import argparse

def main():
    parser = argparse.ArgumentParser(description="将工业网格转换为带底座的测试点云")
    parser.add_argument("--input", type=str, required=True, help="下载的 .obj 或 .stl 文件路径")
    parser.add_argument("--output", type=str, default="data/meshes/test_industrial_part.ply", help="输出的 .ply 点云路径")
    args = parser.parse_args()

    # 1. 读取下载的工业网格模型
    print(f"[INFO] 正在读取模型: {args.input}")
    mesh = o3d.io.read_triangle_mesh(args.input)
    mesh.compute_vertex_normals()

    # 2. 核心：在网格表面均匀撒点（泊松圆盘采样）
    print("[INFO] 正在将网格转化为点云 (均匀撒点中, 请稍候)...")
    pcd = mesh.sample_points_poisson_disk(number_of_points=50000)

    # 3. 模拟真实车间：强行加一个“大平板底座”测试 RANSAC
    print("[INFO] 正在生成虚拟工作台底座...")
    # 获取工件的边界框，算出它的最底面位置
    aabb = pcd.get_axis_aligned_bounding_box()
    min_bound = aabb.get_min_bound()
    
    # 捏一块 2米x2米 的大平板
    base_mesh = o3d.geometry.TriangleMesh.create_box(width=2.0, height=2.0, depth=0.01)
    # 把平板移动到工件的正下方托住它
    base_mesh.translate((min_bound[0] - 1.0, min_bound[1] - 1.0, min_bound[2] - 0.01)) 
    base_pcd = base_mesh.sample_points_poisson_disk(number_of_points=20000)

    # 把工件和假底座拼在一起
    combined_pcd = pcd + base_pcd

    # 4. 保存为算法需要的 .ply 点云文件
    o3d.io.write_point_cloud(args.output, combined_pcd)
    print(f"✅ 带有虚拟底座的工业点云已生成: {args.output}")

    # 可视化看一下咱们造的测试数据
    o3d.visualization.draw_geometries([combined_pcd], window_name="模拟真实车间扫描点云")

if __name__ == "__main__":
    main()