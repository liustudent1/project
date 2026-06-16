import open3d as o3d
import numpy as np
import os

# 自动获取当前脚本所在的目录（即 vision 文件夹的绝对路径）
current_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接出保存文件的绝对路径
save_path = os.path.join(current_dir, "dummy_part.ply")

print("正在生成虚拟零件点云...")
# 1. 生成一个 1米 x 0.5米 x 0.05米 的平板网格
mesh = o3d.geometry.TriangleMesh.create_box(width=1.0, height=0.5, depth=0.05)

# 2. 在网格表面均匀撒 10000 个点，把它变成点云
pcd = mesh.sample_points_poisson_disk(number_of_points=10000)

# 3. 给点云加入一点高斯噪声，模拟真实的激光雷达扫描误差
points = np.asarray(pcd.points)
noise = np.random.normal(0, 0.002, size=points.shape) # 2毫米的随机误差
pcd.points = o3d.utility.Vector3dVector(points + noise)

# 4. 把底面（Z=0的面）的点染成红色，模拟我们需要剔除的非喷涂面
colors = np.zeros_like(points)
colors[points[:, 2] < 0.01] = [1, 0, 0] # Z接近0的点染红
pcd.colors = o3d.utility.Vector3dVector(colors)

# 5. 保存到 vision 文件夹下
o3d.io.write_point_cloud(save_path, pcd)
print(f"成功生成测试文件: {save_path}")

# 弹窗看一下你生成的假零件
o3d.visualization.draw_geometries([pcd])