r"""
=============================================================================
USD 资产转换脚本：obj → usd (引擎唤醒版)
=============================================================================

必须在 Isaac Lab 环境下通过 isaaclab.bat 启动（自动设置 PYTHONPATH）。

用法：
  D:\IsaacLab\isaaclab.bat -p vision/convert_obj_to_usd.py --block <block_name>

功能：
  读取 data/blocks/<block_name>/block_local.obj
  转换为 data/blocks/<block_name>/block_local.usd
=============================================================================
"""

import argparse
import os
import sys
from pathlib import Path

# ==========================================
# 1. 命令行参数解析（此时不能导入 omni）
# ==========================================
parser = argparse.ArgumentParser(description="obj → usd 资产转换器")
parser.add_argument("--block", type=str, required=True, help="block 名称 (对应 data/blocks/<name>/)")

# 注入 Isaac Lab AppLauncher 参数
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# ==========================================
# 2. 启动无头引擎 → 解锁 omni 库
# ==========================================
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ==========================================
# 3. 引擎启动后，安全导入 Isaac Lab MeshConverter
# ==========================================
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
import isaaclab.sim as sim_utils


def convert_obj_to_usd(in_file: str, out_file: str):
    """使用 Isaac Lab MeshConverter 转换网格到 USD。"""
    print(f"[INFO] 输入:  {in_file}")
    print(f"[INFO] 输出:  {out_file}")

    out_path = Path(out_file)
    cfg = MeshConverterCfg(
        asset_path=in_file,
        usd_dir=str(out_path.parent),
        usd_file_name=out_path.name,
        force_usd_conversion=True,
        make_instanceable=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            kinematic_enabled=True,
            max_depenetration_velocity=1.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    )
    converter = MeshConverter(cfg)
    if not os.path.exists(converter.usd_path):
        raise RuntimeError(f"转换器未生成 USD: {converter.usd_path}")
    size_mb = os.path.getsize(converter.usd_path) / (1024 * 1024)
    print(f"[SUCCESS] USD 转换成功！文件大小: {size_mb:.2f} MB")
    sys.stdout.flush()


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    block_dir = PROJECT_ROOT / "data" / "blocks" / args_cli.block

    in_file = str(block_dir / "block_local.obj")
    out_file = str(block_dir / "block_local.usd")

    if not os.path.exists(in_file):
        print(f"[ERROR] 找不到输入文件: {in_file}")
        print("请先运行: python vision/process_pointcloud.py --input <mesh> --output_name <block>")
        simulation_app.close()
        return

    block_dir.mkdir(parents=True, exist_ok=True)
    convert_obj_to_usd(in_file, out_file)


if __name__ == "__main__":
    try:
        main()
    finally:
        sys.stdout.flush()
        simulation_app.close()
