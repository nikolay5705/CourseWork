"""
scripts/run_nerf_tsdf.py  |  macOS M2 Pro, Python 3.11.6

TSDF-реконструкція та демонстрація Tiny NeRF.

Приклади:
    # Демо (без реальних даних):
    python scripts/run_nerf_tsdf.py --mode demo

    # Тільки NeRF демо:
    python scripts/run_nerf_tsdf.py --mode nerf

    # TSDF з реальними RGB-D (Intel RealSense):
    python scripts/run_nerf_tsdf.py --mode tsdf \\
        --color data/raw/images/color/ \\
        --depth data/raw/images/depth/ \\
        --poses data/raw/images/poses.txt \\
        --fx 383.4 --fy 383.4 --cx 319.6 --cy 242.8 \\
        --width 640 --height 480
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import open3d as o3d

from src.fusion.tsdf import TSDFReconstruction, create_intrinsic
from src.nerf.tiny_nerf import TinyNeRF
from src.utils.io import load_image_paths, save_point_cloud, load_poses_from_txt
from src.utils.visualization import show_point_cloud, save_screenshot, save_mesh_screenshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_nerf_demo() -> None:
    """Демонстрація принципів Tiny NeRF (без навчання)."""
    print("\n=== Tiny NeRF демонстрація (NumPy, без GPU) ===\n")

    nerf = TinyNeRF(n_samples=32, pos_enc_L=6, dir_enc_L=2)
    weights = nerf.init_weights(hidden=64)

    print(f"Розмірності вхідних векторів:")
    print(f"  Позиція (encoded): {nerf.d_pos}")
    print(f"  Напрямок (encoded): {nerf.d_dir}")

    # Синтетичні промені
    np.random.seed(42)
    N_rays = 16
    rays_o = np.zeros((N_rays, 3), dtype=np.float32)
    rays_d = np.random.randn(N_rays, 3).astype(np.float32)
    rays_d /= np.linalg.norm(rays_d, axis=-1, keepdims=True)

    # Вибірка
    pts, z_vals = nerf.sample_along_ray(rays_o, rays_d, stratified=True)
    print(f"\nВибірка: {N_rays} променів × {nerf.n_samples} точок = {pts.shape}")

    # Прямий прохід MLP
    pts_flat  = pts.reshape(-1, 3)
    dirs_flat = np.repeat(rays_d, nerf.n_samples, axis=0)
    rgb_sigma = nerf.forward(pts_flat, dirs_flat, weights)
    rgb_sigma = rgb_sigma.reshape(N_rays, nerf.n_samples, 4)

    # Volume rendering
    rgb_map, depth_map, acc_map = nerf.volume_render(rgb_sigma, z_vals, rays_d)

    print(f"Volume rendering:")
    print(f"  RGB map: {rgb_map.shape}, range [{rgb_map.min():.3f}, {rgb_map.max():.3f}]")
    print(f"  Depth:   [{depth_map.min():.2f}, {depth_map.max():.2f}] (near={nerf.near}, far={nerf.far})")
    print(f"  Acc:     [{acc_map.min():.3f}, {acc_map.max():.3f}]")
    print("\nTiny NeRF демо завершено (ненавчена мережа, числа умовні).")
    print("\nДля реального NeRF з M2 MPS-прискоренням:")
    print("  pip install torch==2.2.2  # підтримує Apple Metal (MPS)")
    print("  pip install nerfstudio")
    print("  ns-train nerfacto --data data/raw/images/")


def run_tsdf_demo() -> o3d.geometry.PointCloud:
    """Демонстрація TSDF з синтетичним циліндром."""
    print("\n=== TSDF демонстрація – синтетичний циліндр (Open3D 0.18.0) ===\n")
    import cv2

    H, W = 480, 640
    fx, fy, cx, cy = 525.0, 525.0, 319.5, 239.5
    intrinsic = create_intrinsic(fx, fy, cx, cy, W, H)
    tsdf = TSDFReconstruction(voxel_size=0.005)

    n_frames = 20
    np.random.seed(0)

    for i in range(n_frames):
        angle = i * (2 * np.pi / n_frames)

        # Колірне зображення
        color = np.zeros((H, W, 3), dtype=np.uint8)
        color[:, :] = [15, 15, 25]  # темний фон

        # Циліндр у центрі зображення
        cyl_cx, cyl_cy = W // 2, H // 2
        cyl_r = 100 # радіус у пікселях
        cyl_h = 220 # висота у пікселях
        cyl_top    = cyl_cy - cyl_h // 2
        cyl_bottom = cyl_cy + cyl_h // 2

        # Бічна поверхня
        color[cyl_top:cyl_bottom, cyl_cx - cyl_r:cyl_cx + cyl_r] = [40, 130, 200]

        # Верхній та нижній еліпси
        cv2.ellipse(color, (cyl_cx, cyl_top),(cyl_r, 28), 0, 0, 360, (60, 160, 220), -1)
        cv2.ellipse(color, (cyl_cx, cyl_bottom), (cyl_r, 28), 0, 180, 360, [25, 90, 150], -1)

        # Карта глибини – циліндр на 0.8 м, фон на 2.0 м
        depth = np.full((H, W), 2000, dtype=np.uint16)

        # Бічна поверхня циліндра – параболічний профіль глибини
        for u in range(cyl_cx - cyl_r, cyl_cx + cyl_r):
            du = (u - cyl_cx) / cyl_r  # [-1, 1]
            z_offset = int(80 * du * du) # параболічна поверхня
            depth[cyl_top:cyl_bottom, u] = 800 + z_offset

        # Верхня кришка
        for v in range(cyl_top - 28, cyl_top + 28):
            for u in range(cyl_cx - cyl_r, cyl_cx + cyl_r):
                du = (u - cyl_cx) / cyl_r
                dv = (v - cyl_top) / 28.0
                if du*du + dv*dv <= 1.0:
                    depth[v, u] = 785

        # Поза камери – обхід навколо циліндра по колу радіусом 0.4 м
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.4 * np.sin(angle)
        pose[2, 3] = 0.4 * (np.cos(angle) - 1.0)

        tsdf.integrate_frame(color, depth, intrinsic, pose,depth_scale=1000.0, depth_max=3.0)
        print(f"  Інтегровано кадр {i+1}/{n_frames} (кут={np.degrees(angle):.0f}°)")

    pcd = tsdf.extract_point_cloud()
    print(f"\nTSDF циліндр: {len(pcd.points)} точок")

    save_point_cloud(pcd, "outputs/nerf_tsdf/demo_cloud.ply")
    save_screenshot(pcd, "outputs/nerf_tsdf/demo_screenshot.png")
    print("  Збережено: outputs/nerf_tsdf/demo_cloud.ply")
    print("  Скриншот:  outputs/nerf_tsdf/demo_screenshot.png")
    return pcd

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TSDF / NeRF | macOS M2 Pro",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["tsdf", "nerf", "demo"], default="demo", help="demo = TSDF+NeRF на синтетиці | tsdf = реальні RGB-D | nerf = тільки NeRF демо")
    p.add_argument("--color",  default="data/raw/images/color/")
    p.add_argument("--depth",  default="data/raw/images/depth/")
    p.add_argument("--poses",  default="data/raw/images/poses.txt",  help="Файл поз: кожен рядок = 16 float (матриця 4x4)")
    p.add_argument("--fx",     type=float, default=383.4)
    p.add_argument("--fy",     type=float, default=383.4)
    p.add_argument("--cx",     type=float, default=319.6)
    p.add_argument("--cy",     type=float, default=242.8)
    p.add_argument("--width",  type=int,   default=640)
    p.add_argument("--height", type=int,   default=480)
    p.add_argument("--voxel",  type=float, default=0.005,  help="Розмір вокселя TSDF (метри)")
    p.add_argument("--depth-scale", type=float, default=1000.0, help="Масштаб глибини (1000 для uint16 мм)")
    p.add_argument("--depth-max",   type=float, default=3.0, help="Максимальна глибина інтеграції (метри)")
    p.add_argument("--output-mesh", default="outputs/nerf_tsdf/mesh.ply")
    p.add_argument("--output-pcd",  default="outputs/nerf_tsdf/cloud.ply")
    p.add_argument("--no-vis",  action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "nerf":
        run_nerf_demo()
        return

    if args.mode == "demo":
        run_nerf_demo()
        pcd = run_tsdf_demo()
        if not args.no_vis:
            show_point_cloud(pcd, title="TSDF Demo")
        return

    # --- Реальний TSDF ---
    color_paths = load_image_paths(args.color, exts=("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"))
    depth_paths = load_image_paths(args.depth, exts=("*.png", "*.PNG"))

    if not color_paths:
        logger.error(f"Не знайдено RGB зображень у {args.color}")
        sys.exit(1)
    if not depth_paths:
        logger.error(f"Не знайдено Depth зображень у {args.depth}")
        sys.exit(1)

    # Завантаження поз
    poses_path = Path(args.poses)
    if not poses_path.exists():
        logger.error(f"Файл поз не знайдено: {args.poses}")
        logger.error(
            "Формат poses.txt: кожен рядок = 16 float через пробіл (матриця 4x4 по рядках).\n"
            "Приклад рядка: 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0"
        )
        sys.exit(1)

    poses = load_poses_from_txt(str(poses_path))
    logger.info(f"Завантажено {len(poses)} поз")

    intrinsic = create_intrinsic(
        args.fx, args.fy, args.cx, args.cy, args.width, args.height
    )

    tsdf = TSDFReconstruction(voxel_size=args.voxel)
    mesh = tsdf.process_sequence(
        color_paths, depth_paths, intrinsic, poses,
        output_mesh=args.output_mesh,
        output_pcd=args.output_pcd,
        depth_scale=args.depth_scale,
        depth_max=args.depth_max,
    )

    save_mesh_screenshot(mesh, "outputs/nerf_tsdf/mesh_screenshot.png")

    print(f"\nГотово!")
    print(f"  Mesh:     {args.output_mesh}")
    print(f"  Cloud:    {args.output_pcd}")
    print(f"  Вершин:   {len(mesh.vertices)}")

    if not args.no_vis and len(mesh.vertices) > 0:
        o3d.visualization.draw_geometries([mesh], window_name="TSDF Result")


if __name__ == "__main__":
    main()