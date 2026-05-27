"""
scripts/run_sfm.py  |  macOS M2 Pro, Python 3.11.6

SfM-реконструкція з набору фотографій.

Приклади:
    # З конфіг-файлом:
    python scripts/run_sfm.py --config configs/sfm.yaml

    # З параметрами напряму:
    python scripts/run_sfm.py --images data/raw/images/ \\
        --fx 1440 --fy 1440 --cx 960 --cy 540

    # Без відкриття вікна (для SSH або автоматизації):
    python scripts/run_sfm.py --images data/raw/images/ --no-vis
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

# Додаємо корінь проекту до sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import open3d as o3d
from src.sfm import run_incremental_sfm, load_camera_matrix
from src.utils.io import load_config, load_image_paths, save_point_cloud
from src.utils.visualization import show_point_cloud, save_screenshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SfM 3D Reconstruction | macOS M2 Pro",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--images",   default="data/raw/images/",  help="Директорія із зображеннями JPG/PNG")
    p.add_argument("--config",   default=None,  help="Шлях до configs/sfm.yaml")
    p.add_argument("--fx",       type=float, default=718.8)
    p.add_argument("--fy",       type=float, default=718.8)
    p.add_argument("--cx",       type=float, default=607.1)
    p.add_argument("--cy",       type=float, default=185.2)
    p.add_argument("--detector", choices=["SIFT", "ORB"], default="SIFT")
    p.add_argument("--output",   default="outputs/sfm/result.ply")
    p.add_argument("--screenshot", default="outputs/sfm/screenshot.png")
    p.add_argument("--no-vis",   action="store_true",
                   help="Не відкривати інтерактивне вікно")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Завантаження конфігурації (перевизначає аргументи)
    fx, fy, cx, cy = args.fx, args.fy, args.cx, args.cy
    detector = args.detector

    if args.config:
        cfg = load_config(args.config)
        cam = cfg.get("camera", {})
        fx = float(cam.get("fx", fx))
        fy = float(cam.get("fy", fy))
        cx = float(cam.get("cx", cx))
        cy = float(cam.get("cy", cy))
        detector = cfg.get("detector", detector)
        args.output     = cfg.get("output", args.output)
        args.screenshot = cfg.get("screenshot", args.screenshot)
        logger.info(f"Конфігурація завантажена: {args.config}")

    K = load_camera_matrix(fx, fy, cx, cy)
    logger.info(f"Матриця K: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    # Пошук зображень
    paths = load_image_paths(args.images)
    if len(paths) < 2:
        logger.error(
            f"Знайдено {len(paths)} зображень у '{args.images}'.\n"
            "Потрібно мінімум 2. Перевір шлях та формат файлів (JPG/PNG)."
        )
        sys.exit(1)

    logger.info(f"Буде оброблено: {len(paths)} зображень")

    # SfM
    try:
        pcd = run_incremental_sfm(paths, K, detector=detector)
    except (ValueError, RuntimeError) as e:
        logger.error(f"SfM помилка: {e}")
        sys.exit(1)

    if len(pcd.points) == 0:
        logger.error("SfM повернув порожню хмару точок.")
        sys.exit(1)

    logger.info(f"Результат: {len(pcd.points)} точок")

    # Збереження
    save_point_cloud(pcd, args.output)
    ok = save_screenshot(pcd, args.screenshot)
    if ok:
        logger.info(f"Скриншот: {args.screenshot}")

    print(f"\nГотово!")
    print(f"  PLY:       {args.output}")
    print(f"  Скриншот:  {args.screenshot}")
    print(f"  Точок:     {len(pcd.points)}")

    if not args.no_vis:
        show_point_cloud(pcd, title="SfM Result")


if __name__ == "__main__":
    main()