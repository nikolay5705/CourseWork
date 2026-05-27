"""
scripts/run_stereo.py  |  macOS M2 Pro, Python 3.11.6

Стерео-реконструкція SGM.

Приклади:
    python scripts/run_stereo.py --left left.jpg --right right.jpg
    python scripts/run_stereo.py --left l.jpg --right r.jpg \\
        --focal 718.8 --baseline 0.12 --num-disp 128 --block 7
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import open3d as o3d

from src.stereo.sgm import compute_disparity_sgm, disparity_to_pointcloud
from src.utils.io import save_point_cloud
from src.utils.visualization import show_point_cloud, save_screenshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_Q_matrix(
    width: int,
    height: int,
    focal: float,
    baseline: float,
) -> np.ndarray:
    """
    Будує спрощену Q-матрицю репроекції (без повної калібровки).

    Для точних результатів виконай stereo_calibrate() + stereo_rectify().
    Ця Q годиться для демонстрації та оцінки.
    """
    return np.array([
        [1.0, 0.0, 0.0,  -width  / 2.0],
        [0.0, 1.0, 0.0,  -height / 2.0],
        [0.0, 0.0, 0.0,   focal       ],
        [0.0, 0.0, -1.0 / baseline, 0.0],
    ], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stereo SGM Reconstruction | macOS M2 Pro",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--left",     required=True, help="Ліве зображення")
    p.add_argument("--right",    required=True, help="Праве зображення")
    p.add_argument("--focal",    type=float, default=718.8,  help="Фокусна відстань (пікселі)")
    p.add_argument("--baseline", type=float, default=0.12, help="Базис між камерами (метри)")
    p.add_argument("--num-disp", type=int,   default=128, help="Кількість рівнів диспаратності (кратне 16)")
    p.add_argument("--block",    type=int,   default=7, help="Розмір блоку SGBM (непарне 3-11)")
    p.add_argument("--max-z",    type=float, default=50.0,  help="Максимальна глибина (метри)")
    p.add_argument("--output",    default="outputs/stereo/result.ply")
    p.add_argument("--disp-img",  default="outputs/stereo/disparity.png",  help="Зберегти карту диспаратності як PNG")
    p.add_argument("--screenshot", default="outputs/stereo/screenshot.png")
    p.add_argument("--no-vis",   action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Завантаження зображень
    img_l = cv2.imread(str(args.left))
    img_r = cv2.imread(str(args.right))
    if img_l is None:
        logger.error(f"Не вдалося завантажити ліве зображення: {args.left}")
        sys.exit(1)
    if img_r is None:
        logger.error(f"Не вдалося завантажити праве зображення: {args.right}")
        sys.exit(1)

    h, w = img_l.shape[:2]
    logger.info(f"Зображення: {w}x{h}, focal={args.focal}, baseline={args.baseline} м")

    # Перетворення у сірошкальний
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    # Карта диспаратності
    disp = compute_disparity_sgm(
        gray_l, gray_r,
        num_disparities=args.num_disp,
        block_size=args.block,
    )

    # Збереження карти диспаратності як PNG (псевдоколір)
    Path(args.disp_img).parent.mkdir(parents=True, exist_ok=True)
    disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(args.disp_img), disp_color)
    logger.info(f"Карта диспаратності: {args.disp_img}")

    # Репроекція у 3D
    Q = build_Q_matrix(w, h, args.focal, args.baseline)
    pcd = disparity_to_pointcloud(
        disp, Q,
        img_color=img_l,
        max_z=args.max_z,
    )

    if len(pcd.points) == 0:
        logger.error(
            "Порожня хмара точок!\n"
            "Поради:\n"
            "  - Перевір що зображення ректифіковані (паралельні епіполярні лінії)\n"
            "  - Зменш --num-disp або збільш --max-z\n"
            "  - Перевір значення --baseline та --focal"
        )
        sys.exit(1)

    logger.info(f"Хмара: {len(pcd.points)} точок")

    save_point_cloud(pcd, args.output)
    save_screenshot(pcd, args.screenshot)

    print(f"\nГотово!")
    print(f"  PLY:             {args.output}")
    print(f"  Диспаратність:   {args.disp_img}")
    print(f"  Скриншот:        {args.screenshot}")
    print(f"  Точок:           {len(pcd.points)}")

    if not args.no_vis:
        show_point_cloud(pcd, title="Stereo SGM Result")


if __name__ == "__main__":
    main()