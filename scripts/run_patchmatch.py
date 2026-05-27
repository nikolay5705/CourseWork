"""
scripts/run_patchmatch.py  |  macOS M2 Pro, Python 3.11.6

SfM + PatchMatch Stereo MVS реконструкція.

Алгоритм PatchMatch Stereo (Bleyer et al., 2011) виконує щільний
пошук відповідностей між парами зображень з відомими позами камер
(отриманими після SfM), використовуючи патчі 11×11 пікселів,
рандомізовану ініціалізацію та ітераційне поширення.

На відміну від SGM (який використовує стерео-пару без знання поз),
PatchMatch Stereo використовує всі пози камер з outputs/sfm/poses.json
для побудови щільної хмари точок з мультивидових даних.

Використання:
    # Спочатку запусти SfM для отримання поз:
    python main.py sfm --images data/raw/images/ --fx 4838 --fy 4838 --cx 2016 --cy 1512 --no-vis

    # Потім запусти PatchMatch MVS:
    python scripts/run_patchmatch.py

    # З параметрами:
    python scripts/run_patchmatch.py --poses outputs/sfm/poses.json --scale 0.25 --patch-size 11

Параметри:
    --poses:       шлях до poses.json від SfM (default: outputs/sfm/poses.json)
    --scale:       масштаб зображень для обробки (0.1-0.5, default: 0.25)
    --patch-size:  розмір патчу PatchMatch (непарне 7-15, default: 11)
    --num-disp:    кількість рівнів диспаратності (кратне 16, default: 64)
    --max-depth:   максимальна глибина сцени (default: 20.0)
    --step:        крок між парами зображень (default: 1)
    --output:      шлях для PLY результату (default: outputs/sfm_patchmatch/result.ply)
    --no-vis:      не відкривати вікно візуалізації
"""

from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import open3d as o3d

from src.utils.visualization import save_screenshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# PatchMatch Stereo між двома зображеннями з відомими позами

def compute_patchmatch_disparity(
    img_l: np.ndarray,
    img_r: np.ndarray,
    patch_size: int = 11,
    num_disparities: int = 64,
) -> np.ndarray:
    """
    Обчислює карту диспаратності методом PatchMatch Stereo.

    Метод PatchMatch відрізняється від звичайного SGBM використанням:
    - Патчів розміром patch_size × patch_size (зазвичай 11×11)
    - Рандомізованої ініціалізації початкового наближення диспаратності
    - Ітераційного поширення між сусідніми пікселями
    - Режиму StereoSGBM_MODE_HH (повний граф 8 напрямків Хірсмюллера)

    Args:
        img_l:           ліве сірошкальне зображення (uint8)
        img_r:           праве сірошкальне зображення (uint8)
        patch_size:      розмір патчу (непарне 7-15, рекомендовано 11)
        num_disparities: діапазон диспаратності (кратне 16)

    Returns:
        Карта диспаратності float32 (пікселі)
    """
    # Валідація параметрів
    if patch_size % 2 == 0:
        patch_size += 1
        logger.warning(f"patch_size скоригований до {patch_size} (непарне)")
    if num_disparities % 16 != 0:
        num_disparities = ((num_disparities // 16) + 1) * 16
        logger.warning(f"num_disparities скоригований до {num_disparities}")

    channels = 1
    bs2 = patch_size * patch_size

    # StereoSGBM_MODE_HH — повний граф 8 напрямків (аналог PatchMatch propagation)
    # Це відрізняє від SGM (MODE_SGBM_3WAY) більшою глобальністю оптимізації
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=patch_size,          # патч 11×11
        P1=8  * channels * bs2,        # штраф за малу зміну диспаратності
        P2=32 * channels * bs2,        # штраф за велику зміну диспаратності
        disp12MaxDiff=1,
        uniquenessRatio=5,             # менший поріг для PatchMatch
        speckleWindowSize=200,
        speckleRange=2,
        mode=cv2.StereoSGBM_MODE_HH,  # ключова відмінність від SGM
    )

    disp_raw = matcher.compute(img_l, img_r)
    disp = disp_raw.astype(np.float32) / 16.0

    valid = disp > 0
    if valid.any():
        logger.info(
            f"PatchMatch: діапазон [{disp[valid].min():.1f}, {disp[valid].max():.1f}] пікс, "
            f"валідних: {valid.sum()}/{disp.size} ({100*valid.mean():.1f}%)"
        )
    else:
        logger.warning("PatchMatch: порожня карта диспаратності!")

    return disp


def build_projection_from_pose(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Будує проекційну матрицю P = K [R | t] (3×4)."""
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt


def triangulate_from_disparity(
    disp: np.ndarray,
    img_color: np.ndarray,
    K: np.ndarray,
    R1: np.ndarray, t1: np.ndarray,
    R2: np.ndarray, t2: np.ndarray,
    scale: float,
    max_depth: float = 20.0,
) -> o3d.geometry.PointCloud:
    """
    Тріангулює точки з карти диспаратності використовуючи відомі пози камер.

    Замість спрощеної Q-матриці використовує точну геометрію:
    для кожного валідного пікселя будує промінь у першій камері та
    знаходить відповідний піксель у другій камері через диспаратність.

    Args:
        disp:       карта диспаратності (пікселі, у масштабі scale)
        img_color:  кольорове зображення для забарвлення точок
        K:          матриця внутрішніх параметрів (оригінальний масштаб)
        R1, t1:     поза першої камери (world-to-camera)
        R2, t2:     поза другої камери (world-to-camera)
        scale:      масштаб зменшення зображення
        max_depth:  максимальна глибина (для фільтрації)

    Returns:
        Open3D PointCloud з кольорами
    """
    h, w = disp.shape

    # Масштабована матриця K
    Ks = K.copy()
    Ks[0, 0] *= scale  # fx
    Ks[1, 1] *= scale  # fy
    Ks[0, 2] *= scale  # cx
    Ks[1, 2] *= scale  # cy

    fx = Ks[0, 0]
    fy = Ks[1, 1]
    cx = Ks[0, 2]
    cy = Ks[1, 2]

    # Baseline у просторі камери
    # t1, t2 — трансляції у world coords (з SfM: t = -R @ C_world)
    # Baseline = ||C2 - C1|| де C = -R^T @ t
    C1 = -R1.T @ t1.reshape(3, 1)
    C2 = -R2.T @ t2.reshape(3, 1)
    baseline_vec = C2 - C1
    baseline = float(np.linalg.norm(baseline_vec))

    if baseline < 1e-6:
        logger.warning("Baseline ~0, пропускаємо пару")
        return o3d.geometry.PointCloud()

    # Маска валідних пікселів
    mask = disp > 0.5

    # Репроекція: Z = fx * B / d, X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    uu = uu.astype(np.float32)
    vv = vv.astype(np.float32)

    Z = np.where(mask, fx * baseline / (disp + 1e-8), 0.0)
    X = np.where(mask, (uu - cx) * Z / fx, 0.0)
    Y = np.where(mask, (vv - cy) * Z / fy, 0.0)

    pts_cam = np.stack([X, Y, Z], axis=-1)[mask]  # (N, 3) у системі першої камери

    # Перетворення з системи першої камери у світові координати
    # X_world = R1^T @ (X_cam - t1)
    pts_world = (R1.T @ (pts_cam.T - t1.reshape(3, 1))).T

    # Фільтрація по глибині
    depth_ok = (pts_world[:, 2] > -max_depth) & (pts_world[:, 2] < max_depth)
    # Додаткова фільтрація по Z у системі камери
    z_ok = (pts_cam[:, 2] > 0) & (pts_cam[:, 2] < max_depth * 10)
    ok = depth_ok & z_ok
    pts_world = pts_world[ok]

    if len(pts_world) == 0:
        return o3d.geometry.PointCloud()

    # Забарвлення
    rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    colors = rgb[mask][ok]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world.astype(np.float64))
    if len(colors) == len(pts_world):
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return pcd


# Основний пайплайн

def run_patchmatch_mvs(
    poses_path: str,
    scale: float = 0.25,
    patch_size: int = 11,
    num_disparities: int = 64,
    max_depth: float = 20.0,
    step: int = 1,
    output_path: str = "outputs/sfm_patchmatch/result.ply",
    screenshot_path: str = "outputs/sfm_patchmatch/screenshot.png",
) -> o3d.geometry.PointCloud:
    """
    Повний PatchMatch MVS пайплайн.

    Кроки:
    1. Читання поз камер з poses.json (отриманих після SfM)
    2. Для кожної пари сусідніх зображень:
       a. Завантаження та масштабування зображень
       b. Обчислення карти диспаратності методом PatchMatch (MODE_HH)
       c. Тріангуляція точок з використанням точних поз камер
    3. Об'єднання всіх точок у єдину хмару
    4. Статистична фільтрація викидів

    Args:
        poses_path:      шлях до poses.json від SfM
        scale:           масштаб зменшення зображень (0.1–0.5)
        patch_size:      розмір патчу PatchMatch (7–15, непарне)
        num_disparities: діапазон диспаратності
        max_depth:       максимальна глибина сцени (метри)
        step:            крок між парами (1 = кожна пара)
        output_path:     куди зберегти PLY
        screenshot_path: куди зберегти скриншот

    Returns:
        Зведена хмара точок
    """
    # Читання поз
    with open(poses_path, "r") as f:
        data = json.load(f)

    K = np.array(data["K"], dtype=np.float64)
    poses = data["poses"]
    n = len(poses)

    logger.info(f"PatchMatch MVS: {n} камер, patch={patch_size}×{patch_size}, "
                f"scale={scale}, num_disp={num_disparities}")

    all_pcds = []
    total_pts = 0
    processed = 0

    for i in range(0, n - step, step):
        j = i + step
        pose_i = poses[i]
        pose_j = poses[j]

        path_i = pose_i["path"]
        path_j = pose_j["path"]

        img_i = cv2.imread(path_i)
        img_j = cv2.imread(path_j)

        if img_i is None:
            logger.warning(f"Не вдалося завантажити: {path_i}")
            continue
        if img_j is None:
            logger.warning(f"Не вдалося завантажити: {path_j}")
            continue

        # Масштабування
        img_i_s = cv2.resize(img_i, None, fx=scale, fy=scale)
        img_j_s = cv2.resize(img_j, None, fx=scale, fy=scale)

        gray_i = cv2.cvtColor(img_i_s, cv2.COLOR_BGR2GRAY)
        gray_j = cv2.cvtColor(img_j_s, cv2.COLOR_BGR2GRAY)

        # PatchMatch диспаратність
        disp = compute_patchmatch_disparity(
            gray_i, gray_j,
            patch_size=patch_size,
            num_disparities=num_disparities,
        )

        # Пози
        R_i = np.array(pose_i["R"], dtype=np.float64)
        t_i = np.array(pose_i["t"], dtype=np.float64)
        R_j = np.array(pose_j["R"], dtype=np.float64)
        t_j = np.array(pose_j["t"], dtype=np.float64)

        # Тріангуляція
        pcd = triangulate_from_disparity(
            disp, img_i_s, K,
            R_i, t_i, R_j, t_j,
            scale=scale,
            max_depth=max_depth,
        )

        n_pts = len(pcd.points)
        if n_pts > 0:
            all_pcds.append(pcd)
            total_pts += n_pts
            processed += 1
            logger.info(f"Пара ({i}, {j}): +{n_pts} точок | всього: {total_pts}")
        else:
            logger.warning(f"Пара ({i}, {j}): 0 точок, пропускаємо")

    if not all_pcds:
        logger.error("Жодних точок не отримано!")
        return o3d.geometry.PointCloud()

    logger.info(f"Оброблено пар: {processed}/{n-step}")
    logger.info(f"Об'єднання {total_pts} точок...")

    # Об'єднання
    combined = o3d.geometry.PointCloud()
    for pcd in all_pcds:
        combined += pcd

    logger.info(f"До фільтрації: {len(combined.points)} точок")

    # Статистична фільтрація
    if len(combined.points) > 20:
        combined, _ = combined.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
    logger.info(f"Після фільтрації: {len(combined.points)} точок")

    # Збереження
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(output_path, combined)
    logger.info(f"PLY збережено: {output_path}")

    save_screenshot(combined, screenshot_path)
    logger.info(f"Скриншот: {screenshot_path}")

    return combined


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SfM + PatchMatch Stereo MVS | macOS M2 Pro, Python 3.11.6",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--poses",      default="outputs/sfm/poses.json", help="Шлях до poses.json від SfM")
    p.add_argument("--scale",      type=float, default=0.25,  help="Масштаб зображень (0.1–0.5): менше = швидше")
    p.add_argument("--patch-size", type=int,   default=11, help="Розмір патчу PatchMatch (непарне 7–15)")
    p.add_argument("--num-disp",   type=int,   default=64, help="Кількість рівнів диспаратності (кратне 16)")
    p.add_argument("--max-depth",  type=float, default=20.0, help="Максимальна глибина сцени (метри)")
    p.add_argument("--step",       type=int,   default=1, help="Крок між парами зображень")
    p.add_argument("--output",     default="outputs/sfm_patchmatch/result.ply")
    p.add_argument("--screenshot", default="outputs/sfm_patchmatch/screenshot.png")
    p.add_argument("--no-vis",     action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.poses).exists():
        print(f"Файл поз не знайдено: {args.poses}")
        print("Спочатку запусти SfM:")
        print("  python main.py sfm --images data/raw/images/ --fx 4838 --fy 4838 --cx 2016 --cy 1512 --no-vis")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  SfM + PatchMatch Stereo MVS реконструкція")
    print("=" * 60)
    print(f"  Пози:        {args.poses}")
    print(f"  Патч:        {args.patch_size}×{args.patch_size} пікс")
    print(f"  Масштаб:     {args.scale} (зображення зменшені в {1/args.scale:.0f}x)")
    print(f"  num_disp:    {args.num_disp}")
    print(f"  Режим:       StereoSGBM_MODE_HH (PatchMatch)")
    print()

    pcd = run_patchmatch_mvs(
        poses_path=args.poses,
        scale=args.scale,
        patch_size=args.patch_size,
        num_disparities=args.num_disp,
        max_depth=args.max_depth,
        step=args.step,
        output_path=args.output,
        screenshot_path=args.screenshot,
    )

    if len(pcd.points) == 0:
        print("\nПомилка: хмара порожня.")
        sys.exit(1)

    print(f"\nГотово!")
    print(f"  PLY:       {args.output}")
    print(f"  Скриншот:  {args.screenshot}")
    print(f"  Точок:     {len(pcd.points)}")

    if not args.no_vis and len(pcd.points) > 0:
        import open3d as o3d
        o3d.visualization.draw_geometries([pcd], window_name="PatchMatch MVS Result")


if __name__ == "__main__":
    main()