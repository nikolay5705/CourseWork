"""
src/stereo/sgm.py
Стерео-реконструкція методом Semi-Global Matching (SGBM).

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6
            opencv-contrib-python 4.9.0 (потрібен contrib для WLS-фільтра)

Важливо для M2:
    - Не використовуй cv2.cuda (немає на macOS)
    - StereoSGBM_MODE_SGBM_3WAY дає найкращу точність на CPU
    - WLS-фільтр вимагає opencv-contrib-python (не opencv-python)
"""

from __future__ import annotations
import cv2
import numpy as np
import open3d as o3d
import logging
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# Калібровка стерео-системи

def stereo_calibrate(
    obj_points: list,
    img_points_l: list,
    img_points_r: list,
    img_size: Tuple[int, int],
) -> dict:
    """
    Калібрує стерео-камеру за набором знімків шахової дошки.

    Args:
        obj_points:   список 3D-координат кутів шахової дошки
        img_points_l: знайдені кути на лівих зображеннях
        img_points_r: знайдені кути на правих зображеннях
        img_size:     (width, height) зображення

    Returns:
        Словник: K_l, K_r, D_l, D_r, R, T, E, F
    """
    flags = (
        cv2.CALIB_FIX_ASPECT_RATIO |
        cv2.CALIB_ZERO_TANGENT_DIST |
        cv2.CALIB_SAME_FOCAL_LENGTH
    )

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    # Окрема калібровка кожної камери
    _, K_l, D_l, _, _ = cv2.calibrateCamera(
        obj_points, img_points_l, img_size, None, None
    )
    _, K_r, D_r, _, _ = cv2.calibrateCamera(
        obj_points, img_points_r, img_size, None, None
    )

    # Спільна стерео-калібровка
    _, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_points_l, img_points_r,
        K_l, D_l, K_r, D_r,
        img_size, flags=flags, criteria=criteria,
    )

    logger.info("stereo_calibrate: завершено")
    return dict(K_l=K_l, K_r=K_r, D_l=D_l, D_r=D_r, R=R, T=T, E=E, F=F)


def stereo_rectify(
    calib: dict,
    img_size: Tuple[int, int],
) -> dict:
    """
    Обчислює карти ректифікації для стерео-пари.

    Args:
        calib:    словник від stereo_calibrate
        img_size: (width, height)

    Returns:
        Словник: R1, R2, P1, P2, Q, map_l, map_r
    """
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        calib["K_l"], calib["D_l"],
        calib["K_r"], calib["D_r"],
        img_size,
        calib["R"], calib["T"],
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    map_l1, map_l2 = cv2.initUndistortRectifyMap(
        calib["K_l"], calib["D_l"], R1, P1, img_size, cv2.CV_32FC1
    )
    map_r1, map_r2 = cv2.initUndistortRectifyMap(
        calib["K_r"], calib["D_r"], R2, P2, img_size, cv2.CV_32FC1
    )

    return dict(
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        map_l=(map_l1, map_l2),
        map_r=(map_r1, map_r2),
    )


def apply_rectification(
    img_l: np.ndarray,
    img_r: np.ndarray,
    rectify: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Застосовує карти ректифікації до пари зображень."""
    rect_l = cv2.remap(img_l, *rectify["map_l"], cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, *rectify["map_r"], cv2.INTER_LINEAR)
    return rect_l, rect_r


# ---------------------------------------------------------------
# Semi-Global Matching
# ---------------------------------------------------------------

def compute_disparity_sgm(
    img_l: np.ndarray,
    img_r: np.ndarray,
    num_disparities: int = 128,
    block_size: int = 7,
    p1_coeff: int = 8,
    p2_coeff: int = 32,
    uniqueness_ratio: int = 10,
    speckle_window_size: int = 100,
    speckle_range: int = 32,
    min_disparity: int = 0,
    disp12_max_diff: int = 1,
) -> np.ndarray:
    """
    Обчислює карту диспаратності методом SGBM (Semi-Global Block Matching).

    SGM мінімізує енергетичну функцію вздовж 8 напрямків:
      E(D) = Σ C(p, Dp) + Σ P1 * [|Dp - Dq| = 1] + Σ P2 * [|Dp - Dq| > 1]

    Args:
        img_l, img_r:          сірошкальні ректифіковані зображення (uint8)
        num_disparities:       діапазон диспаратності, кратне 16 (16..256)
        block_size:            розмір блоку, непарне число (3..11)
        p1_coeff, p2_coeff:    коефіцієнти штрафів гладкості
        uniqueness_ratio:      перевірка унікальності (%)
        speckle_window_size:   вікно фільтрації плям
        speckle_range:         діапазон перевірки плям
        min_disparity:         мінімальна диспаратність (зазвичай 0)
        disp12_max_diff:       перевірка лівого-правого

    Returns:
        Карта диспаратності float32 (одиниці - пікселі)

    Note (M2):
        StereoSGBM_MODE_SGBM_3WAY - найкраща якість,
        запускається на CPU (Metal не підтримується для SGBM).
    """
    # Визначення кількості каналів
    channels = 1 if img_l.ndim == 2 else img_l.shape[2]
    bs2 = block_size * block_size

    # Валідація параметрів
    if num_disparities % 16 != 0:
        num_disparities = ((num_disparities // 16) + 1) * 16
        logger.warning(f"num_disparities скоригований до {num_disparities} (кратне 16)")

    if block_size % 2 == 0:
        block_size += 1
        logger.warning(f"block_size скоригований до {block_size} (непарне)")

    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=p1_coeff * channels * bs2,
        P2=p2_coeff * channels * bs2,
        disp12MaxDiff=disp12_max_diff,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=speckle_window_size,
        speckleRange=speckle_range,
        mode=cv2.StereoSGBM_MODE_SGBM_3WAY,
    )

    # compute() повертає int16 * 16 -> ділимо на 16 для отримання реальних пікселів
    disp_raw = sgbm.compute(img_l, img_r)
    disp = disp_raw.astype(np.float32) / 16.0

    valid_mask = disp > min_disparity
    if valid_mask.any():
        logger.info(
            f"SGM: діапазон [{disp[valid_mask].min():.1f}, {disp[valid_mask].max():.1f}] пікс, "
            f"валідних пікселів: {valid_mask.sum()}/{disp.size} "
            f"({100*valid_mask.mean():.1f}%)"
        )
    else:
        logger.warning("SGM: карта диспаратності порожня! Перевір параметри та ректифікацію.")

    return disp


def filter_disparity_wls(
    img_guide: np.ndarray,
    disp_l: np.ndarray,
    disp_r: np.ndarray,
    lmbda: float = 8000.0,
    sigma_color: float = 1.5,
) -> np.ndarray:
    """
    WLS (Weighted Least Squares) фільтр для згладжування диспаратності.

    Вимагає opencv-contrib-python (модуль ximgproc).

    Args:
        img_guide:    ліве сірошкальне зображення (напрямна для фільтра)
        disp_l:       карта диспаратності з лівої камери (float32)
        disp_r:       карта диспаратності з правої камери (для LRC)
        lmbda:        вага регуляризатора (більше -> гладкіше, 1000-20000)
        sigma_color:  чутливість до країв (0.8-2.0)

    Returns:
        Відфільтрована карта диспаратності float32

    Raises:
        AttributeError: якщо встановлено opencv-python замість opencv-contrib-python
    """
    try:
        wls = cv2.ximgproc.createDisparityWLSFilter(matcher_left=None)
    except AttributeError:
        logger.error(
            "cv2.ximgproc недоступний. "
            "Встанови opencv-contrib-python замість opencv-python:\n"
            "  pip uninstall opencv-python\n"
            "  pip install opencv-contrib-python==4.9.0.80"
        )
        return disp_l

    wls.setLambda(lmbda)
    wls.setSigmaColor(sigma_color)

    disp_l_int = (disp_l * 16).astype(np.int16)
    disp_r_int = (disp_r * 16).astype(np.int16)

    filtered = wls.filter(
        disp_l_int, img_guide,
        disparity_map_right=disp_r_int,
    )
    return filtered.astype(np.float32) / 16.0


# Репроекція диспаратності у 3D

def disparity_to_pointcloud(
    disp: np.ndarray,
    Q: np.ndarray,
    img_color: Optional[np.ndarray] = None,
    min_disp: float = 0.1,
    max_z: float = 50.0,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """
    Перетворює карту диспаратності у хмару точок через матрицю Q.

    Args:
        disp:         карта диспаратності float32 (пікселі)
        Q:            матриця репроекції 4x4 (з stereoRectify)
        img_color:    BGR-зображення для забарвлення точок (опційно)
        min_disp:     мінімальна допустима диспаратність
        max_z:        максимальна глибина (метри)
        nb_neighbors: для statistical outlier removal
        std_ratio:    поріг для outlier removal

    Returns:
        Open3D PointCloud (з кольором якщо передано img_color)
    """
    mask_valid = disp > min_disp

    # reprojectImageTo3D повертає (H, W, 3) float32
    pts3d_full = cv2.reprojectImageTo3D(disp, Q)
    pts = pts3d_full[mask_valid]

    # Діагностика
    logger.info(f"pts shape: {pts.shape}")
    if len(pts) > 0:
        logger.info(f"Z range: [{pts[:,2].min():.2f}, {pts[:,2].max():.2f}]")
        logger.info(f"depth_ok count: {((pts[:,2] > 0) & (pts[:,2] < max_z)).sum()}")

    # Відсікання по глибині (підтримка від'ємних Z)
    if pts[:, 2].mean() < 0:
        depth_ok = (pts[:, 2] < 0) & (pts[:, 2] > -max_z)
        pts = pts[depth_ok]
        pts[:, 2] = -pts[:, 2]
    else:
        depth_ok = (pts[:, 2] > 0) & (pts[:, 2] < max_z)
        pts = pts[depth_ok]

    if len(pts) == 0:
        logger.warning("disparity_to_pointcloud: порожня хмара. Перевір min_disp та max_z.")
        return o3d.geometry.PointCloud()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))

    # Призначення кольорів
    if img_color is not None:
        rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        colors = rgb[mask_valid][depth_ok]
        if len(colors) == len(pts):
            pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    # Видалення викидів
    if len(pcd.points) > nb_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, std_ratio=std_ratio
        )

    logger.info(f"SGM хмара: {len(pcd.points)} точок")
    return pcd


# Повний пайплайн

def run_sgm_pipeline(
    img_l_path: str,
    img_r_path: str,
    calib: dict,
    output_path: str = "outputs/stereo/result.ply",
    num_disparities: int = 128,
    block_size: int = 7,
) -> o3d.geometry.PointCloud:
    """
    Повний SGM пайплайн: читання -> ректифікація -> диспаратність -> PLY.

    Args:
        img_l_path:      шлях до лівого зображення
        img_r_path:      шлях до правого зображення
        calib:           словник параметрів від stereo_calibrate
        output_path:     куди зберегти PLY
        num_disparities: параметр SGBM
        block_size:      параметр SGBM

    Returns:
        Open3D PointCloud
    """
    img_l = cv2.imread(str(img_l_path))
    img_r = cv2.imread(str(img_r_path))
    if img_l is None or img_r is None:
        raise FileNotFoundError(
            f"Не вдалося завантажити: {img_l_path} або {img_r_path}"
        )

    h, w = img_l.shape[:2]
    rect = stereo_rectify(calib, (w, h))
    rl, rr = apply_rectification(img_l, img_r, rect)

    gl = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)

    disp = compute_disparity_sgm(
        gl, gr,
        num_disparities=num_disparities,
        block_size=block_size,
    )
    pcd = disparity_to_pointcloud(disp, rect["Q"], img_color=rl)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), pcd)
    logger.info(f"Збережено: {output_path}")
    return pcd