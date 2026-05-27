"""
src/sfm/geometry.py
Епіполярна геометрія: Essential matrix, recoverPose, тріангуляція DLT.

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, OpenCV 4.9.0
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def load_camera_matrix(
    fx: float, fy: float, cx: float, cy: float
) -> np.ndarray:
    """
    Формує матрицю внутрішніх параметрів камери K (3x3).

    Args:
        fx, fy: фокусні відстані (пікселі)
        cx, cy: координати головної точки (пікселі)

    Returns:
        K матриця float64 (3x3)
    """
    return np.array(
        [[fx,  0, cx],
         [ 0, fy, cy],
         [ 0,  0,  1]], dtype=np.float64
    )


def build_projection_matrix(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """
    Формує проекційну матрицю P = K [R | t] (3x4).

    Args:
        K: матриця внутрішніх параметрів (3x3)
        R: матриця обертання (3x3)
        t: вектор трансляції (3x1)
    """
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt


def estimate_camera_pose(
    kp1: list,
    kp2: list,
    matches: List[cv2.DMatch],
    K: np.ndarray,
    ransac_threshold: float = 1.0,
    ransac_prob: float = 0.999,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    Відновлює відносне положення камер через Essential Matrix + RANSAC.

    Args:
        kp1, kp2:          ключові точки двох зображень
        matches:           відповідності DMatch
        K:                 матриця внутрішніх параметрів
        ransac_threshold:  поріг RANSAC (пікселі)
        ransac_prob:       ймовірність RANSAC

    Returns:
        (R, t, inlier_mask) або (None, None, []) при невдачі

    Note:
        findEssentialMat потребує мінімум 5 точок (5-point algorithm).
        recoverPose повертає t нормалізований (||t||=1), масштаб невідомий.
    """
    if len(matches) < 8:
        logger.warning(f"estimate_camera_pose: лише {len(matches)} відповідностей, потрібно >= 8")
        return None, None, np.array([], dtype=bool)

    pts1 = np.float64([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in matches])

    # findEssentialMat + RANSAC
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=ransac_prob,
        threshold=ransac_threshold,
    )

    if E is None or E.shape != (3, 3):
        logger.warning("findEssentialMat повернув None або невалідну матрицю")
        return None, None, np.array([], dtype=bool)

    # Відновлення R та t з Essential Matrix
    _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=mask)

    inlier_count = int(mask_pose.sum())
    total = len(matches)
    logger.info(f"  recoverPose: {inlier_count}/{total} inliers")

    return R, t, mask_pose.ravel().astype(bool)


def triangulate_points(
    kp1: list,
    kp2: list,
    matches: List[cv2.DMatch],
    mask: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
) -> np.ndarray:
    """
    Лінійна тріангуляція (DLT) inlier-відповідностей.

    Args:
        kp1, kp2: ключові точки
        matches:  відповідності
        mask:     булева маска inliers (len == len(matches))
        P1, P2:   проекційні матриці (3x4)

    Returns:
        Масив 3D-точок (N, 3), тільки точки з Z > 0
    """
    if len(mask) == 0:
        return np.empty((0, 3), dtype=np.float64)

    inliers = [m for m, flag in zip(matches, mask) if flag]
    if not inliers:
        return np.empty((0, 3), dtype=np.float64)

    pts1 = np.float64([kp1[m.queryIdx].pt for m in inliers]).T  # (2, N)
    pts2 = np.float64([kp2[m.trainIdx].pt for m in inliers]).T  # (2, N)

    # triangulatePoints повертає однорідні координати (4, N)
    pts4d = cv2.triangulatePoints(P1, P2, pts1, pts2)

    # Нормалізація: w = pts4d[3], X = pts4d[:3] / w
    w = pts4d[3]
    # Уникаємо ділення на нуль
    valid_w = np.abs(w) > 1e-7
    pts3d = np.full((pts4d.shape[1], 3), np.nan)
    pts3d[valid_w] = (pts4d[:3, valid_w] / w[valid_w]).T

    # Відбираємо точки з позитивним Z (перед камерою)
    front = pts3d[:, 2] > 0
    result = pts3d[front & valid_w]

    logger.info(f"  Тріангульовано: {len(result)}/{len(inliers)} точок (Z > 0)")
    return result