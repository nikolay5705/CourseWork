"""
src/sfm/features.py
Виявлення та зіставлення ключових точок (SIFT / ORB).

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, OpenCV 4.9.0
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


def extract_features(
    images: List[np.ndarray],
    detector: str = "SIFT",
    n_features: int = 5000,
) -> Tuple[List, List]:
    """
    Виявляє ключові точки та обчислює дескриптори.

    Args:
        images:     список BGR-зображень
        detector:   'SIFT' або 'ORB'
        n_features: максимум точок на зображення

    Returns:
        (keypoints_all, descriptors_all)

    Note (M2):
        SIFT використовує BLAS/LAPACK через Accelerate framework на macOS arm64,
        що дає ~2x прискорення порівняно з x86.
    """
    detector_upper = detector.upper()

    if detector_upper == "SIFT":
        det = cv2.SIFT_create(nfeatures=n_features)
    elif detector_upper == "ORB":
        # FastFeatureDetector + ORB добре паралелізується на M2
        det = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=20,
        )
    else:
        raise ValueError(f"Непідтримуваний детектор: '{detector}'. Оберіть 'SIFT' або 'ORB'.")

    keypoints_all: List = []
    descriptors_all: List = []

    for idx, img in enumerate(images):
        if img is None:
            logger.warning(f"Зображення {idx}: None, пропускаємо")
            keypoints_all.append([])
            descriptors_all.append(None)
            continue

        # Перетворення у відтінки сірого (перевірка формату)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        kp, desc = det.detectAndCompute(gray, None)
        keypoints_all.append(kp)
        descriptors_all.append(desc)
        logger.info(f"  Зображення {idx}: {len(kp)} точок ({detector_upper})")

    return keypoints_all, descriptors_all


def match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    detector: str = "SIFT",
    ratio_thresh: float = 0.75,
) -> List[cv2.DMatch]:
    """
    Зіставляє дескриптори (тест відношення Лоу).

    Args:
        desc1, desc2:  дескриптори
        detector:      тип детектора (визначає норму)
        ratio_thresh:  поріг тесту (0.70-0.80)

    Returns:
        Список відфільтрованих DMatch

    Note (M2):
        BFMatcher з NORM_L2 використовує векторні інструкції NEON на arm64.
    """
    if desc1 is None or desc2 is None:
        logger.warning("match_features: один з дескрипторів None, повертаємо []")
        return []

    detector_upper = detector.upper()
    norm = cv2.NORM_L2 if detector_upper == "SIFT" else cv2.NORM_HAMMING

    # crossCheck=False щоб можна було knnMatch(k=2) для тесту Лоу
    matcher = cv2.BFMatcher(norm, crossCheck=False)

    try:
        raw = matcher.knnMatch(desc1, desc2, k=2)
    except cv2.error as e:
        logger.error(f"knnMatch помилка: {e}")
        return []

    good = []
    for pair in raw:
        # knnMatch може повернути менше 2 сусідів якщо дескрипторів мало
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    logger.debug(f"  Відповідностей після тесту Лоу: {len(good)}")
    return good