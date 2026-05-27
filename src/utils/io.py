"""
src/utils/io.py
Утиліти читання/запису файлів.

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6
"""

from __future__ import annotations
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import List
import yaml
import logging

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    """Завантажує YAML-конфігурацію."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def load_image_paths(
    directory: str,
    exts: tuple = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"),
) -> List[str]:
    """
    Повертає відсортований список зображень у директорії.

    Note (macOS):
        Враховує як .jpg так і .JPG (файлова система macOS case-insensitive,
        але Path.glob - case-sensitive у Python).
    """
    p = Path(directory)
    if not p.exists():
        logger.warning(f"Директорія не існує: {directory}")
        return []

    paths: List[Path] = []
    for ext in exts:
        paths.extend(p.glob(ext))

    # Видалення дублікатів (якщо *.jpg та *.JPG знайшли один файл)
    unique = sorted(set(paths))
    logger.info(f"Знайдено {len(unique)} зображень у {directory}")
    return [str(x) for x in unique]


def save_point_cloud(pcd: o3d.geometry.PointCloud, path: str) -> None:
    """Зберігає хмару точок у PLY-файл."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pcd)
    logger.info(f"PLY збережено: {path} ({len(pcd.points)} точок)")


def load_point_cloud(path: str) -> o3d.geometry.PointCloud:
    """Завантажує хмару точок з PLY-файлу."""
    pcd = o3d.io.read_point_cloud(str(path))
    logger.info(f"PLY завантажено: {path} ({len(pcd.points)} точок)")
    return pcd


def load_pose_txt(path: str) -> np.ndarray:
    """Завантажує матрицю pose 4x4 з текстового файлу."""
    return np.loadtxt(str(path)).reshape(4, 4)


def load_poses_from_txt(path: str) -> List[np.ndarray]:
    """
    Завантажує послідовність поз з файлу.
    Формат: кожен рядок = 16 float через пробіл (матриця 4x4 розгорнута по рядках).
    """
    data = np.loadtxt(str(path))
    if data.ndim == 1:
        # Один рядок = одна поза
        return [data.reshape(4, 4)]
    return [data[i].reshape(4, 4) for i in range(len(data))]