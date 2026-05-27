"""
src/evaluation/metrics.py
Метрики оцінки якості 3D-реконструкції.

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, Open3D 0.18.0, NumPy 1.26.4
"""

from __future__ import annotations
import csv
import os
import time
import tracemalloc
import numpy as np
import open3d as o3d
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class ReconstructionMetrics:
    """Зведені метрики одного методу реконструкції."""
    method_name: str
    chamfer_distance: float = 0.0    # мм (менше - краще)
    accuracy: float = 0.0            # % (більше - краще)
    completeness: float = 0.0        # % (більше - краще)
    f_score: float = 0.0             # % (більше - краще)
    processing_time_sec: float = 0.0 # секунди
    peak_memory_mb: float = 0.0      # МБ
    num_points: int = 0              # кількість точок


def _downsample(
    pcd: o3d.geometry.PointCloud,
    max_pts: int,
) -> o3d.geometry.PointCloud:
    """Зменшує хмару до max_pts точок (випадкова підвибірка)."""
    n = len(pcd.points)
    if n > max_pts:
        ratio = max_pts / n
        return pcd.random_down_sample(ratio)
    return pcd


def chamfer_distance(
    pred: o3d.geometry.PointCloud,
    gt: o3d.geometry.PointCloud,
    sample_size: int = 10_000,
) -> float:
    """
    Двостороння відстань Шамфера між двома хмарами точок.

    CD = 0.5 * (mean_{p∈P} min_{q∈Q} ||p-q|| + mean_{q∈Q} min_{p∈P} ||q-p||)

    Args:
        pred:        реконструйована хмара
        gt:          еталонна хмара
        sample_size: максимум точок для обчислення (прискорення)

    Returns:
        CD у тих самих одиницях, що й хмара (зазвичай метри)

    Note (Open3D 0.18):
        KDTreeFlann.search_knn_vector_3d повертає (count, indices, distances_squared).
        Повертаємо sqrt від усередненого квадрата відстані.
    """
    pred_s = _downsample(pred, sample_size)
    gt_s   = _downsample(gt,   sample_size)

    pp = np.asarray(pred_s.points)
    gp = np.asarray(gt_s.points)

    if len(pp) == 0 or len(gp) == 0:
        logger.warning("chamfer_distance: одна з хмар порожня")
        return float("inf")

    tree_gt   = o3d.geometry.KDTreeFlann(gt_s)
    tree_pred = o3d.geometry.KDTreeFlann(pred_s)

    # pred -> gt: середній квадрат відстані
    d_p2g = np.array([
        tree_gt.search_knn_vector_3d(p, 1)[2][0]
        for p in pp
    ], dtype=np.float64)

    # gt -> pred
    d_g2p = np.array([
        tree_pred.search_knn_vector_3d(q, 1)[2][0]
        for q in gp
    ], dtype=np.float64)

    # CD = sqrt( (mean(d_p2g) + mean(d_g2p)) / 2 )
    cd = float(np.sqrt((np.mean(d_p2g) + np.mean(d_g2p)) / 2.0))
    return cd


def accuracy_completeness_fscore(
    pred: o3d.geometry.PointCloud,
    gt: o3d.geometry.PointCloud,
    threshold: float = 0.5,
    sample_size: int = 10_000,
) -> Tuple[float, float, float]:
    """
    Обчислює Accuracy, Completeness та F-score.

    Accuracy    = % точок pred, що знаходяться в межах threshold від gt
    Completeness = % точок gt, покритих pred в межах threshold
    F-score     = 2 * Acc * Comp / (Acc + Comp)

    Args:
        pred:       реконструйована хмара
        gt:         еталонна хмара
        threshold:  поріг відстані (ті самі одиниці що й хмари)
        sample_size: максимум точок для підвибірки

    Returns:
        (accuracy, completeness, f_score) у %
    """
    pred_s = _downsample(pred, sample_size)
    gt_s   = _downsample(gt,   sample_size)

    pp = np.asarray(pred_s.points)
    gp = np.asarray(gt_s.points)

    if len(pp) == 0 or len(gp) == 0:
        logger.warning("accuracy_completeness_fscore: одна з хмар порожня")
        return 0.0, 0.0, 0.0

    thr2 = threshold ** 2  # порівнюємо з d^2 (KDTree повертає d^2)

    tree_gt   = o3d.geometry.KDTreeFlann(gt_s)
    tree_pred = o3d.geometry.KDTreeFlann(pred_s)

    # Accuracy: частка pred-точок, що знаходяться близько до gt
    acc_count = sum(
        1 for p in pp
        if tree_gt.search_knn_vector_3d(p, 1)[2][0] <= thr2
    )
    accuracy = 100.0 * acc_count / len(pp)

    # Completeness: частка gt-точок, покритих pred
    comp_count = sum(
        1 for q in gp
        if tree_pred.search_knn_vector_3d(q, 1)[2][0] <= thr2
    )
    completeness = 100.0 * comp_count / len(gp)

    # F-score (гармонійне середнє)
    denom = accuracy + completeness
    f_score = 2.0 * accuracy * completeness / (denom + 1e-8) if denom > 0 else 0.0

    return accuracy, completeness, f_score


def measure_resources(
    func: Callable,
    *args: Any,
    **kwargs: Any,
) -> Tuple[Any, float, float]:
    """
    Вимірює час виконання та пікове споживання RAM.

    Args:
        func:     функція для вимірювання
        *args:    аргументи
        **kwargs: іменовані аргументи

    Returns:
        (result, elapsed_seconds, peak_memory_MB)

    Note (macOS M2):
        tracemalloc вимірює пам'ять Python-процесу (heap),
        не враховує пам'ять Open3D (C++ heap) та GPU-пам'ять.
        Для точнішого вимірювання використовуй Activity Monitor.
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    result = func(*args, **kwargs)

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak / (1024 * 1024)
    return result, elapsed, peak_mb


def print_comparison_table(results: List[ReconstructionMetrics]) -> None:
    """Виводить форматовану порівняльну таблицю в консоль."""
    hdr = (
        f"{'Метод':<22} "
        f"{'CD(мм)':>8} "
        f"{'Acc%':>7} "
        f"{'Comp%':>7} "
        f"{'F%':>7} "
        f"{'Час(с)':>8} "
        f"{'RAM(МБ)':>8} "
        f"{'Точок':>8}"
    )
    sep = "=" * len(hdr)

    print(f"\n{sep}")
    print(hdr)
    print("-" * len(hdr))

    for r in results:
        print(
            f"{r.method_name:<22} "
            f"{r.chamfer_distance:>8.3f} "
            f"{r.accuracy:>7.1f} "
            f"{r.completeness:>7.1f} "
            f"{r.f_score:>7.1f} "
            f"{r.processing_time_sec:>8.1f} "
            f"{r.peak_memory_mb:>8.1f} "
            f"{r.num_points:>8}"
        )

    print(f"{sep}\n")


def save_metrics_csv(
    results: List[ReconstructionMetrics],
    path: str = "outputs/metrics/comparison.csv",
) -> None:
    """Зберігає результати у CSV-файл (кодування UTF-8 з BOM для Excel на macOS)."""
    fields = [
        "method_name", "chamfer_distance", "accuracy", "completeness",
        "f_score", "processing_time_sec", "peak_memory_mb", "num_points",
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # utf-8-sig додає BOM - Excel на macOS/Windows відкриває без проблем
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: getattr(r, k) for k in fields})

    logger.info(f"CSV збережено: {path}")