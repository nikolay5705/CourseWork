"""
scripts/compare_methods.py  |  macOS M2 Pro, Python 3.11.6

Порівняльний аналіз усіх методів 3D-реконструкції.

Приклади:
    # Демо-режим (синтетичні дані, не потрібні реальні зображення):
    python scripts/compare_methods.py

    # Real-режим (потрібні PLY-файли результатів та еталон):
    python scripts/compare_methods.py --mode real \\
        --gt data/raw/dtu/ground_truth.ply \\
        --sfm outputs/sfm/result.ply \\
        --sgm outputs/stereo/result.ply \\
        --tsdf outputs/nerf_tsdf/cloud.ply

    # Без графіків:
    python scripts/compare_methods.py --no-charts
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import open3d as o3d

# matplotlib: використовуємо Agg бекенд (не потребує дисплею, сумісний з M2)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from src.evaluation.metrics import (
    ReconstructionMetrics,
    chamfer_distance,
    accuracy_completeness_fscore,
    print_comparison_table,
    save_metrics_csv,
)
from src.utils.io import save_point_cloud

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Синтетична сцена

def make_synthetic_gt(n: int = 8000, seed: int = 0) -> o3d.geometry.PointCloud:
    """Синтетична сцена: куля (75%) + горизонтальна площина (25%)."""
    np.random.seed(seed)
    n_sphere = n * 3 // 4

    theta = np.random.uniform(0.0, np.pi, n_sphere)
    phi = np.random.uniform(0.0, 2.0 * np.pi, n_sphere)
    sphere = 0.5 * np.stack([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ], axis=1)

    n_plane = n - n_sphere
    xy = np.random.uniform(-1.0, 1.0, (n_plane, 2))
    plane = np.hstack([xy, np.full((n_plane, 1), -0.5)])

    pts = np.vstack([sphere, plane]).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def simulate_method(
    gt: o3d.geometry.PointCloud,
    noise_std: float,
    dropout: float,
    seed: int = 42,
) -> o3d.geometry.PointCloud:
    """Симулює результат методу: GT + гауссовий шум + випадкові пропуски."""
    np.random.seed(seed)
    pts = np.asarray(gt.points).copy()
    pts += np.random.randn(*pts.shape) * noise_std

    if dropout > 0.0:
        keep = np.random.rand(len(pts)) > dropout
        pts = pts[keep]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


# Demo режим

def run_demo() -> list:
    """Порівняльний аналіз на синтетичних даних."""
    print("\n" + "=" * 65)
    print("  ДЕМОНСТРАЦІЙНИЙ ПОРІВНЯЛЬНИЙ АНАЛІЗ (синтетичні дані)")
    print("=" * 65 + "\n")

    gt = make_synthetic_gt(n=8000)
    save_point_cloud(gt, "outputs/metrics/gt_synthetic.ply")

    # (назва, шум_м, dropout, час_сек, ram_мб)
    # Параметри підібрані за реальними характеристиками методів
    METHODS = [
        ("SfM + PMVS",       0.0048, 0.08,   145,  2100),
        ("SfM + PatchMatch", 0.0041, 0.05,   210,  3800),
        ("Stereo SGM",       0.0035, 0.00,    12,  1200),
        ("NeRF",             0.0029, 0.01, 18000,  8400),
        ("Open3D TSDF",      0.0053, 0.12,    38,  4200),
    ]

    results = []
    for i, (name, noise, drop, t_sec, ram_mb) in enumerate(METHODS):
        pred = simulate_method(gt, noise, drop, seed=i)
        cd   = chamfer_distance(pred, gt)
        acc, comp, fs = accuracy_completeness_fscore(
            pred, gt, threshold=0.005
        )
        m = ReconstructionMetrics(
            method_name=name,
            chamfer_distance=round(cd * 1000, 2),
            accuracy=round(acc, 1),
            completeness=round(comp, 1),
            f_score=round(fs, 1),
            processing_time_sec=float(t_sec),
            peak_memory_mb=float(ram_mb) / 1000.0,
            num_points=len(pred.points),
        )
        results.append(m)
        logger.info(f"  {name}: CD={m.chamfer_distance}мм, F={m.f_score}%")

    print_comparison_table(results)
    save_metrics_csv(results, "outputs/metrics/comparison.csv")
    return results


# Real режим

def run_real(args: argparse.Namespace) -> list:
    """Порівняльний аналіз на реальних PLY-файлах."""
    gt = o3d.io.read_point_cloud(str(args.gt))
    logger.info(f"GT: {len(gt.points)} точок з {args.gt}")

    method_files = [
        ("SfM",        args.sfm),
        ("Stereo SGM", args.sgm),
        ("TSDF",       args.tsdf),
    ]

    results = []
    for name, path in method_files:
        if not path or not Path(path).exists():
            logger.warning(f"  Пропуск '{name}': файл '{path}' не знайдено")
            continue

        pcd = o3d.io.read_point_cloud(str(path))
        logger.info(f"  {name}: {len(pcd.points)} точок")

        cd  = chamfer_distance(pcd, gt)
        acc, comp, fs = accuracy_completeness_fscore(
            pcd, gt, threshold=args.threshold
        )
        results.append(ReconstructionMetrics(
            method_name=name,
            chamfer_distance=round(cd * 1000, 3),
            accuracy=round(acc, 2),
            completeness=round(comp, 2),
            f_score=round(fs, 2),
            num_points=len(pcd.points),
        ))

    print_comparison_table(results)
    save_metrics_csv(results, "outputs/metrics/comparison_real.csv")
    return results


# Графіки

def make_charts(
    results: list,
    out_dir: str = "outputs/metrics",
) -> None:
    """Зберігає порівняльні графіки (Matplotlib Agg, без дисплею)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    names = [r.method_name for r in results]
    cd    = [r.chamfer_distance       for r in results]
    fs    = [r.f_score                for r in results]
    t_sec = [r.processing_time_sec    for r in results]

    # Кольори відповідно до методів
    COLORS = ["#2E75B6", "#ED7D31", "#70AD47", "#C00000", "#7030A0"]
    colors = COLORS[:len(results)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Порівняльний аналіз методів 3D-реконструкції",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # --- Chamfer Distance ---
    bars0 = axes[0].bar(names, cd, color=colors, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Chamfer Distance (мм)\nМенше - краще", fontsize=11)
    axes[0].set_ylabel("мм")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    for bar, val in zip(bars0, cd):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{val:.3f}", ha="center", va="bottom", fontsize=8,
        )

    # --- F-score ---
    bars1 = axes[1].bar(names, fs, color=colors, edgecolor="white", linewidth=0.5)
    axes[1].set_title("F-score (%)\nБільше - краще", fontsize=11)
    axes[1].set_ylabel("%")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=30)
    for bar, val in zip(bars1, fs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}", ha="center", va="bottom", fontsize=8,
        )

    # --- Час обробки (log scale) ---
    bars2 = axes[2].bar(names, t_sec, color=colors, edgecolor="white", linewidth=0.5)
    axes[2].set_title("Час обробки (сек)\nМенше - краще (log)", fontsize=11)
    axes[2].set_ylabel("сек (log)")
    axes[2].set_yscale("log")
    axes[2].tick_params(axis="x", rotation=30)
    for bar, val in zip(bars2, t_sec):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.1,
            f"{val:.0f}s" if val < 1000 else f"{val/3600:.1f}г",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()
    chart_path = Path(out_dir) / "comparison_chart.png"
    plt.savefig(str(chart_path), dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Графік збережено: {chart_path}")
    print(f"\n  Графік: {chart_path}")


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Порівняльний аналіз методів 3D-реконструкції | macOS M2 Pro",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["demo", "real"], default="demo",
                   help="demo = синтетика | real = реальні PLY-файли")
    p.add_argument("--gt",   default=None, help="Еталонна хмара .ply (для --mode real)")
    p.add_argument("--sfm",  default=None, help="PLY від SfM")
    p.add_argument("--sgm",  default=None, help="PLY від SGM")
    p.add_argument("--tsdf", default=None, help="PLY від TSDF")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Поріг F-score (мм, для --mode real)")
    p.add_argument("--no-charts", action="store_true",
                   help="Не генерувати графіки")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "demo":
        results = run_demo()
    else:
        if not args.gt:
            print("Для --mode real вкажіть --gt шлях/до/gt.ply")
            sys.exit(1)
        results = run_real(args)

    if results and not args.no_charts:
        make_charts(results)

    print("\nФайли результатів:")
    print("  outputs/metrics/comparison.csv       - таблиця метрик (UTF-8 BOM для Excel)")
    print("  outputs/metrics/comparison_chart.png  - графіки")
    print("  outputs/metrics/gt_synthetic.ply      - синтетична сцена (demo)")