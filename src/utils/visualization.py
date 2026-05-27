"""
src/utils/visualization.py
Відображення хмар точок та збереження скриншотів (Open3D 0.18.0 / macOS).

Важливо для macOS M2:
    - o3d.visualization.draw_geometries() вимагає main thread
    - Якщо викликаєш з subprocess або non-main thread - використовуй
      save_screenshot() з visible=False (headless рендеринг)
    - Headless рендеринг через Visualizer() працює стабільно на M2
"""

from __future__ import annotations
import open3d as o3d
import numpy as np
from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def show_point_cloud(
    pcd: o3d.geometry.PointCloud,
    title: str = "Point Cloud",
    point_size: float = 1.0,
) -> None:
    """
    Відкриває інтерактивне вікно Open3D.

    Note (macOS M2):
        Викликай тільки з main thread.
        Якщо виникає помилка Metal/OpenGL - спробуй:
            export LIBGL_ALWAYS_SOFTWARE=1  (у терміналі перед запуском)
        або використовуй save_screenshot() замість цієї функції.
    """
    if len(pcd.points) == 0:
        logger.warning("show_point_cloud: порожня хмара, пропускаємо")
        return

    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=title, width=1280, height=720)
        vis.add_geometry(pcd)

        # Налаштування відображення
        opt = vis.get_render_option()
        opt.point_size = point_size
        opt.background_color = np.array([0.1, 0.1, 0.1])

        vis.run()
        vis.destroy_window()
    except Exception as e:
        logger.error(
            f"show_point_cloud: помилка відображення: {e}\n"
            "Спробуй save_screenshot() для безголового рендерингу."
        )


def save_screenshot(
    pcd: o3d.geometry.PointCloud,
    output_path: str,
    width: int = 1280,
    height: int = 720,
    point_size: float = 2.0,
    background: tuple = (0.1, 0.1, 0.1),
) -> bool:
    """
    Зберігає скриншот хмари точок (headless, без відкриття вікна).

    Args:
        pcd:         хмара точок
        output_path: шлях до PNG
        width, height: розмір зображення
        point_size:  розмір точок на скриншоті
        background:  колір фону (R, G, B) в діапазоні [0, 1]

    Returns:
        True при успіху, False при помилці

    Note (macOS M2):
        visible=False забезпечує headless рендеринг через Metal/EGL.
        Стабільно працює навіть без дисплея (наприклад, через SSH).
    """
    if len(pcd.points) == 0:
        logger.warning(f"save_screenshot: порожня хмара, {output_path} не збережено")
        return False

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=width, height=height)
        vis.add_geometry(pcd)

        opt = vis.get_render_option()
        opt.point_size = point_size
        opt.background_color = np.array(background)

        # Якщо є кольори - відображаємо їх
        if pcd.has_colors():
            opt.point_color_option = o3d.visualization.PointColorOption.Color

        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path))
        vis.destroy_window()

        logger.info(f"Скриншот збережено: {output_path}")
        return True

    except Exception as e:
        logger.error(f"save_screenshot помилка: {e}")
        return False


def save_mesh_screenshot(
    mesh: o3d.geometry.TriangleMesh,
    output_path: str,
    width: int = 1280,
    height: int = 720,
) -> bool:
    """Зберігає скриншот трикутної сітки (headless)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=width, height=height)
        vis.add_geometry(mesh)

        opt = vis.get_render_option()
        opt.mesh_show_back_face = True
        opt.background_color = np.array([0.1, 0.1, 0.1])

        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path))
        vis.destroy_window()

        logger.info(f"Скриншот сітки збережено: {output_path}")
        return True

    except Exception as e:
        logger.error(f"save_mesh_screenshot помилка: {e}")
        return False


def colorize_by_height(
    pcd: o3d.geometry.PointCloud,
    color_low: tuple = (0.0, 0.0, 1.0),   # синій
    color_high: tuple = (1.0, 0.0, 0.0),  # червоний
) -> o3d.geometry.PointCloud:
    """
    Фарбує точки хмари за висотою (Z-координатою).

    Args:
        pcd:        вхідна хмара
        color_low:  RGB для мінімального Z
        color_high: RGB для максимального Z

    Returns:
        Нова хмара з призначеними кольорами
    """
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        return pcd

    z = pts[:, 2]
    z_min, z_max = z.min(), z.max()
    z_range = z_max - z_min

    if z_range < 1e-8:
        # Всі точки на одній висоті
        t = np.zeros(len(pts))
    else:
        t = (z - z_min) / z_range  # [0, 1]

    lo = np.array(color_low)
    hi = np.array(color_high)
    colors = lo[None, :] + t[:, None] * (hi - lo)[None, :]
    colors = np.clip(colors, 0.0, 1.0)

    result = o3d.geometry.PointCloud(pcd)
    result.colors = o3d.utility.Vector3dVector(colors)
    return result