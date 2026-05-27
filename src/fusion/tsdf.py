"""
src/fusion/tsdf.py
TSDF-реконструкція через Open3D 0.18.0 + ICP.

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, Open3D 0.18.0

Важливі зміни Open3D 0.18.0 vs 0.17.0:
    - ScalableTSDFVolume API залишився сумісним
    - registration_icp API не змінився
    - draw_geometries() на macOS вимагає запуску в main thread
      (використовуй --no-vis якщо є проблеми з відображенням)
"""

from __future__ import annotations
import cv2
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def create_intrinsic(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> o3d.camera.PinholeCameraIntrinsic:
    """
    Створює PinholeCameraIntrinsic для Open3D.

    Args:
        fx, fy: фокусні відстані (пікселі)
        cx, cy: головна точка (пікселі)
        width, height: розмір зображення

    Returns:
        o3d.camera.PinholeCameraIntrinsic
    """
    return o3d.camera.PinholeCameraIntrinsic(
        width=width, height=height,
        fx=fx, fy=fy, cx=cx, cy=cy,
    )


class TSDFReconstruction:
    """
    Об'ємна реконструкція через Truncated Signed Distance Function.

    Алгоритм:
      1. Для кожного RGB-D кадру: integrate_frame()
      2. TSDF-об'єм накопичує та усереднює дані
      3. extract_mesh(): Marching Cubes -> трикутна сітка
      4. extract_point_cloud(): хмара точок

    Note (Open3D 0.18 / M2):
        ScalableTSDFVolume динамічно виділяє блоки вокселів,
        тому пам'ять зростає пропорційно розміру сцени, а не фіксовано.
    """

    def __init__(
        self,
        voxel_size: float = 0.005,
        trunc_mult: float = 4.0,
    ) -> None:
        """
        Args:
            voxel_size:  розмір вокселя (метри)
                         0.002 - дуже детально, повільно
                         0.005 - баланс якості та швидкості (рекомендовано)
                         0.010 - швидко, менше деталей
            trunc_mult:  trunc = voxel_size * trunc_mult
                         (відстань відтинання SDF)
        """
        self.voxel_size = voxel_size
        self.trunc = voxel_size * trunc_mult

        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=float(voxel_size),
            sdf_trunc=float(self.trunc),
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

        logger.info(
            f"TSDF: voxel_size={voxel_size*100:.1f} cm, "
            f"trunc={self.trunc*100:.1f} cm"
        )

    def integrate_frame(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        intrinsic: o3d.camera.PinholeCameraIntrinsic,
        extrinsic: np.ndarray,
        depth_scale: float = 1000.0,
        depth_max: float = 3.0,
    ) -> None:
        """
        Інтегрує один RGB-D кадр у TSDF-об'єм.

        Args:
            color:       BGR uint8 (H, W, 3) - колірне зображення
            depth:       uint16 (H, W) у мм АБО float32 (H, W) у метрах
            intrinsic:   параметри камери Open3D
            extrinsic:   матриця world-to-camera (4x4 float64)
            depth_scale: для uint16: 1000.0 (мм -> метри)
                         для float32: 1.0
            depth_max:   максимальна глибина інтеграції (метри)
        """
        # Перетворення BGR -> RGB для Open3D
        color_rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        color_o3d = o3d.geometry.Image(color_rgb)

        # Open3D потребує float32 або uint16 для depth
        if depth.dtype == np.float32:
            depth_o3d = o3d.geometry.Image(depth)
        else:
            depth_o3d = o3d.geometry.Image(depth.astype(np.uint16))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=depth_scale,
            depth_trunc=depth_max,
            convert_rgb_to_intensity=False,
        )

        # extrinsic має бути float64
        self.volume.integrate(rgbd, intrinsic, extrinsic.astype(np.float64))

    def extract_mesh(self) -> o3d.geometry.TriangleMesh:
        """
        Marching Cubes: видобуває трикутну сітку з TSDF-об'єму.

        Returns:
            TriangleMesh з обчисленими нормалями
        """
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()

        n_verts = len(mesh.vertices)
        n_tris  = len(mesh.triangles)

        if n_verts == 0:
            logger.warning(
                "extract_mesh: порожня сітка! "
                "Перевір: 1) правильність поз, 2) значення depth_scale, "
                "3) voxel_size не занадто великий"
            )
        else:
            logger.info(f"Mesh: {n_verts} вершин, {n_tris} трикутників")

        return mesh

    def extract_point_cloud(self) -> o3d.geometry.PointCloud:
        """Видобуває хмару точок з TSDF-об'єму."""
        pcd = self.volume.extract_point_cloud()
        logger.info(f"TSDF хмара: {len(pcd.points)} точок")
        return pcd

    def process_sequence(
        self,
        color_paths: List[str],
        depth_paths: List[str],
        intrinsic: o3d.camera.PinholeCameraIntrinsic,
        poses: List[np.ndarray],
        output_mesh: str = "outputs/nerf_tsdf/mesh.ply",
        output_pcd:  str = "outputs/nerf_tsdf/cloud.ply",
        depth_scale: float = 1000.0,
        depth_max: float = 3.0,
    ) -> o3d.geometry.TriangleMesh:
        """
        Обробляє послідовність RGB-D кадрів.

        Args:
            color_paths: шляхи до color/*.jpg або .png
            depth_paths: шляхи до depth/*.png (uint16 у мм)
            intrinsic:   параметри камери
            poses:       список матриць 4x4 world-to-camera (по одній на кадр)
            output_mesh: шлях для збереження сітки PLY
            output_pcd:  шлях для збереження хмари PLY
            depth_scale: 1000.0 для uint16 мм, 1.0 для float32 метри
            depth_max:   максимальна глибина інтеграції (метри)

        Returns:
            Трикутна сітка після реконструкції
        """
        n_frames = min(len(color_paths), len(depth_paths), len(poses))
        logger.info(f"TSDF: інтеграція {n_frames} кадрів")

        integrated = 0
        for i in range(n_frames):
            color = cv2.imread(str(color_paths[i]))
            depth = cv2.imread(str(depth_paths[i]), cv2.IMREAD_UNCHANGED)

            if color is None:
                logger.warning(f"Кадр {i}: не вдалося завантажити color {color_paths[i]}")
                continue
            if depth is None:
                logger.warning(f"Кадр {i}: не вдалося завантажити depth {depth_paths[i]}")
                continue

            self.integrate_frame(
                color, depth, intrinsic, poses[i],
                depth_scale=depth_scale, depth_max=depth_max,
            )
            integrated += 1

            if (i + 1) % 10 == 0 or i == n_frames - 1:
                logger.info(f"  {i + 1}/{n_frames} кадрів оброблено")

        logger.info(f"Успішно інтегровано: {integrated}/{n_frames} кадрів")

        mesh = self.extract_mesh()
        pcd  = self.extract_point_cloud()

        # Збереження
        for path in [output_mesh, output_pcd]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

        o3d.io.write_triangle_mesh(str(output_mesh), mesh)
        o3d.io.write_point_cloud(str(output_pcd), pcd)
        logger.info(f"Збережено: {output_mesh}, {output_pcd}")

        return mesh


def icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    threshold: float = 0.05,
    init: Optional[np.ndarray] = None,
    max_iteration: int = 100,
) -> o3d.pipelines.registration.RegistrationResult:
    """
    ICP Point-to-Plane реєстрація двох хмар точок.

    Args:
        source:        вхідна хмара (трансформується)
        target:        цільова хмара
        threshold:     максимальна відстань відповідностей (метри)
        init:          початкова трансформація 4x4 (None = identity)
        max_iteration: максимум ітерацій

    Returns:
        RegistrationResult з полями: transformation, fitness, inlier_rmse

    Note (Open3D 0.18):
        Point-to-Plane потребує нормалей у target.
        Якщо нормалі відсутні - вони обчислюються автоматично.
    """
    if init is None:
        init = np.eye(4, dtype=np.float64)

    # Перевірка та обчислення нормалей для target
    if not target.has_normals():
        logger.info("ICP: обчислення нормалей для target")
        target.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

    result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        threshold,
        init.astype(np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=max_iteration
        ),
    )

    logger.info(
        f"ICP: fitness={result.fitness:.4f}, "
        f"inlier_rmse={result.inlier_rmse:.5f}"
    )
    return result