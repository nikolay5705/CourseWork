"""
tests/test_basic.py
Базові юніт-тести для перевірки пакету.

Запуск:
    python -m pytest tests/ -v
    python -m pytest tests/ -v --tb=short   # короткий traceback

Сумісність: macOS M2 Pro, Python 3.11.6
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import open3d as o3d
import pytest


# Утиліта

def _make_sphere_pcd(n: int = 400, seed: int = 0) -> o3d.geometry.PointCloud:
    """Синтетична хмара точок у формі сфери."""
    np.random.seed(seed)
    theta = np.random.uniform(0.0, np.pi, n)
    phi   = np.random.uniform(0.0, 2.0 * np.pi, n)
    pts   = np.stack([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ], axis=1)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def _make_random_bgr(h: int = 240, w: int = 320) -> np.ndarray:
    """Синтетичне BGR-зображення."""
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def _make_gray(h: int = 120, w: int = 160) -> np.ndarray:
    """Синтетичне сірошкальне зображення."""
    return np.random.randint(0, 255, (h, w), dtype=np.uint8)


# ---------------------------------------------------------------
# 1. Тести src/sfm/geometry.py
# ---------------------------------------------------------------

class TestGeometry:
    def test_load_camera_matrix_shape(self):
        from src.sfm.geometry import load_camera_matrix
        K = load_camera_matrix(718.8, 718.8, 320.0, 240.0)
        assert K.shape == (3, 3)
        assert K.dtype == np.float64

    def test_load_camera_matrix_values(self):
        from src.sfm.geometry import load_camera_matrix
        K = load_camera_matrix(500.0, 500.0, 320.0, 240.0)
        assert K[0, 0] == pytest.approx(500.0)
        assert K[1, 1] == pytest.approx(500.0)
        assert K[0, 2] == pytest.approx(320.0)
        assert K[1, 2] == pytest.approx(240.0)
        assert K[2, 2] == pytest.approx(1.0)

    def test_build_projection_matrix(self):
        from src.sfm.geometry import load_camera_matrix, build_projection_matrix
        K = load_camera_matrix(718.8, 718.8, 320.0, 240.0)
        P = build_projection_matrix(K, np.eye(3), np.zeros(3))
        assert P.shape == (3, 4)

    def test_triangulate_empty_on_no_inliers(self):
        from src.sfm.geometry import triangulate_points
        import cv2
        # Якщо mask порожня - повертаємо порожній масив
        result = triangulate_points([], [], [], np.array([], dtype=bool),
                                     np.eye(3, 4), np.eye(3, 4))
        assert result.shape == (0, 3)


# 2. Тести src/sfm/features.py

class TestFeatures:
    def test_sift_returns_lists(self):
        from src.sfm.features import extract_features
        img = _make_random_bgr()
        kps, descs = extract_features([img], detector="SIFT", n_features=100)
        assert len(kps) == 1
        assert len(descs) == 1

    def test_orb_returns_lists(self):
        from src.sfm.features import extract_features
        img = _make_random_bgr()
        kps, descs = extract_features([img], detector="ORB", n_features=200)
        assert len(kps) == 1

    def test_invalid_detector_raises(self):
        from src.sfm.features import extract_features
        with pytest.raises(ValueError, match="Непідтримуваний детектор"):
            extract_features([_make_random_bgr()], detector="SURF")

    def test_match_features_none_desc(self):
        """match_features з None дескриптором повертає порожній список."""
        from src.sfm.features import match_features
        result = match_features(None, None)
        assert result == []

    def test_match_features_returns_list(self):
        from src.sfm.features import extract_features, match_features
        # Два однакові зображення - буде багато відповідностей
        img = _make_random_bgr(240, 320)
        _, descs = extract_features([img, img], detector="SIFT", n_features=200)
        if descs[0] is not None and descs[1] is not None:
            matches = match_features(descs[0], descs[1], detector="SIFT")
            assert isinstance(matches, list)


# 3. Тести src/stereo/sgm.py

class TestSGM:
    def test_compute_disparity_shape(self):
        from src.stereo.sgm import compute_disparity_sgm
        gl = _make_gray(120, 160)
        gr = _make_gray(120, 160)
        disp = compute_disparity_sgm(
            gl, gr,
            num_disparities=16,
            block_size=3,
        )
        assert disp.shape == (120, 160)
        assert disp.dtype == np.float32

    def test_compute_disparity_num_disp_correction(self):
        """num_disparities автоматично округлюється до кратного 16."""
        from src.stereo.sgm import compute_disparity_sgm
        gl = _make_gray()
        gr = _make_gray()
        # 15 не кратне 16 - має скоригуватися до 16
        disp = compute_disparity_sgm(gl, gr, num_disparities=15, block_size=3)
        assert disp.shape == gl.shape

    def test_disparity_to_pointcloud_returns_pcd(self):
        from src.stereo.sgm import disparity_to_pointcloud
        h, w = 60, 80
        # Штучна карта диспаратності з валідними значеннями
        disp = np.random.uniform(2.0, 30.0, (h, w)).astype(np.float32)
        Q = np.array([
            [1, 0, 0, -w/2.0],
            [0, 1, 0, -h/2.0],
            [0, 0, 0,  100.0 ],
            [0, 0, -1/0.12, 0],
        ], dtype=np.float64)
        pcd = disparity_to_pointcloud(disp, Q)
        assert isinstance(pcd, o3d.geometry.PointCloud)


# 4. Тести src/nerf/tiny_nerf.py

class TestTinyNeRF:
    def setup_method(self):
        from src.nerf.tiny_nerf import TinyNeRF
        self.nerf = TinyNeRF(n_samples=8, pos_enc_L=4, dir_enc_L=2)

    def test_positional_encoding_shape(self):
        x = np.random.rand(10, 3).astype(np.float32)
        enc = self.nerf.positional_encoding(x, L=4)
        # 10 точок, 3 координати, 2 (sin+cos) * 4 рівні = 10 * 24
        assert enc.shape == (10, 3 * 2 * 4)

    def test_encode_pos_shape(self):
        pts = np.random.rand(20, 3).astype(np.float32)
        enc = self.nerf.encode_pos(pts)
        assert enc.shape == (20, self.nerf.d_pos)

    def test_init_weights_keys(self):
        W = self.nerf.init_weights(hidden=32)
        for key in ["W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]:
            assert key in W, f"Відсутній ключ: {key}"

    def test_forward_shape(self):
        W = self.nerf.init_weights(hidden=32)
        pts  = np.random.rand(15, 3).astype(np.float32)
        dirs = np.random.rand(15, 3).astype(np.float32)
        out = self.nerf.forward(pts, dirs, W)
        assert out.shape == (15, 4)

    def test_sample_along_ray_shape(self):
        N = 5
        rays_o = np.zeros((N, 3), dtype=np.float32)
        rays_d = np.ones((N, 3), dtype=np.float32) / np.sqrt(3)
        pts, z_vals = self.nerf.sample_along_ray(rays_o, rays_d)
        assert pts.shape == (N, self.nerf.n_samples, 3)
        assert z_vals.shape == (N, self.nerf.n_samples)

    def test_volume_render_shapes(self):
        N = 5
        rgb_sigma = np.random.rand(N, self.nerf.n_samples, 4).astype(np.float32)
        z_vals = np.linspace(
            self.nerf.near, self.nerf.far, self.nerf.n_samples
        )[None].repeat(N, axis=0).astype(np.float32)
        rays_d = np.ones((N, 3), dtype=np.float32) / np.sqrt(3)
        rgb, depth, acc = self.nerf.volume_render(rgb_sigma, z_vals, rays_d)
        assert rgb.shape == (N, 3)
        assert depth.shape == (N,)
        assert acc.shape == (N,)

    def test_rgb_range(self):
        """Синтезований RGB має бути в [0, 1]."""
        N = 10
        W = self.nerf.init_weights(hidden=32)
        rgb_sigma = np.random.randn(N, self.nerf.n_samples, 4).astype(np.float32)
        z_vals = np.linspace(2.0, 6.0, self.nerf.n_samples)[None].repeat(N, axis=0).astype(np.float32)
        rays_d = np.ones((N, 3), dtype=np.float32) / np.sqrt(3)
        rgb, _, _ = self.nerf.volume_render(rgb_sigma, z_vals, rays_d)
        assert rgb.min() >= -1e-6
        assert rgb.max() <= 1.0 + 1e-6


# 5. Тести src/evaluation/metrics.py

class TestMetrics:
    def test_chamfer_identical_clouds(self):
        """Chamfer Distance однакових хмар = 0."""
        from src.evaluation.metrics import chamfer_distance
        pcd = _make_sphere_pcd(300)
        cd = chamfer_distance(pcd, pcd)
        assert cd == pytest.approx(0.0, abs=1e-6)

    def test_chamfer_positive_for_different(self):
        """Chamfer Distance > 0 для різних хмар."""
        from src.evaluation.metrics import chamfer_distance
        pcd1 = _make_sphere_pcd(300, seed=0)
        pcd2 = _make_sphere_pcd(300, seed=1)
        # Зміщуємо другу хмару
        pts = np.asarray(pcd2.points) + 1.0
        pcd2.points = o3d.utility.Vector3dVector(pts)
        cd = chamfer_distance(pcd1, pcd2)
        assert cd > 0.1

    def test_fscore_identical(self):
        """F-score однакових хмар = 100%."""
        from src.evaluation.metrics import accuracy_completeness_fscore
        pcd = _make_sphere_pcd(300)
        acc, comp, fs = accuracy_completeness_fscore(pcd, pcd, threshold=0.01)
        assert fs == pytest.approx(100.0, abs=0.1)

    def test_fscore_range(self):
        """F-score завжди в [0, 100]."""
        from src.evaluation.metrics import accuracy_completeness_fscore
        pcd1 = _make_sphere_pcd(300, seed=0)
        pcd2 = _make_sphere_pcd(300, seed=2)
        acc, comp, fs = accuracy_completeness_fscore(pcd1, pcd2, threshold=0.1)
        assert 0.0 <= acc  <= 100.0
        assert 0.0 <= comp <= 100.0
        assert 0.0 <= fs   <= 100.0

    def test_metrics_dataclass(self):
        from src.evaluation.metrics import ReconstructionMetrics
        m = ReconstructionMetrics(
            method_name="Test",
            chamfer_distance=0.5,
            f_score=85.0,
        )
        assert m.method_name == "Test"
        assert m.chamfer_distance == pytest.approx(0.5)
        assert m.num_points == 0  # default

    def test_save_metrics_csv(self, tmp_path):
        """CSV зберігається без помилок."""
        from src.evaluation.metrics import ReconstructionMetrics, save_metrics_csv
        results = [
            ReconstructionMetrics("SfM", 0.48, 82.4, 83.1, 82.7, 145.0, 2.1, 7000),
            ReconstructionMetrics("SGM", 0.35, 88.2, 88.2, 88.2, 12.0,  1.2, 8000),
        ]
        csv_path = str(tmp_path / "test_metrics.csv")
        save_metrics_csv(results, csv_path)
        assert Path(csv_path).exists()
        content = Path(csv_path).read_text(encoding="utf-8-sig")
        assert "SfM" in content
        assert "SGM" in content


# 6. Тести src/utils/io.py

class TestIO:
    def test_load_nonexistent_dir(self):
        from src.utils.io import load_image_paths
        paths = load_image_paths("/nonexistent/path/")
        assert paths == []

    def test_save_load_point_cloud(self, tmp_path):
        from src.utils.io import save_point_cloud, load_point_cloud
        pcd = _make_sphere_pcd(100)
        ply_path = str(tmp_path / "test.ply")
        save_point_cloud(pcd, ply_path)
        assert Path(ply_path).exists()
        loaded = load_point_cloud(ply_path)
        assert len(loaded.points) == pytest.approx(100, abs=5)

    def test_load_config(self, tmp_path):
        from src.utils.io import load_config
        yaml_content = "camera:\n  fx: 718.8\n  fy: 718.8\n"
        cfg_path = tmp_path / "test.yaml"
        cfg_path.write_text(yaml_content, encoding="utf-8")
        cfg = load_config(str(cfg_path))
        assert cfg["camera"]["fx"] == pytest.approx(718.8)


# 7. Тести src/fusion/tsdf.py

class TestTSDF:
    def test_create_intrinsic(self):
        from src.fusion.tsdf import create_intrinsic
        intr = create_intrinsic(383.4, 383.4, 319.6, 242.8, 640, 480)
        assert intr.width == 640
        assert intr.height == 480
        assert intr.intrinsic_matrix[0, 0] == pytest.approx(383.4)

    def test_integrate_and_extract(self):
        """TSDF інтегрує кадр без виключень."""
        import cv2
        from src.fusion.tsdf import TSDFReconstruction, create_intrinsic
        H, W = 120, 160
        intrinsic = create_intrinsic(100.0, 100.0, W/2, H/2, W, H)
        tsdf = TSDFReconstruction(voxel_size=0.01)
        color = np.random.randint(80, 200, (H, W, 3), dtype=np.uint8)
        depth = np.full((H, W), 500, dtype=np.uint16)   # 0.5 м
        pose  = np.eye(4, dtype=np.float64)
        tsdf.integrate_frame(color, depth, intrinsic, pose,
                             depth_scale=1000.0, depth_max=2.0)
        pcd = tsdf.extract_point_cloud()
        assert isinstance(pcd, o3d.geometry.PointCloud)


# Запуск напряму

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])