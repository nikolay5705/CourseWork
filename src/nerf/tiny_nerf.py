"""
src/nerf/tiny_nerf.py
Демонстраційна реалізація NeRF на NumPy (без GPU/MPS).

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, NumPy 1.26.4

Примітка щодо прискорення на M2:
    Цей модуль використовує чистий NumPy і автоматично використовує
    Apple Accelerate BLAS (векторні операції через NEON/AMX на M2).
    Для повноцінного NeRF з MPS-прискоренням встанови torch:
        pip install torch==2.2.2
    та використовуй nerfstudio: https://docs.nerf.studio
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class TinyNeRF:
    """
    Мінімальна реалізація Neural Radiance Fields (NumPy).

    Демонструє три ключові концепції методу:
      1. Positional Encoding: γ(p) перетворює координати у простір вищої частоти
      2. MLP: апроксимує функцію (x,y,z,θ,φ) -> (R,G,B,σ)
      3. Volume Rendering: інтегрування кольору та щільності вздовж променя

    Для реального навчання на сценах рекомендується nerfstudio або instant-ngp.
    """

    def __init__(
        self,
        n_samples: int = 64,
        near: float = 2.0,
        far: float = 6.0,
        pos_enc_L: int = 10,
        dir_enc_L: int = 4,
    ) -> None:
        """
        Args:
            n_samples:  кількість точок вибірки вздовж кожного променя
            near, far:  межі площин відтинання (одиниці сцени)
            pos_enc_L:  рівні positional encoding для координат (рекомендовано 10)
            dir_enc_L:  рівні positional encoding для напрямку (рекомендовано 4)
        """
        self.n_samples = n_samples
        self.near = near
        self.far = far
        self.pos_enc_L = pos_enc_L
        self.dir_enc_L = dir_enc_L

        # Розмірності вхідних векторів
        self.d_pos = 3 + 3 * 2 * pos_enc_L  # 3 + 60 = 63 при L=10
        self.d_dir = 3 + 3 * 2 * dir_enc_L  # 3 + 24 = 27 при L=4

    # -------------------------------------------------------------------
    # 1. Positional Encoding
    # -------------------------------------------------------------------

    def positional_encoding(self, x: np.ndarray, L: int) -> np.ndarray:
        """
        Кодування координат у простір вищої частоти:
        γ(p) = (sin(2^0·π·p), cos(2^0·π·p), ..., sin(2^{L-1}·π·p), cos(2^{L-1}·π·p))

        Args:
            x: вхідний масив (..., D)
            L: кількість рівнів кодування

        Returns:
            Закодований масив (..., D * 2L)

        Note (NumPy/M2):
            np.sin/cos використовують векторні NEON-інструкції через Accelerate.
        """
        enc_list = []
        for i in range(L):
            freq = (2.0 ** i) * np.pi
            enc_list.append(np.sin(freq * x))
            enc_list.append(np.cos(freq * x))
        return np.concatenate(enc_list, axis=-1)

    def encode_pos(self, pts: np.ndarray) -> np.ndarray:
        """Кодує 3D-координати: (N,3) -> (N, d_pos)."""
        enc = self.positional_encoding(pts, self.pos_enc_L)
        return np.concatenate([pts, enc], axis=-1)

    def encode_dir(self, dirs: np.ndarray) -> np.ndarray:
        """Кодує напрямки: (N,3) -> (N, d_dir)."""
        enc = self.positional_encoding(dirs, self.dir_enc_L)
        return np.concatenate([dirs, enc], axis=-1)

    # -------------------------------------------------------------------
    # 2. Генерація променів
    # -------------------------------------------------------------------

    def get_rays(
        self,
        H: int,
        W: int,
        focal: float,
        c2w: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Генерує початкові точки та напрямки для кожного пікселя.

        Args:
            H, W:   висота та ширина зображення
            focal:  фокусна відстань (пікселі)
            c2w:    матриця camera-to-world (4x4)

        Returns:
            rays_o: (H, W, 3) - початкові точки
            rays_d: (H, W, 3) - нормалізовані напрямки
        """
        # Сітка пікселів
        j_grid, i_grid = np.meshgrid(
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )
        # Напрямки у системі координат камери
        dirs = np.stack([
            (i_grid - W * 0.5) / focal,
            -(j_grid - H * 0.5) / focal,
            -np.ones((H, W), dtype=np.float32),
        ], axis=-1)  # (H, W, 3)

        # Поворот у світові координати: dirs @ R^T
        rays_d = (dirs @ c2w[:3, :3].T).astype(np.float32)
        # Нормалізація
        norm = np.linalg.norm(rays_d, axis=-1, keepdims=True)
        rays_d = rays_d / (norm + 1e-8)

        rays_o = np.broadcast_to(c2w[:3, 3].astype(np.float32), rays_d.shape)
        return rays_o, rays_d

    # -------------------------------------------------------------------
    # 3. Стратифікована вибірка вздовж променів
    # -------------------------------------------------------------------

    def sample_along_ray(
        self,
        rays_o: np.ndarray,
        rays_d: np.ndarray,
        stratified: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Стратифікована вибірка N точок між near та far для кожного променя.

        Args:
            rays_o:    початкові точки (N, 3)
            rays_d:    напрямки (N, 3)
            stratified: додавати рівномірний шум у кожен інтервал

        Returns:
            pts:    (N, n_samples, 3) - 3D-координати точок
            z_vals: (N, n_samples) - глибини вздовж променя
        """
        N = rays_o.shape[0]

        # Рівномірна сітка від near до far
        t_lin = np.linspace(0.0, 1.0, self.n_samples, dtype=np.float32)
        z_vals = self.near * (1.0 - t_lin) + self.far * t_lin  # (n_samples,)
        z_vals = np.broadcast_to(z_vals, (N, self.n_samples)).copy()

        if stratified:
            # Рандомізований зсув у кожному інтервалі
            mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
            lo = np.concatenate([z_vals[:, :1], mids], axis=-1)
            hi = np.concatenate([mids, z_vals[:, -1:]], axis=-1)
            rand = np.random.rand(N, self.n_samples).astype(np.float32)
            z_vals = lo + (hi - lo) * rand

        # pts[i, j] = rays_o[i] + z_vals[i, j] * rays_d[i]
        pts = (
            rays_o[:, None, :] +          # (N, 1, 3)
            rays_d[:, None, :] *           # (N, 1, 3)
            z_vals[:, :, None]             # (N, n_samples, 1)
        )  # -> (N, n_samples, 3)

        return pts, z_vals

    # -------------------------------------------------------------------
    # 4. Volume Rendering
    # -------------------------------------------------------------------

    def volume_render(
        self,
        rgb_sigma: np.ndarray,
        z_vals: np.ndarray,
        rays_d: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Класичне рівняння об'ємного рендерингу (Max, 1995):
        C(r) = ∫_{near}^{far} T(t) · σ(r(t)) · c(r(t), d) dt
        T(t) = exp(-∫_{near}^{t} σ(r(s)) ds)

        Args:
            rgb_sigma: (N, n_samples, 4) - RGB (перші 3) + щільність σ (4-й)
            z_vals:    (N, n_samples) - глибини вибірок
            rays_d:    (N, 3) - напрямки (для обчислення реальних відстаней)

        Returns:
            rgb_map:   (N, 3) - синтезований колір
            depth_map: (N,)   - очікувана глибина
            acc_map:   (N,)   - накопичена непрозорість
        """
        # Активаційні функції
        rgb = 1.0 / (1.0 + np.exp(-rgb_sigma[..., :3]))  # sigmoid -> [0,1]
        sigma = np.maximum(rgb_sigma[..., 3], 0.0)        # ReLU -> [0, +inf)

        # Відстані між сусідніми вибірками (в одиницях сцени)
        dists = np.concatenate([
            z_vals[:, 1:] - z_vals[:, :-1],
            np.full_like(z_vals[:, :1], 1e10),  # "нескінченна" остання відстань
        ], axis=-1)  # (N, n_samples)

        # Множимо на норму напрямку (якщо rays_d не нормалізований)
        ray_norms = np.linalg.norm(rays_d, axis=-1, keepdims=True)  # (N, 1)
        dists = dists * ray_norms  # (N, n_samples)

        # Alpha = 1 - exp(-σ * Δt)
        alpha = 1.0 - np.exp(-sigma * dists)  # (N, n_samples)

        # Прозорість T(t) = Π_{j<i} (1 - alpha_j)
        # cumprod з зсувом: T_1 = 1, T_i = Π_{j=1}^{i-1} (1 - alpha_j)
        T = np.cumprod(
            np.concatenate([
                np.ones_like(alpha[:, :1]),
                1.0 - alpha[:, :-1] + 1e-10,
            ], axis=-1),
            axis=-1,
        )  # (N, n_samples)

        # Ваги w_i = T_i * alpha_i
        weights = T * alpha  # (N, n_samples)

        # Синтез кольору та глибини
        rgb_map   = np.sum(weights[..., None] * rgb, axis=-2)   # (N, 3)
        depth_map = np.sum(weights * z_vals, axis=-1)            # (N,)
        acc_map   = np.sum(weights, axis=-1)                     # (N,)

        return rgb_map, depth_map, acc_map

    # -------------------------------------------------------------------
    # 5. MLP (NumPy, без фреймворків)
    # -------------------------------------------------------------------

    def init_weights(self, hidden: int = 256) -> Dict[str, np.ndarray]:
        """
        Xavier-ініціалізація ваг MLP.

        Архітектура:
          Input (d_pos) -> Linear(hidden) -> ReLU
                        -> Linear(hidden) -> ReLU
                        -> Linear(hidden) -> ReLU
          Concat(hidden, d_dir) -> Linear(hidden) -> ReLU
                               -> Linear(4)  [RGB + sigma]

        Args:
            hidden: розмір прихованого шару (64..256)

        Returns:
            Словник ваг {'W0','b0', ..., 'W4','b4'}
        """
        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            return np.random.randn(fan_in, fan_out).astype(np.float32) * scale

        return {
            "W0": xavier(self.d_pos, hidden),          "b0": np.zeros(hidden, np.float32),
            "W1": xavier(hidden, hidden),               "b1": np.zeros(hidden, np.float32),
            "W2": xavier(hidden, hidden),               "b2": np.zeros(hidden, np.float32),
            "W3": xavier(hidden + self.d_dir, hidden),  "b3": np.zeros(hidden, np.float32),
            "W4": xavier(hidden, 4),                    "b4": np.zeros(4, np.float32),
        }

    def forward(
        self,
        pts: np.ndarray,
        dirs: np.ndarray,
        weights: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Прямий прохід MLP.

        Args:
            pts:     3D-координати (N, 3)
            dirs:    напрямки (N, 3)
            weights: словник ваг від init_weights()

        Returns:
            (N, 4): перші 3 - логіти RGB, 4-й - логіт щільності σ
        """
        relu = lambda x: np.maximum(0.0, x, dtype=np.float32)

        # Кодування
        x_pos = self.encode_pos(pts.astype(np.float32))   # (N, d_pos)
        x_dir = self.encode_dir(dirs.astype(np.float32))  # (N, d_dir)

        # Блок позиції
        x = relu(x_pos @ weights["W0"] + weights["b0"])
        x = relu(x @ weights["W1"] + weights["b1"])
        x = relu(x @ weights["W2"] + weights["b2"])

        # Конкатенація з напрямком
        x = np.concatenate([x, x_dir], axis=-1)
        x = relu(x @ weights["W3"] + weights["b3"])

        # Вихідний шар (без активації - sigmoid/relu застосовується у volume_render)
        return x @ weights["W4"] + weights["b4"]