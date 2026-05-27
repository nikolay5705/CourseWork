"""
src/sfm/reconstruction.py
Incremental SfM пайплайн.

Сумісність: macOS Apple Silicon M2 Pro, Python 3.11.6, OpenCV 4.9.0, Open3D 0.18.0
"""

from __future__ import annotations
import cv2
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import List, Optional
import logging

from .features import extract_features, match_features
from .geometry import (
    estimate_camera_pose,
    triangulate_points,
    build_projection_matrix,
    load_camera_matrix,
)

logger = logging.getLogger(__name__)


def _load_images(image_paths: List[str]) -> List[np.ndarray]:
    """Завантажує зображення, пропускає відсутні файли."""
    images = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            logger.warning(f"Не вдалося завантажити: {p}")
        else:
            images.append(img)
    return images


def run_incremental_sfm(
    image_paths, K, detector="SIFT", ratio_thresh=0.75,
    nb_neighbors=20, std_ratio=2.0,
):
    import json, os

    images = _load_images(image_paths)
    if len(images) < 2:
        raise ValueError(f"Потрібно мінімум 2 зображення, знайдено: {len(images)}")

    logger.info(f"SfM: {len(images)} зображень, детектор={detector}")
    kps, descs = extract_features(images, detector=detector)

    # ── Найкраща початкова пара ──
    best_pair = (0, 1)
    best_inliers = 0
    for i in range(len(images)):
        for j in range(i + 1, min(i + 6, len(images))):
            if descs[i] is None or descs[j] is None: continue
            m = match_features(descs[i], descs[j], detector, ratio_thresh)
            if len(m) < 8: continue
            _, _, mask = estimate_camera_pose(kps[i], kps[j], m, K)
            n = int(mask.sum()) if len(mask) > 0 else 0
            if n > best_inliers:
                best_inliers = n
                best_pair = (i, j)

    i0, i1 = best_pair
    logger.info(f"Найкраща початкова пара: ({i0}, {i1}), inliers={best_inliers}")

    matches_01 = match_features(descs[i0], descs[i1], detector, ratio_thresh)
    R, t, mask = estimate_camera_pose(kps[i0], kps[i1], matches_01, K)
    if R is None:
        raise RuntimeError("Не вдалося відновити позу для початкової пари.")

    P0 = build_projection_matrix(K, np.eye(3), np.zeros((3, 1)))
    P1 = build_projection_matrix(K, R, t)
    pts = triangulate_points(kps[i0], kps[i1], matches_01, mask, P0, P1)

    all_points = []
    if len(pts) > 0:
        all_points.append(pts)
    logger.info(f"Початкова пара: {len(pts)} 3D-точок")

    # ── Словник поз: idx -> (R, t) ──
    pose_dict = {}
    pose_dict[i0] = (np.eye(3), np.zeros((3, 1)))
    pose_dict[i1] = (R.copy(), t.copy())

    forward = list(range(i1 + 1, len(images)))
    backward = list(range(i0 - 1, -1, -1))
    sequence = [(forward[k], forward[k-1] if k > 0 else i1)
                for k in range(len(forward))]
    sequence += [(backward[k], backward[k-1] if k > 0 else i0)
                 for k in range(len(backward))]

    prev_R_fwd = R.copy()
    prev_t_fwd = t.copy()
    prev_R_bwd = np.eye(3)
    prev_t_bwd = np.zeros((3, 1))

    for idx, (curr, prev_idx) in enumerate(sequence):
        is_backward = idx >= len(forward)
        pR = prev_R_bwd if is_backward else prev_R_fwd
        pt = prev_t_bwd if is_backward else prev_t_fwd

        m = match_features(descs[prev_idx], descs[curr], detector, ratio_thresh)
        R_new, t_new, mask_new = estimate_camera_pose(kps[prev_idx], kps[curr], m, K)
        if R_new is None:
            logger.warning(f"Пропуск зображення {curr}")
            continue

        R_chain = R_new @ pR
        t_chain = R_new @ pt + t_new

        P_prev = build_projection_matrix(K, pR, pt)
        P_curr = build_projection_matrix(K, R_chain, t_chain)
        pts_i = triangulate_points(kps[prev_idx], kps[curr], m, mask_new, P_prev, P_curr)

        if len(pts_i) > 0:
            all_points.append(pts_i)

        pose_dict[curr] = (R_chain.copy(), t_chain.copy())

        if is_backward:
            prev_R_bwd = R_chain
            prev_t_bwd = t_chain
        else:
            prev_R_fwd = R_chain
            prev_t_fwd = t_chain

        logger.info(f"Зображення {curr}: +{len(pts_i)} точок")

    # ── Зберігаємо пози у JSON ──
    os.makedirs("outputs/sfm", exist_ok=True)
    poses_data = {
        "K": K.tolist(),
        "image_paths": [str(p) for p in image_paths],
        "poses": []
    }
    for idx in sorted(pose_dict.keys()):
        R_i, t_i = pose_dict[idx]
        poses_data["poses"].append({
            "img_idx": idx,
            "path": str(image_paths[idx]),
            "R": R_i.tolist(),
            "t": t_i.flatten().tolist()
        })
    with open("outputs/sfm/poses.json", "w") as f:
        json.dump(poses_data, f, indent=2)
    logger.info(f"Пози збережено: outputs/sfm/poses.json ({len(poses_data['poses'])} камер)")

    # ── Збірка хмари ──
    if not all_points:
        return o3d.geometry.PointCloud()

    combined = np.vstack(all_points)

    colors_list = []
    for img, pts_chunk in zip(images, all_points):
        color = np.array([0.9, 0.85, 0.7])
        colors_list.append(np.tile(color, (len(pts_chunk), 1)))
    combined_colors = np.vstack(colors_list)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(
        np.clip(combined_colors, 0, 1).astype(np.float64)
    )

    if len(pcd.points) > nb_neighbors:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)

    logger.info(f"SfM завершено: {len(pcd.points)} точок")
    return pcd