from __future__ import annotations

import numpy as np


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def normalize_homogeneous(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-15:
        raise ValueError("Cannot normalize near-zero homogeneous vector.")
    return vector / norm


def rank2_normalize_fundamental(F: np.ndarray) -> np.ndarray | None:
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3) or not np.isfinite(F).all():
        return None
    try:
        u, s, vh = np.linalg.svd(F)
    except np.linalg.LinAlgError:
        return None
    s[-1] = 0.0
    F = u @ np.diag(s) @ vh
    norm = np.linalg.norm(F)
    if not np.isfinite(norm) or norm <= 1e-15:
        return None
    return F / norm


def left_epipole_from_fundamental(F: np.ndarray) -> np.ndarray:
    u, _, _ = np.linalg.svd(F)
    return normalize_homogeneous(u[:, -1])


def orthobasis_perp(vector: np.ndarray) -> np.ndarray:
    unit = normalize_homogeneous(vector)
    target_index = int(np.argmin(np.abs(unit)))
    target = np.zeros(3, dtype=np.float64)
    target[target_index] = 1.0
    sign = 1.0 if unit[target_index] >= 0.0 else -1.0
    reflector = unit - sign * target
    reflector_norm = float(np.linalg.norm(reflector))
    if reflector_norm <= 1e-12:
        return np.delete(np.eye(3, dtype=np.float64), target_index, axis=1)
    reflector /= reflector_norm
    householder = np.eye(3, dtype=np.float64) - 2.0 * np.outer(reflector, reflector)
    return np.delete(householder, target_index, axis=1)


def sampson_errors(points1: np.ndarray, points2: np.ndarray, F: np.ndarray) -> np.ndarray:
    ones = np.ones((points1.shape[0], 1), dtype=np.float64)
    x1 = np.concatenate([points1.astype(np.float64), ones], axis=1)
    x2 = np.concatenate([points2.astype(np.float64), ones], axis=1)
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    numerator = np.sum(x2 * Fx1, axis=1) ** 2
    denominator = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return numerator / np.maximum(denominator, 1e-30)
