"""Ablation variants for KPPS backend: residual functions and aggregation methods.

These are NOT part of the production KPPS path (which is fixed to
log_geig_ratio + condition_aware_selection). They exist solely to reproduce,
on correctly-constructed datasets (fisheye -> largest-valid-rect, GT from the
rectification itself), the backend-selection ablation that motivates the
production choice.

Residual variants and aggregation methods mirror the historical sweep, but are
meant to be run on wide-aspect fisheye data only.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .kruppa import _prepare, restricted_matrices

RESIDUAL_TYPES = (
    "raw_minors",
    "normalized_minors",
    "normalized_matrix_diff",
    "generalized_eig",
    "whitened_isotropy",
    "log_geig_ratio",
)

AGGREGATION_METHODS = (
    "equal_weight",
    "robust_loss",
    "pair_reweight",
    "condition_aware_selection",
    "pareto_scoring",
)


def _raw_minors(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.array(
        [
            left[0, 0] * right[0, 1] - left[0, 1] * right[0, 0],
            left[0, 0] * right[1, 1] - left[1, 1] * right[0, 0],
            left[0, 1] * right[1, 1] - left[1, 1] * right[0, 1],
        ],
        dtype=np.float64,
    )


def _invsqrt2(matrix: np.ndarray) -> np.ndarray | None:
    eigvals, eigvecs = np.linalg.eigh(matrix)
    if np.min(np.abs(eigvals)) < 1e-18 or not np.isfinite(eigvals).all():
        return None
    return eigvecs @ np.diag(1.0 / np.sqrt(np.abs(eigvals))) @ eigvecs.T


def pair_residual(item, *, residual_type: str, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Compute one frame-pair residual for a given residual variant.

    Mirrors the historical residual sweep so that the same six variants can be
    compared on wide-aspect fisheye data.
    """
    left, right = restricted_matrices(item, fx=fx, fy=fy, cx=cx, cy=cy)

    if residual_type == "raw_minors":
        return _raw_minors(left, right)

    if residual_type == "normalized_minors":
        denom = max(np.linalg.norm(left) * np.linalg.norm(right), 1e-30)
        return _raw_minors(left, right) / denom

    if residual_type == "normalized_matrix_diff":
        n_left = np.linalg.norm(left)
        n_right = np.linalg.norm(right)
        if n_left < 1e-30 or n_right < 1e-30:
            return np.full(4, 1e3, dtype=np.float64)
        a = (left / n_left - right / n_right).reshape(-1)
        b = (left / n_left + right / n_right).reshape(-1)
        return a if np.dot(a, a) <= np.dot(b, b) else b

    if residual_type == "generalized_eig":
        matrix = np.linalg.pinv(left, rcond=1e-12) @ right
        trace = np.trace(matrix)
        det = np.linalg.det(matrix)
        denom = max(abs(trace), np.sqrt(abs(det)) + 1e-30, 1e-30)
        return np.array([(trace * trace - 4.0 * det) / (denom * denom)], dtype=np.float64)

    if residual_type == "whitened_isotropy":
        left_invsqrt = _invsqrt2(left)
        if left_invsqrt is None:
            return np.full(3, 1e3, dtype=np.float64)
        whitened = left_invsqrt @ right @ left_invsqrt
        scale = max(np.linalg.norm(whitened), 1e-30)
        iso = (whitened - 0.5 * np.trace(whitened) * np.eye(2)) / scale
        return np.array([iso[0, 0], iso[0, 1], iso[1, 1]], dtype=np.float64)

    if residual_type == "log_geig_ratio":
        values = np.linalg.eigvals(np.linalg.pinv(left, rcond=1e-12) @ right)
        if np.any(np.abs(values) < 1e-30) or np.any(~np.isfinite(values)):
            return np.full(3, 1e3, dtype=np.float64)
        return np.array(
            [
                np.log(abs(values[0])) - np.log(abs(values[1])),
                values[0].imag,
                values[1].imag,
            ],
            dtype=np.float64,
        )

    raise ValueError(f"Unknown residual type: {residual_type}")



def _residual_vector(prepared, *, residual_type, fx, fy, weights, cx, cy):
    parts = []
    for weight, item in zip(weights, prepared):
        r = pair_residual(item, residual_type=residual_type, fx=fx, fy=fy, cx=cx, cy=cy)
        parts.append(np.sqrt(max(float(weight), 0.0)) * r)
    return np.concatenate(parts)


def _pair_weights(pair_stats):
    weights = []
    for stats in pair_stats:
        inlier_ratio = float(stats.get("inlier_ratio", 0.0))
        inliers = float(stats.get("num_inliers", 0.0))
        weights.append(max(inlier_ratio, 1e-3) * np.sqrt(max(inliers, 1.0)))
    arr = np.asarray(weights, dtype=np.float64)
    return arr / max(float(np.mean(arr)), 1e-12)


def _condition_weights(prepared, *, residual_type, fx, fy, center):
    raw = []
    eps = 1e-2
    for item in prepared:
        def residual(sample):
            return pair_residual(item, residual_type=residual_type, fx=fx, fy=fy,
                                 cx=float(sample[0]), cy=float(sample[1]))
        jac = np.column_stack([
            (residual(center + [eps, 0.0]) - residual(center - [eps, 0.0])) / (2.0 * eps),
            (residual(center + [0.0, eps]) - residual(center - [0.0, eps])) / (2.0 * eps),
        ])
        raw.append(float(np.min(np.linalg.svd(jac, compute_uv=False))))
    weights = np.maximum(np.asarray(raw, dtype=np.float64), 1e-12)
    return weights / max(float(np.mean(weights)), 1e-12)


def _solve(prepared, *, residual_type, fx, fy, image_size, weights, method, starts):
    from scipy.optimize import least_squares, minimize
    width, height = image_size

    def vector(sample):
        return _residual_vector(prepared, residual_type=residual_type, fx=fx, fy=fy,
                                weights=weights, cx=float(sample[0]), cy=float(sample[1]))

    def objective(sample):
        r = vector(sample)
        return float(np.sum(r * r))

    best = None
    for start in starts:
        try:
            loss = "cauchy" if method == "robust_loss" else "linear"
            res = least_squares(vector, start, bounds=([-width, -height], [2.0 * width, 2.0 * height]),
                                loss=loss, f_scale=0.05, max_nfev=20000, xtol=1e-12, ftol=1e-12, gtol=1e-12)
            cand = (objective(res.x), np.asarray(res.x, dtype=np.float64), bool(res.success), f"least_squares:{loss}")
            if best is None or cand[0] < best[0]:
                best = cand
        except Exception:
            pass
        try:
            res = minimize(objective, start, method="Nelder-Mead",
                           options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-14})
            cand = (float(res.fun), np.asarray(res.x, dtype=np.float64), bool(res.success), "nelder-mead")
            if best is None or cand[0] < best[0]:
                best = cand
        except Exception:
            pass
    if best is None:
        return {"status": "failed"}
    obj, point, success, solver = best
    return {"status": "ok", "cx_est": float(point[0]), "cy_est": float(point[1]),
            "objective_value": float(obj), "optimizer_success": success, "solver": solver}


def _solve_grid_cell(args):
    residual_type, method, method_prepared, weights, solver_method, fx, fy, image_size, starts = args
    result = _solve(
        method_prepared,
        residual_type=residual_type,
        fx=fx,
        fy=fy,
        image_size=image_size,
        weights=weights,
        method=solver_method,
        starts=starts,
    )
    result["num_pairs_used"] = len(method_prepared)
    return residual_type, method, result


def solve_grid(
    Fs,
    pair_stats,
    *,
    fx,
    fy,
    camera,
    residual_types=RESIDUAL_TYPES,
    aggregation_methods=AGGREGATION_METHODS,
    workers: int = 1,
):
    """Run the full residual x aggregation grid for backend ablation on one (formation, estimator) set of Fs."""
    prepared = _prepare(Fs)
    center = np.array([camera.width / 2.0, camera.height / 2.0], dtype=np.float64)
    starts = [
        center,
        np.array([camera.width * 0.45, camera.height * 0.45], dtype=np.float64),
        np.array([camera.width * 0.55, camera.height * 0.55], dtype=np.float64),
        np.array([camera.width * 0.45, camera.height * 0.55], dtype=np.float64),
        np.array([camera.width * 0.55, camera.height * 0.45], dtype=np.float64),
    ]
    quality = _pair_weights(pair_stats)
    outputs = {}
    tasks = []
    for residual_type in residual_types:
        condition = _condition_weights(prepared, residual_type=residual_type, fx=fx, fy=fy, center=center)
        top_count = max(2, min(4, len(Fs)))
        top_indices = np.argsort(condition)[-top_count:]
        method_inputs = {
            "equal_weight": (prepared, np.ones(len(Fs)), "equal_weight"),
            "robust_loss": (prepared, np.ones(len(Fs)), "robust_loss"),
            "pair_reweight": (prepared, quality, "pair_reweight"),
            "condition_aware_selection": ([prepared[i] for i in top_indices], np.ones(len(top_indices)), "condition_aware_selection"),
            "pareto_scoring": (prepared, np.sqrt(quality * condition), "pareto_scoring"),
        }
        outputs[residual_type] = {}
        for method in aggregation_methods:
            mp, weights, solver_method = method_inputs[method]
            tasks.append((
                residual_type,
                method,
                mp,
                weights,
                solver_method,
                fx,
                fy,
                (camera.width, camera.height),
                starts,
            ))
    if workers <= 1:
        for task in tasks:
            residual_type, method, result = _solve_grid_cell(task)
            outputs[residual_type][method] = result
    else:
        max_workers = max(1, min(int(workers), len(tasks)))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_solve_grid_cell, task) for task in tasks]
            for future in as_completed(futures):
                residual_type, method, result = future.result()
                outputs[residual_type][method] = result
    return outputs
