from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, minimize

from .geometry import left_epipole_from_fundamental, orthobasis_perp, rank2_normalize_fundamental, skew
from .io import Camera


def _essential_cubic_residual(params: np.ndarray, Fs: np.ndarray) -> np.ndarray:
    fx = np.exp(params[0])
    fy = np.exp(params[1])
    cx, cy = params[2], params[3]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Es = K.T @ Fs @ K
    norms = np.linalg.norm(Es, axis=(1, 2), keepdims=True)
    Es = Es / np.maximum(norms, 1e-12)
    EEt = Es @ Es.transpose(0, 2, 1)
    tr = np.trace(EEt, axis1=1, axis2=2)[:, None, None]
    residual = 2.0 * EEt @ Es - tr * Es
    return residual.reshape(-1)


def estimate_full_k_traditional(Fs: list[np.ndarray], *, width: int, height: int, initial_K: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    Fs_np = np.stack([rank2_normalize_fundamental(F) for F in Fs], axis=0)
    if initial_K is None:
        f0 = float(max(width, height))
        params0 = np.array([np.log(f0), np.log(f0), width / 2.0, height / 2.0], dtype=np.float64)
    else:
        params0 = np.array([np.log(initial_K[0, 0]), np.log(initial_K[1, 1]), initial_K[0, 2], initial_K[1, 2]], dtype=np.float64)
    result = least_squares(
        _essential_cubic_residual,
        params0,
        args=(Fs_np,),
        method="lm",
        ftol=1e-8,
        xtol=1e-8,
        max_nfev=10000,
    )
    if not result.success:
        raise RuntimeError(f"trad-Kruppa LM failed: cost={result.cost:.3e}, nfev={result.nfev}")
    fx = float(np.exp(result.x[0]))
    fy = float(np.exp(result.x[1]))
    cx = float(result.x[2])
    cy = float(result.x[3])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    residual = _essential_cubic_residual(result.x, Fs_np)
    return K, float(np.sum(residual * residual) / residual.size)


def _omega(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array(
        [[fx * fx + cx * cx, cx * cy, cx], [cx * cy, fy * fy + cy * cy, cy], [cx, cy, 1.0]],
        dtype=np.float64,
    )


def _prepare(Fs: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    prepared = []
    for F_raw in Fs:
        F = rank2_normalize_fundamental(F_raw)
        if F is None:
            continue
        epipole = left_epipole_from_fundamental(F)
        prepared.append((F, orthobasis_perp(epipole), skew(epipole)))
    return prepared


def restricted_matrices(item: tuple[np.ndarray, np.ndarray, np.ndarray], *, fx: float, fy: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    F, basis, skew_epipole = item
    omega = _omega(fx, fy, cx, cy)
    left = basis.T @ (skew_epipole @ omega @ skew_epipole.T) @ basis
    right = basis.T @ (F @ omega @ F.T) @ basis
    return 0.5 * (left + left.T), 0.5 * (right + right.T)


def log_geig_ratio_residual(item: tuple[np.ndarray, np.ndarray, np.ndarray], *, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    left, right = restricted_matrices(item, fx=fx, fy=fy, cx=cx, cy=cy)
    values = np.linalg.eigvals(np.linalg.pinv(left, rcond=1e-12) @ right)
    if np.any(np.abs(values) < 1e-30) or np.any(~np.isfinite(values)):
        return np.full(3, 1e3, dtype=np.float64)
    return np.array(
        [np.log(abs(values[0])) - np.log(abs(values[1])), values[0].imag, values[1].imag],
        dtype=np.float64,
    )


def condition_scores(prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray]], *, fx: float, fy: float, center: np.ndarray) -> np.ndarray:
    scores = []
    eps = 1e-2
    for item in prepared:
        def residual(sample: np.ndarray) -> np.ndarray:
            return log_geig_ratio_residual(item, fx=fx, fy=fy, cx=float(sample[0]), cy=float(sample[1]))

        jac = np.column_stack(
            [
                (residual(center + np.array([eps, 0.0])) - residual(center - np.array([eps, 0.0]))) / (2.0 * eps),
                (residual(center + np.array([0.0, eps])) - residual(center - np.array([0.0, eps]))) / (2.0 * eps),
            ]
        )
        singular = np.linalg.svd(jac, compute_uv=False)
        scores.append(float(np.min(singular)))
    return np.maximum(np.asarray(scores, dtype=np.float64), 1e-12)


def solve_lgc_principal_point(
    Fs: list[np.ndarray],
    *,
    fx: float,
    fy: float,
    camera: Camera,
    top_k_min: int = 2,
    top_k_max: int = 4,
) -> dict:
    prepared = _prepare(Fs)
    center = np.array([camera.width / 2.0, camera.height / 2.0], dtype=np.float64)
    scores = condition_scores(prepared, fx=fx, fy=fy, center=center)
    top_count = max(top_k_min, min(top_k_max, len(prepared)))
    top_indices = np.argsort(scores)[-top_count:]
    selected = [prepared[i] for i in top_indices]
    starts = [
        center,
        np.array([camera.width * 0.45, camera.height * 0.45], dtype=np.float64),
        np.array([camera.width * 0.55, camera.height * 0.55], dtype=np.float64),
        np.array([camera.width * 0.45, camera.height * 0.55], dtype=np.float64),
        np.array([camera.width * 0.55, camera.height * 0.45], dtype=np.float64),
    ]

    def vector(sample: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [log_geig_ratio_residual(item, fx=fx, fy=fy, cx=float(sample[0]), cy=float(sample[1])) for item in selected]
        )

    def objective(sample: np.ndarray) -> float:
        residual = vector(sample)
        return float(np.sum(residual * residual))

    best: tuple[float, np.ndarray, bool, str] | None = None
    for start in starts:
        try:
            result = least_squares(
                vector,
                start,
                bounds=([-camera.width, -camera.height], [2.0 * camera.width, 2.0 * camera.height]),
                max_nfev=20000,
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
            candidate = (objective(result.x), np.asarray(result.x, dtype=np.float64), bool(result.success), "least_squares")
            if best is None or candidate[0] < best[0]:
                best = candidate
        except Exception:
            pass
        try:
            result = minimize(
                objective,
                start,
                method="Nelder-Mead",
                options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-14},
            )
            candidate = (float(result.fun), np.asarray(result.x, dtype=np.float64), bool(result.success), "nelder-mead")
            if best is None or candidate[0] < best[0]:
                best = candidate
        except Exception:
            pass
    if best is None:
        raise RuntimeError("LGC-Kruppa optimization failed from all starts.")
    value, point, success, solver = best
    return {
        "status": "ok",
        "cx_est": float(point[0]),
        "cy_est": float(point[1]),
        "objective_value": float(value),
        "optimizer_success": bool(success),
        "solver": solver,
        "num_pairs_total": len(prepared),
        "num_pairs_used": len(selected),
        "selected_indices": [int(i) for i in top_indices],
        "condition_scores": [float(v) for v in scores],
    }


def principal_errors(K_or_point: np.ndarray | tuple[float, float], K_gt: np.ndarray) -> dict[str, float]:
    if isinstance(K_or_point, np.ndarray) and K_or_point.shape == (3, 3):
        cx, cy = float(K_or_point[0, 2]), float(K_or_point[1, 2])
    else:
        cx, cy = float(K_or_point[0]), float(K_or_point[1])
    dx = cx - float(K_gt[0, 2])
    dy = cy - float(K_gt[1, 2])
    return {"dx_px": dx, "dy_px": dy, "pp_error_px": float(np.hypot(dx, dy))}
