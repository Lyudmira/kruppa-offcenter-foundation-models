from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .io import Camera, load_fisheye_meta, read_bgr, write_bgr, write_camera_txt


def project_fisheye(K: np.ndarray, D: np.ndarray, xy: np.ndarray) -> np.ndarray:
    pts3 = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy), dtype=np.float64)]).reshape(-1, 1, 3)
    uv, _ = cv2.fisheye.projectPoints(pts3, np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)


def valid_xy(K: np.ndarray, D: np.ndarray, width: int, height: int, xy: np.ndarray) -> np.ndarray:
    uv = project_fisheye(K, D, xy)
    return (
        np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] <= width - 1.0)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] <= height - 1.0)
    )


def find_search_box(K: np.ndarray, D: np.ndarray, width: int, height: int, *, angles: int = 720, max_radius: float = 20.0) -> tuple[float, float, float, float]:
    radii = []
    for angle in np.linspace(0.0, 2.0 * math.pi, angles, endpoint=False):
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
        lo, hi = 0.0, 1.0
        while hi < max_radius and bool(valid_xy(K, D, width, height, (direction * hi).reshape(1, 2))[0]):
            lo, hi = hi, hi * 2.0
        hi = min(hi, max_radius)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if bool(valid_xy(K, D, width, height, (direction * mid).reshape(1, 2))[0]):
                lo = mid
            else:
                hi = mid
        radii.append(direction * lo)
    pts = np.asarray(radii)
    pad = 0.05
    return (
        float(pts[:, 0].min() - pad),
        float(pts[:, 0].max() + pad),
        float(pts[:, 1].min() - pad),
        float(pts[:, 1].max() + pad),
    )


def largest_rect(mask: np.ndarray) -> dict[str, int]:
    h, w = mask.shape
    hist = np.zeros(w, dtype=np.int32)
    best = {"x": 0, "y": 0, "width": 0, "height": 0, "area": 0}
    for y in range(h):
        row = mask[y].astype(np.uint8)
        hist += row
        hist[row == 0] = 0
        stack: list[tuple[int, int]] = []
        for i in range(w + 1):
            cur = int(hist[i]) if i < w else 0
            start = i
            while stack and stack[-1][1] > cur:
                x0, hh = stack.pop()
                area = hh * (i - x0)
                if area > best["area"]:
                    best = {"x": x0, "y": y - hh + 1, "width": i - x0, "height": hh, "area": area}
                start = x0
            stack.append((start, cur))
    return {key: int(value) for key, value in best.items()}


def central_component(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    cx = int(np.argmin(np.abs(xs)))
    cy = int(np.argmin(np.abs(ys)))
    if not mask[cy, cx]:
        valid = np.argwhere(mask)
        if len(valid) == 0:
            return mask
        distances = (valid[:, 1] - cx) ** 2 + (valid[:, 0] - cy) ** 2
        cy, cx = valid[int(np.argmin(distances))]
    out = np.zeros_like(mask, dtype=bool)
    queue: deque[tuple[int, int]] = deque([(cy, cx)])
    out[cy, cx] = True
    while queue:
        y, x = queue.popleft()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not out[yy, xx]:
                out[yy, xx] = True
                queue.append((yy, xx))
    return out


def infer_largest_valid_rect(meta_path: Path, *, grid_width: int = 1800, angles: int = 720, max_radius: float = 20.0, margin: int = 0) -> tuple[Camera, dict]:
    K, D, width, height = load_fisheye_meta(meta_path)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    xmin, xmax, ymin, ymax = find_search_box(K, D, width, height, angles=angles, max_radius=max_radius)
    aspect = (ymax - ymin) / max(xmax - xmin, 1e-12)
    grid_h = max(2, int(round(grid_width * aspect)))
    xs = np.linspace(xmin, xmax, grid_width)
    ys = np.linspace(ymin, ymax, grid_h)
    xx, yy = np.meshgrid(xs, ys)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    valid = valid_xy(K, D, width, height, xy).reshape(grid_h, grid_width)
    valid = central_component(valid, xs, ys)
    rect = largest_rect(valid.astype(np.uint8))
    x0, y0, rw, rh = rect["x"], rect["y"], rect["width"], rect["height"]
    dx = (xmax - xmin) / (grid_width - 1)
    dy = (ymax - ymin) / (grid_h - 1)
    rxmin = xmin + x0 * dx
    rxmax = xmin + (x0 + rw - 1) * dx
    rymin = ymin + y0 * dy
    rymax = ymin + (y0 + rh - 1) * dy
    out_w = int(math.floor((rxmax - rxmin) * fx)) + 1 + 2 * margin
    out_h = int(math.floor((rymax - rymin) * fy)) + 1 + 2 * margin
    camera = Camera(out_w, out_h, fx, fy, -rxmin * fx + margin, -rymin * fy + margin)
    info = {
        "meta": str(meta_path),
        "input_size": [width, height],
        "K": K.tolist(),
        "D": D.ravel().tolist(),
        "search_box_normalized_xy": [xmin, xmax, ymin, ymax],
        "grid_size": [grid_width, grid_h],
        "max_rect_grid_xywh": [x0, y0, rw, rh],
        "max_rect_normalized_xyxy": [rxmin, rymin, rxmax, rymax],
        "target_camera": camera.to_json(),
    }
    return camera, info


def rectify_images(
    *,
    meta_path: Path,
    input_images: list[Path],
    out_dir: Path,
    method: str,
    target_camera: Camera | None = None,
    tinysr_x4_dir: Path | None = None,
    grid_width: int = 1800,
    jpeg_quality: int = 95,
) -> tuple[Camera, dict]:
    if target_camera is None:
        target_camera, info = infer_largest_valid_rect(meta_path, grid_width=grid_width)
    else:
        K, D, width, height = load_fisheye_meta(meta_path)
        info = {"meta": str(meta_path), "input_size": [width, height], "K": K.tolist(), "D": D.ravel().tolist(), "target_camera": target_camera.to_json()}
    K, D, width, height = load_fisheye_meta(meta_path)
    images_dir = out_dir / "images"
    json_dir = out_dir / "json"
    for directory in (images_dir, json_dir, out_dir / "sparse"):
        directory.mkdir(parents=True, exist_ok=True)
    write_camera_txt(out_dir / "sparse" / "cameras.txt", target_camera)

    interpolation = {
        "linear": cv2.INTER_LINEAR,
        "lanczos4": cv2.INTER_LANCZOS4,
        "tinysr_x4_prewarp_lanczos4_area_x1": cv2.INTER_LANCZOS4,
    }[method]
    scale = 4 if method == "tinysr_x4_prewarp_lanczos4_area_x1" else 1
    K_source = K.copy()
    K_target = target_camera.K.copy()
    out_size = (target_camera.width, target_camera.height)
    if scale != 1:
        if tinysr_x4_dir is None:
            raise ValueError("tinysr_x4_prewarp_lanczos4_area_x1 requires --tinysr-x4-dir or generated x4 images.")
        K_source[:2, :] *= scale
        K_target[:2, :] *= scale
        out_size = (target_camera.width * scale, target_camera.height * scale)
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(K_source, D, np.eye(3), K_target, out_size, cv2.CV_32FC1)

    outputs = []
    for idx, image_path in enumerate(input_images):
        source_path = image_path
        if scale != 1:
            candidate = tinysr_x4_dir / image_path.name
            if not candidate.exists():
                candidate = tinysr_x4_dir / f"{idx:08d}{image_path.suffix.lower()}"
            if not candidate.exists():
                raise FileNotFoundError(f"Missing TinySR x4 image for {image_path}: {candidate}")
            source_path = candidate
        image = read_bgr(source_path)
        rectified = cv2.remap(image, map_x, map_y, interpolation=interpolation, borderMode=cv2.BORDER_CONSTANT)
        if scale != 1:
            rectified_x4_dir = out_dir / "rectilinear_x4"
            write_bgr(rectified_x4_dir / f"{idx:08d}.jpeg", rectified, jpeg_quality=jpeg_quality)
            rectified = cv2.resize(rectified, (target_camera.width, target_camera.height), interpolation=cv2.INTER_AREA)
        out_path = images_dir / f"{idx:08d}.jpeg"
        write_bgr(out_path, rectified, jpeg_quality=jpeg_quality)
        record = {"index": idx, "source_image": str(image_path), "input_used": str(source_path), "output": str(out_path)}
        outputs.append(record)
        (json_dir / f"{idx:08d}.json").write_text(json.dumps({**info, "method": method, **record}, indent=2), encoding="utf-8")

    summary = {**info, "method": method, "num_images": len(outputs), "outputs": outputs}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target_camera, summary
