from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def to_colmap_line(self, camera_id: int = 1) -> str:
        return f"{camera_id} PINHOLE {self.width} {self.height} {self.fx} {self.fy} {self.cx} {self.cy}\n"

    def to_json(self) -> dict[str, float | int | list[list[float]]]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "K": self.K.tolist(),
        }


def collect_images(image_dir: Path, *, recursive: bool = False, limit: int = 0) -> list[Path]:
    paths = image_dir.rglob("*") if recursive else image_dir.glob("*")
    images = sorted(path for path in paths if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    return images[:limit] if limit > 0 else images


def read_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = array.shape[:2]
    cropped_height = height - (height % 8)
    cropped_width = width - (width % 8)
    if cropped_height != height or cropped_width != width:
        array = array[:cropped_height, :cropped_width]
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def write_bgr(path: Path, image: np.ndarray, *, jpeg_quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)] if path.suffix.lower() in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(path), image, params):
        raise RuntimeError(f"Failed to write image: {path}")


def load_fisheye_meta(meta_path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    intr = meta["calibration"]["intrinsics"]
    if intr.get("camera_type") != "OpenCVFisheye":
        raise ValueError(f"Expected OpenCVFisheye, got {intr.get('camera_type')!r}")
    K = np.asarray(intr["camera_matrix"], dtype=np.float64).reshape(3, 3)
    D = np.asarray(intr["distortion_coeffs"], dtype=np.float64).reshape(4, 1)
    return K, D, int(intr["width"]), int(intr["height"])


def write_camera_txt(path: Path, camera: Camera, *, camera_id: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(camera.to_colmap_line(camera_id), encoding="utf-8")
