#!/usr/bin/env python3
"""Build kitti360-style cropped pinhole datasets from circular-fisheye indoor scenes.

Pipeline per scene (matches the KITTI360 construction order):
  1. take a CONTIGUOUS 16-frame clip from the middle of the sequence
     (avoid first/last 15%; streaming-style consecutive frames)
  2. undistort each to a WIDE-FLAT pinhole  (HFOV ~120 deg, VFOV ~80 deg)
     -- principal point at image centre, single focal length
  3. crop one side (left or right) by a per-scene fixed-seed fraction in [0.10, 0.30]
     -- this shifts the principal point off-centre; the shift is the GT
  4. emit skip_rect layout:  images/  +  camera.txt (GT PINHOLE)  +  meta.json

No TinySR. No largest-valid-rectangle. Plain fisheye->pinhole undistort then crop,
which is exactly the KITTI360 recipe applied to native fisheye input.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

SRC_ROOT = Path("/path/to/indoors")
DST_ROOT = Path("outputs/indoors_cropped")
N_FRAMES = 16
HFOV_DEG = 120.0
VFOV_DEG = 80.0
TARGET_WIDTH = 2400          # FullCircle (2880 src); OpenLORIS scaled down below
CROP_MIN, CROP_MAX = 0.10, 0.30

# Bump RESEED to re-roll ALL per-scene random choices (clip start + crop) while
# keeping everything reproducible. Same RESEED -> identical output.
RESEED = "v2"


def name_hash(name: str) -> int:
    """Stable 32-bit hash of (scene name + RESEED)."""
    h = 0
    for ch in name + RESEED:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h


# Per-scene deterministic crop: (side, fraction). Seeded by scene name so each
# "camera" obeys one fixed crop, varied across scenes to cover the offset range.
def scene_crop(name: str) -> tuple[str, float]:
    h = name_hash(name)
    side = "left" if (h & 1) else "right"
    frac = CROP_MIN + (CROP_MAX - CROP_MIN) * (((h >> 1) % 1000) / 999.0)
    return side, frac


def undistort_params(src_w: int, src_h: int, target_w: int):
    """Wide-flat pinhole intrinsics for the undistorted output."""
    ow = target_w
    f = (ow / 2) / np.tan(np.radians(HFOV_DEG / 2))
    oh = int(round(2 * f * np.tan(np.radians(VFOV_DEG / 2))))
    Knew = np.array([[f, 0, ow / 2], [0, f, oh / 2], [0, 0, 1]], dtype=np.float64)
    return Knew, ow, oh, f


def process_scene(name: str, src_dir: Path):
    meta = json.load(open(src_dir / "camMeta.json"))
    intr = meta["calibration"]["intrinsics"]
    K = np.array(intr["camera_matrix"], dtype=np.float64).reshape(3, 3)
    D = np.array(intr["distortion_coeffs"], dtype=np.float64).reshape(4, 1)
    src_w, src_h = intr["width"], intr["height"]

    frames = sorted((src_dir / "images").glob("*.png"))
    if len(frames) < N_FRAMES:
        print(f"  [skip] {name}: only {len(frames)} frames")
        return
    n = len(frames)
    if name.startswith("openloris"):
        # OpenLORIS: slow motion -> consecutive frames have near-zero baseline.
        # Sample UNIFORMLY: take one frame every (total/16), 16 frames total,
        # spreading the clip across the whole sequence for usable baselines.
        step = n // N_FRAMES
        picked = [frames[i * step] for i in range(N_FRAMES)]
    else:
        # FullCircle: take a CONTIGUOUS 16-frame clip starting at 20% into the
        # sequence. Fixed start for every scene (avoids the static/blurry lead-in;
        # not hand-picked, so the construction stays unbiased and comparable).
        start = int(round(n * 0.20))
        start = min(start, n - N_FRAMES)
        picked = frames[start:start + N_FRAMES]

    # OpenLORIS source is only 848 wide; don't upscale to 2400.
    target_w = TARGET_WIDTH if src_w >= TARGET_WIDTH else int(src_w * 1.5)
    Knew, ow, oh, f = undistort_params(src_w, src_h, target_w)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (ow, oh), cv2.CV_16SC2)

    side, frac = scene_crop(name)
    crop_px = int(round(ow * frac))
    if side == "left":
        x0, x1 = crop_px, ow            # remove left strip
        cx_gt = (ow / 2) - crop_px
    else:
        x0, x1 = 0, ow - crop_px        # remove right strip
        cx_gt = ow / 2
    cropped_w = x1 - x0
    cy_gt = oh / 2

    dst = DST_ROOT / name
    (dst / "images").mkdir(parents=True, exist_ok=True)
    for j, fp in enumerate(picked):
        img = cv2.imread(str(fp))
        und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
        crop = und[:, x0:x1]
        cv2.imwrite(str(dst / "images" / f"{j:08d}.png"), crop)

    # GT camera (PINHOLE W H fx fy cx cy)
    (dst / "camera.txt").write_text(
        f"PINHOLE {cropped_w} {oh} {f:.6f} {f:.6f} {cx_gt:.6f} {cy_gt:.6f}\n")
    json.dump({
        "source": meta.get("source", str(src_dir)),
        "construction": "kitti360-route: sample16 -> fisheye-undistort(wide-flat) -> crop",
        "hfov_deg": HFOV_DEG, "vfov_deg": VFOV_DEG,
        "undistorted_size": [ow, oh], "focal": f,
        "crop_side": side, "crop_fraction": frac, "crop_px": crop_px,
        "cropped_size": [cropped_w, oh],
        "gt_principal_point": [cx_gt, cy_gt],
        "gt_offset_from_center": [cx_gt - cropped_w / 2, cy_gt - oh / 2],
    }, open(dst / "meta.json", "w"), indent=2)
    off = cx_gt - cropped_w / 2
    print(f"  {name}: {cropped_w}x{oh} f={f:.0f} crop={side} {frac*100:.0f}% "
          f"cx_gt={cx_gt:.1f} dx_off={off:+.1f}px")


def main():
    if DST_ROOT.exists():
        shutil.rmtree(DST_ROOT)
    DST_ROOT.mkdir(parents=True)
    scenes = sorted(d for d in SRC_ROOT.iterdir() if (d / "camMeta.json").exists())
    print(f"Processing {len(scenes)} scenes -> {DST_ROOT}")
    for d in scenes:
        process_scene(d.name, d)


if __name__ == "__main__":
    main()
