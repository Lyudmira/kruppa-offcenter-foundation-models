#!/usr/bin/env python3
"""Construct wide-aspect fisheye datasets to test KPPS generalization (anti-overfit).

Two sources, two upstreams, ONE shared "off-center via crop" mechanism:

  mono03   : already-rectified KITTI pinhole (image_03, P_rect_03).
             Sample every 5th frame, 16 per group, 3 drives.
             Off-center: crop away 10-30% of the LEFT or RIGHT edge.

  kitti360 : MEI 180-deg fisheye (image_02), 1400x1400.
             omnidir-undistort to a WIDE/FLAT pinhole (wide horizontal FOV,
             short vertical) -- like wide_fisheye's wide image. Then crop an edge.
             Groups at 0..999, 1000..1999, ... 10000..10999 (11 groups),
             each sampled from the MIDDLE: start+0,10,20,...150 (16 frames).

Each GROUP == one virtual "bad camera". A per-group seed picks side (L/R) and
crop fraction in [0.10, 0.30]. The GT principal point follows the crop exactly:
cropping `L` px off the left moves cx to (cx - L); cropping the right leaves cx.

Output layout (consumed by run_ablation.py via --skip-rect):
  <out>/<group_name>/
      images/00000000.png ... 00000015.png   (cropped pinhole frames)
      camera.txt                              (PINHOLE W H fx fy cx cy  -- GT)
      meta.json                               (provenance: source, seed, crop)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

EXT = "datasets_external"
ROOT = Path("/path/to/datasets_external")

# --- KITTI mono03 (already rectified) --------------------------------------
MONO03_ROOT = ROOT / "kitti_mono03" / "2011_09_26"
MONO03_DRIVES = [
    "2011_09_26_drive_0001_sync",
    "2011_09_26_drive_0002_sync",
    "2011_09_26_drive_0013_sync",
]
# P_rect_03 from calib_cam_to_cam.txt (shared across these drives)
MONO03_P_RECT_03 = {"fx": 721.5377, "fy": 721.5377, "cx": 609.5593, "cy": 172.8540}

# --- KITTI360 image_02 (MEI fisheye) ---------------------------------------
KITTI360_ROOT = ROOT / "kitti360" / "2013_05_28_drive_0000_sync" / "image_02" / "data_rgb"
K360_K = np.array([[1336.3220825849971, 0.0, 716.9432351012632],
                   [0.0, 1335.7883350012958, 705.7649830822159],
                   [0.0, 0.0, 1.0]], dtype=np.float64)
K360_D = np.array([0.016798235660113681, 1.6548773243373522,
                   0.00042223943394772046, 0.00042462134260997586], dtype=np.float64)
K360_XI = np.array([2.2134047507854890], dtype=np.float64)


def _crop_params(seed: int):
    """Per-camera deterministic crop: side in {left,right}, fraction in [0.10,0.30]."""
    rng = np.random.default_rng(seed)
    side = "left" if rng.random() < 0.5 else "right"
    frac = float(rng.uniform(0.10, 0.30))
    return side, frac


def _apply_crop(image: np.ndarray, fx, fy, cx, cy, side, frac):
    """Crop `frac` of the width off `side`. Return cropped image and new intrinsics."""
    h, w = image.shape[:2]
    cut = int(round(w * frac))
    if side == "left":
        cropped = image[:, cut:]
        new_cx = cx - cut          # origin shifts right by `cut`
    else:  # right
        cropped = image[:, : w - cut]
        new_cx = cx                # left edge unchanged
    return cropped, float(fx), float(fy), float(new_cx), float(cy)


def _write_group(out_dir: Path, frames, intr, provenance):
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for idx, img in enumerate(frames):
        cv2.imwrite(str(images_dir / f"{idx:08d}.png"), img)
    fx, fy, cx, cy = intr
    w = frames[0].shape[1]
    h = frames[0].shape[0]
    (out_dir / "camera.txt").write_text(
        f"PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# mono03
# ---------------------------------------------------------------------------

def build_mono03(out_root: Path, *, step: int = 5, group_size: int = 16, seed_base: int = 1000):
    out_root.mkdir(parents=True, exist_ok=True)
    groups = []
    cam_idx = 0
    for drive in MONO03_DRIVES:
        data_dir = MONO03_ROOT / drive / "image_03" / "data"
        all_frames = sorted(data_dir.glob("*.png"))
        # sample every `step`th, then chunk into groups of `group_size`
        sampled = all_frames[::step]
        for g in range(0, len(sampled) - group_size + 1, group_size):
            chunk = sampled[g:g + group_size]
            if len(chunk) < group_size:
                break
            seed = seed_base + cam_idx
            side, frac = _crop_params(seed)
            p = MONO03_P_RECT_03
            frames, fx, fy, cx, cy = [], p["fx"], p["fy"], p["cx"], p["cy"]
            for fp in chunk:
                img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                cropped, fx, fy, cx, cy = _apply_crop(img, p["fx"], p["fy"], p["cx"], p["cy"], side, frac)
                frames.append(cropped)
            gname = f"mono03_{drive.split('_drive_')[1].replace('_sync','')}_g{g//group_size:02d}"
            out_dir = out_root / gname
            _write_group(out_dir, frames, (fx, fy, cx, cy), {
                "source": "kitti_mono03", "drive": drive, "seed": seed,
                "crop_side": side, "crop_frac": frac,
                "orig_intrinsics": p, "frames": [fp.name for fp in chunk],
                "gt_cx": cx, "gt_cy": cy,
                "cx_offset_from_center": cx - frames[0].shape[1] / 2.0,
            })
            groups.append(gname)
            print(f"  {gname}: crop {side} {frac:.2%} -> cx={cx:.1f} "
                  f"(offset {cx - frames[0].shape[1]/2.0:+.1f}px), {len(frames)} frames", flush=True)
            cam_idx += 1
    return groups


# ---------------------------------------------------------------------------
# kitti360
# ---------------------------------------------------------------------------

def _undistort_wide(image, *, width, height, focal):
    k_new = np.array([[focal, 0.0, width / 2.0],
                      [0.0, focal, height / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
    und = cv2.omnidir.undistortImage(
        image, K360_K, K360_D, K360_XI, cv2.omnidir.RECTIFY_PERSPECTIVE,
        Knew=k_new, new_size=(width, height), R=np.eye(3, dtype=np.float64))
    return und, k_new


def build_kitti360(out_root: Path, *, num_groups: int = 11, group_size: int = 16,
                   wide_w: int = 1900, wide_h: int = 700, focal: float = 430.0,
                   seed_base: int = 2000):
    """Undistort MEI fisheye to a WIDE/FLAT pinhole (wide HFOV, short VFOV) then crop.

    wide_w >> wide_h with a small focal gives the wide-aspect fisheye wide aspect:
    broad horizontal FOV, low vertical FOV.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    groups = []
    for gi in range(num_groups):
        block_start = gi * 1000
        mid = block_start + 430  # middle-ish of the 1000-block
        offsets = list(range(0, group_size * 10, 10))  # 0,10,...,150
        frame_ids = [mid + o for o in offsets]
        seed = seed_base + gi
        side, frac = _crop_params(seed)
        frames = []
        und_cx = und_cy = None
        missing = 0
        for fid in frame_ids:
            fp = KITTI360_ROOT / f"{fid:010d}.png"
            if not fp.is_file():
                missing += 1
                continue
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            und, k_new = _undistort_wide(img, width=wide_w, height=wide_h, focal=focal)
            cropped, fx, fy, cx, cy = _apply_crop(
                und, k_new[0, 0], k_new[1, 1], k_new[0, 2], k_new[1, 2], side, frac)
            frames.append(cropped)
            und_cx, und_cy = cx, cy
        if len(frames) < 3:
            print(f"  kitti360_g{gi:02d}: only {len(frames)} frames (missing {missing}), skip", flush=True)
            continue
        gname = f"kitti360_g{gi:02d}_s{block_start:05d}"
        out_dir = out_root / gname
        _write_group(out_dir, frames, (focal, focal, und_cx, und_cy), {
            "source": "kitti360", "block_start": block_start, "mid": mid,
            "seed": seed, "crop_side": side, "crop_frac": frac,
            "wide_w": wide_w, "wide_h": wide_h, "focal": focal,
            "frame_ids": frame_ids, "gt_cx": und_cx, "gt_cy": und_cy,
            "cx_offset_from_center": und_cx - frames[0].shape[1] / 2.0,
        })
        groups.append(gname)
        print(f"  {gname}: undistort {wide_w}x{wide_h} f={focal}, crop {side} {frac:.2%} "
              f"-> cx={und_cx:.1f} (offset {und_cx - frames[0].shape[1]/2.0:+.1f}px), "
              f"{len(frames)} frames", flush=True)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["mono03", "kitti360", "both"])
    parser.add_argument("--out-root", type=Path, default=Path("outputs/wide_aspect_datasets"))
    parser.add_argument("--wide-w", type=int, default=1900)
    parser.add_argument("--wide-h", type=int, default=700)
    parser.add_argument("--focal", type=float, default=430.0)
    args = parser.parse_args()

    all_groups = {}
    if args.source in ("mono03", "both"):
        print("=== building mono03 groups ===", flush=True)
        all_groups["mono03"] = build_mono03(args.out_root / "mono03")
    if args.source in ("kitti360", "both"):
        print("=== building kitti360 groups ===", flush=True)
        all_groups["kitti360"] = build_kitti360(
            args.out_root / "kitti360", wide_w=args.wide_w, wide_h=args.wide_h, focal=args.focal)

    index_path = args.out_root / "index.json"
    index_path.write_text(json.dumps(all_groups, indent=2), encoding="utf-8")
    total = sum(len(v) for v in all_groups.values())
    print(f"\nBuilt {total} groups across {len(all_groups)} source(s). Index: {index_path}", flush=True)


if __name__ == "__main__":
    main()
