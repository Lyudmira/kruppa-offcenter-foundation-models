#!/usr/bin/env python3
"""Build a *padded* xoff dataset whose principal point sits at the canvas center.

Motivation
----------
HY-WorldMirror's camera head hardcodes the principal point at the canvas center
(``cx = W/2, cy = H/2`` in ``vector_to_camera_matrices``). For an off-center
``xoff`` case the true principal point is *not* at the center, so the model's
output geometry is systematically wrong no matter what camera prior we feed in
(the prior cx/cy is read into a conditioning token but cannot be expressed on
the output side).

This script removes that conflict on the *input* side: it pads each image with
black borders so the true principal point lands exactly at the geometric center
of the new (still rectangular) canvas. After padding, the model's hardcoded
``cx = W'/2`` assumption becomes physically correct.

Padding rule (per axis, no cropping, integer pixels)
----------------------------------------------------
For principal point ``cx`` in width ``W``:
  * if ``cx < W/2``  pad LEFT  by ``round(W - 2*cx)``  -> new cx = newW/2
  * if ``cx > W/2``  pad RIGHT by ``round(2*cx - W)``  -> new cx = newW/2
Analogously for ``cy`` in height ``H`` (top/bottom).

The canvas stays rectangular (HY-World supports non-square / flexible
resolution); we only pad the minimum needed to center the principal point.

Outputs
-------
A new dataset dir mirroring the source layout:
  <out-root>/<scene>_<slug>_padded/
      images/*.jpeg                (padded, black border)
      prior_intrinsics.json        (recomputed: cx,cy = new center; fx,fy same)
      padding_meta.json            (pad amounts + old/new sizes, for the runner)

The padded ``prior_intrinsics.json`` is written for self-consistency only; the
pad-prior pipeline runs HY-World with ``prior=null`` and exports with the
model's own (now-correct) intrinsics. The *final* trained/not-trained eval uses
the ORIGINAL (un-padded) source images + intrinsics, so padding only ever
affects what HY-World ingests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def pad_amounts(cx: float, cy: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Return (left, right, top, bottom) black-border widths in pixels."""
    left = right = top = bottom = 0
    dx = w - 2.0 * cx
    if dx > 0:
        left = int(round(dx))
    elif dx < 0:
        right = int(round(-dx))
    dy = h - 2.0 * cy
    if dy > 0:
        top = int(round(dy))
    elif dy < 0:
        bottom = int(round(-dy))
    return left, right, top, bottom


def load_intrinsics(prior_json: Path) -> dict[str, np.ndarray]:
    data = json.loads(prior_json.read_text())
    return {
        str(e["camera_id"]): np.array(e["matrix"], dtype=np.float64)
        for e in data["intrinsics"]
    }


def build(src_root: Path, out_root: Path, slug: str, scene: str) -> Path:
    src_images = src_root / "images"
    img_paths = sorted(
        p for p in src_images.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No images under {src_images}")

    intr_map = load_intrinsics(src_root / "prior_intrinsics.json")

    # All xoff cameras share one intrinsic, but handle per-camera generally.
    # Padding amounts are derived from the first camera and asserted constant,
    # because a single canvas size is required for a batched tensor.
    first_id = img_paths[0].stem
    K0 = intr_map[first_id]
    sample = cv2.imread(str(img_paths[0]))
    h0, w0 = sample.shape[:2]
    cx0, cy0 = float(K0[0, 2]), float(K0[1, 2])
    left, right, top, bottom = pad_amounts(cx0, cy0, w0, h0)
    new_w, new_h = w0 + left + right, h0 + top + bottom

    out_dir = out_root / f"{scene}_{slug}_padded"
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    for old in out_images.glob("*"):
        old.unlink()

    new_intr_entries = []
    for p in img_paths:
        fid = p.stem
        K = intr_map[fid]
        cx, cy = float(K[0, 2]), float(K[1, 2])
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"cv2 failed to read {p}")
        h, w = img.shape[:2]
        l, r, t, b = pad_amounts(cx, cy, w, h)
        if (l, r, t, b) != (left, right, top, bottom) or (w, h) != (w0, h0):
            raise ValueError(
                f"Inconsistent padding for {fid}: got {(l, r, t, b)} size {(w, h)} "
                f"vs canvas {(left, right, top, bottom)} size {(w0, h0)}. "
                f"All frames must share one canvas."
            )
        padded = cv2.copyMakeBorder(
            img, t, b, l, r, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        # JPEG to match source ext/loader (glob picks *.jpeg first).
        cv2.imwrite(
            str(out_images / f"{fid}.jpeg"),
            padded,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )

        new_K = K.copy()
        new_K[0, 2] = cx + l  # == new_w / 2
        new_K[1, 2] = cy + t  # == new_h / 2
        new_intr_entries.append({"camera_id": fid, "matrix": new_K.tolist()})

    prior = {
        "num_cameras": len(new_intr_entries),
        "extrinsics": [],
        "intrinsics": new_intr_entries,
    }
    (out_dir / "prior_intrinsics.json").write_text(json.dumps(prior, indent=2) + "\n")

    meta = {
        "source_root": str(src_root),
        "slug": slug,
        "scene": scene,
        "orig_size": [w0, h0],
        "padded_size": [new_w, new_h],
        "pad_lrtb": [left, right, top, bottom],
        "orig_principal_point": [cx0, cy0],
        "padded_principal_point": [cx0 + left, cy0 + top],
        "padded_center": [new_w / 2.0, new_h / 2.0],
        "note": (
            "HY-World ingests these padded images with prior=null; its hardcoded "
            "cx=W'/2 now equals the true principal point. Final eval uses the "
            "ORIGINAL un-padded source_root, not this padded set."
        ),
    }
    (out_dir / "padding_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"[pad] {slug}: {w0}x{h0} pp=({cx0:.2f},{cy0:.2f}) "
        f"-> {new_w}x{new_h} pp=({cx0 + left:.2f},{cy0 + top:.2f}) "
        f"center=({new_w / 2:.1f},{new_h / 2:.1f}) pad LRTB={left},{right},{top},{bottom}"
    )
    print(f"[pad] wrote {len(new_intr_entries)} images -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="original xoff case dir (images/ + prior_intrinsics.json)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="dir to write the padded dataset into",
    )
    parser.add_argument(
        "--slug",
        default=None,
        help="case slug, e.g. xoff-50 (default: inferred from src-root)",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="scene prefix (default: inferred from src-root)",
    )
    args = parser.parse_args()

    name = args.src_root.name  # e.g. indoor_scene_01_xoff-50_518
    slug = args.slug
    scene = args.scene
    if slug is None or scene is None:
        # split on "_xoff"
        if "_xoff" in name:
            pre, post = name.split("_xoff", 1)
            inferred_scene = pre
            inferred_slug = "xoff" + post.split("_")[0]
        else:
            raise SystemExit(f"Cannot infer slug/scene from {name}; pass --slug/--scene")
        slug = slug or inferred_slug
        scene = scene or inferred_scene

    build(args.src_root, args.out_root, slug, scene)


if __name__ == "__main__":
    main()
