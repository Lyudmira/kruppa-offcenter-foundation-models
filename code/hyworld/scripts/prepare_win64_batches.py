#!/usr/bin/env python3
"""Prepare 4×13-frame HY-World inputs from a 125-frame xoff ablation set.

Strategy: slide a 64-frame window over the sequence (starts 0/20/40/61),
take the last 26 frames in each window, stride-2 sample → 13 frames per batch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def prepare_batches(
    src_root: Path,
    run_root: Path,
    *,
    window: int = 64,
    last_n: int = 26,
    stride: int = 2,
) -> dict:
    all_imgs = sorted((src_root / "images").glob("*.jpeg"))
    if not all_imgs:
        raise FileNotFoundError(f"No images under {src_root / 'images'}")

    n = len(all_imgs)
    if n < last_n:
        raise ValueError(f"Need at least {last_n} images, got {n}")

    starts = sorted({0, (n - window) // 3, 2 * (n - window) // 3, n - window})
    with open(src_root / "prior_intrinsics.json") as f:
        full_prior = json.load(f)
    by_id = {e["camera_id"]: e for e in full_prior["intrinsics"]}

    batches = []
    for i, s in enumerate(starts, 1):
        win = all_imgs[s : s + window]
        if len(win) < last_n:
            raise ValueError(f"Window at start={s} has only {len(win)} frames")
        sel = win[-last_n:][::stride]
        name = f"input_win64_s{s:03d}_stride2"
        out = run_root / name
        img_dir = out / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for old in img_dir.glob("*.jpeg"):
            old.unlink()
        for p in sel:
            dst = img_dir / p.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(p.resolve(), dst)
        ids = [p.stem for p in sel]
        prior = {
            "num_cameras": len(ids),
            "extrinsics": [],
            "intrinsics": [by_id[cid] for cid in ids],
        }
        with open(out / "prior_intrinsics.json", "w") as f:
            json.dump(prior, f, indent=2)
        batches.append(
            {
                "batch": i,
                "name": name,
                "start": s,
                "window": (win[0].stem, win[-1].stem),
                "selected": (ids[0], ids[-1]),
                "count": len(sel),
                "img_dir": str(img_dir),
                "prior": str(out / "prior_intrinsics.json"),
                "out_dir": str(run_root / "output" / name),
            }
        )

    manifest = {
        "window": window,
        "last_n": last_n,
        "stride": stride,
        "starts": starts,
        "source": str(src_root),
        "batches": batches,
    }
    manifest_path = run_root / "batches_win64_4x13.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="xoff case dir with images/ and prior_intrinsics.json",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="working dir for symlinks + manifest (not committed to git)",
    )
    args = parser.parse_args()
    manifest = prepare_batches(args.src_root, args.run_root)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()