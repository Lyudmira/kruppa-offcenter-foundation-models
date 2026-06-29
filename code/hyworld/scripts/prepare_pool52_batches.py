#!/usr/bin/env python3
"""Prepare 3×13-frame HY-World inputs from a 125-frame xoff ablation set.

Strategy (pool52 stride4): three overlapping 52-frame pools over the sequence,
stride-4 sample → 13 frames per batch.

  batch1  pool[0:52][1::4]   frames 38–89 region, IDs ~373–529
  batch2  pool[37:89][::4]   overlap with batch1 on 497,507,521,529
  batch3  pool[73:125][::4]  overlap with batch2 on 622,647,655,664
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

POOLS = (
    {"name": "input_pool52_0_stride4", "start": 0, "length": 52, "offset": 1, "stride": 4},
    {"name": "input_pool52_37_stride4", "start": 37, "length": 52, "offset": 0, "stride": 4},
    {"name": "input_pool52_73_stride4", "start": 73, "length": 52, "offset": 0, "stride": 4},
)


def sample_pool(all_imgs: list[Path], start: int, length: int, offset: int, stride: int) -> list[Path]:
    pool = all_imgs[start : start + length]
    if len(pool) < length:
        raise ValueError(f"Pool at start={start} has only {len(pool)} frames, need {length}")
    return pool[offset::stride]


def prepare_batches(src_root: Path, run_root: Path) -> dict:
    all_imgs = sorted((src_root / "images").glob("*.jpeg"))
    if not all_imgs:
        raise FileNotFoundError(f"No images under {src_root / 'images'}")
    if len(all_imgs) != 125:
        raise ValueError(f"Expected 125 frames, got {len(all_imgs)} under {src_root}")

    with open(src_root / "prior_intrinsics.json") as f:
        full_prior = json.load(f)
    by_id = {e["camera_id"]: e for e in full_prior["intrinsics"]}

    batches = []
    for i, spec in enumerate(POOLS, 1):
        sel = sample_pool(all_imgs, spec["start"], spec["length"], spec["offset"], spec["stride"])
        if len(sel) != 13:
            raise ValueError(f"{spec['name']}: expected 13 frames, got {len(sel)}")

        out = run_root / spec["name"]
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

        end = spec["start"] + spec["length"]
        sampling = (
            f"pool[{spec['start']}:{end}][{spec['offset']}::{spec['stride']}]"
            if spec["offset"]
            else f"pool[{spec['start']}:{end}][::{spec['stride']}]"
        )
        batches.append(
            {
                "batch": i,
                "name": spec["name"],
                "start": spec["start"],
                "length": spec["length"],
                "label": f"{spec['start'] + 1}-{end}",
                "selected": [ids[0], ids[-1]],
                "count": len(sel),
                "img_dir": str(img_dir),
                "prior": str(out / "prior_intrinsics.json"),
                "out_dir": str(run_root / "output" / spec["name"]),
                "sampling": sampling,
            }
        )

    manifest = {
        "scheme": "pool52_stride4_x3",
        "stride": 4,
        "pools": [
            {
                "batch": i,
                "name": spec["name"],
                "start": spec["start"],
                "length": spec["length"],
                "label": f"{spec['start'] + 1}-{spec['start'] + spec['length']}",
            }
            for i, spec in enumerate(POOLS, 1)
        ],
        "source": str(src_root),
        "batches": batches,
    }
    manifest_path = run_root / "batches_pool52_3x13_stride4.json"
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