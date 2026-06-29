#!/usr/bin/env python3
"""Strip f_rest from a 3DGS PLY, keeping SH0 only (HY-World compatible layout)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH0_PROPS = [
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]


def export_sh0(in_ply: Path, out_ply: Path) -> None:
    ply = PlyData.read(str(in_ply))
    src = ply["vertex"].data
    n = len(src)
    dtype = [(k, "f4") for k in SH0_PROPS]
    dst = np.empty(n, dtype=dtype)
    for k in SH0_PROPS:
        if k in src.dtype.names:
            dst[k] = src[k].astype(np.float32)
        elif k in ("nx", "ny", "nz"):
            dst[k] = 0.0
        else:
            raise KeyError(f"Missing property {k} in {in_ply}")
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(dst, "vertex")], text=False).write(str(out_ply))
    print(f"Wrote {out_ply} ({n:,} verts, {len(SH0_PROPS)} props)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("in_ply", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.in_ply.with_name(args.in_ply.stem + "_sh0.ply")
    export_sh0(args.in_ply, out)


if __name__ == "__main__":
    main()