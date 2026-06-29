#!/usr/bin/env python3
"""Chain-merge WorldMirror runs using shared-frame camera-to-world poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from merge_runs_icp import (
    load_gaussians_ply,
    load_points_ply,
    merge_vertex_ply,
    transform_gaussians_ply,
)


def load_frame_c2w(output_dir: Path, input_images_dir: Path) -> dict[str, np.ndarray]:
    frames = sorted(p.stem for p in input_images_dir.glob("*.jpeg"))
    with open(output_dir / "camera_params.json") as f:
        data = json.load(f)
    extr = {int(e["camera_id"]): np.array(e["matrix"], dtype=np.float64) for e in data["extrinsics"]}
    return {fid: extr[i] for i, fid in enumerate(frames)}


def estimate_world_transform(
    ref_c2w: dict[str, np.ndarray],
    src_c2w: dict[str, np.ndarray],
    shared_ids: list[str],
) -> tuple[np.ndarray, float]:
    """Return 4x4 T mapping src world frame into ref world frame."""
    deltas = []
    for fid in shared_ids:
        if fid not in ref_c2w or fid not in src_c2w:
            continue
        deltas.append(ref_c2w[fid] @ np.linalg.inv(src_c2w[fid]))
    if not deltas:
        raise ValueError(f"No shared frames matched: {shared_ids}")
    rots = Rotation.from_matrix([d[:3, :3] for d in deltas])
    R = rots.mean().as_matrix()
    t = np.mean([d[:3, 3] for d in deltas], axis=0)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    # residual for logging
    res = []
    for fid, d in zip([s for s in shared_ids if s in ref_c2w and s in src_c2w], deltas):
        pred = T @ src_c2w[fid]
        err = np.linalg.norm(pred - ref_c2w[fid])
        res.append(err)
    return T, float(np.mean(res))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="output dirs in merge order")
    parser.add_argument("--inputs", nargs="+", required=True, help="matching input images dirs")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.runs) != len(args.inputs):
        raise SystemExit("--runs and --inputs must have same length")

    out_dirs = [Path(p) for p in args.runs]
    in_dirs = [Path(p) for p in args.inputs]
    c2ws = [load_frame_c2w(o, i) for o, i in zip(out_dirs, in_dirs)]

    transforms = [np.eye(4)]
    chain_meta = [{"pair": "ref", "shared": [], "mean_pose_err": 0.0, "T_to_ref": np.eye(4).tolist()}]
    for i in range(1, len(out_dirs)):
        shared = sorted(set(c2ws[i - 1]) & set(c2ws[i]))
        T_step, err = estimate_world_transform(c2ws[i - 1], c2ws[i], shared)
        T_to_ref = transforms[-1] @ T_step
        transforms.append(T_to_ref)
        chain_meta.append(
            {
                "pair": f"{i}->{i+1}",
                "shared": shared,
                "shared_count": len(shared),
                "mean_pose_err": err,
                "T_step": T_step.tolist(),
                "T_to_ref": T_to_ref.tolist(),
            }
        )
        print(f"align batch{i}->{i+1}: {len(shared)} shared frames, mean pose err={err:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "merge_transforms.json", "w") as f:
        json.dump({"runs": [str(p) for p in out_dirs], "chain": chain_meta}, f, indent=2)

    merged_gs = load_gaussians_ply(out_dirs[0] / "gaussians.ply")
    merged_pc = load_points_ply(out_dirs[0] / "points.ply")
    for i in range(1, len(out_dirs)):
        T = transforms[i]
        scale = 1.0
        gs = transform_gaussians_ply(load_gaussians_ply(out_dirs[i] / "gaussians.ply"), T, scale)
        merged_gs = merge_vertex_ply(merged_gs, gs)
        pc = load_points_ply(out_dirs[i] / "points.ply")
        pc_t = (pc @ T[:3, :3].T) + T[:3, 3]
        merged_pc = np.concatenate([merged_pc, pc_t], axis=0)

    merged_gs.write(str(args.out_dir / "gaussians_merged.ply"))
    vertex = np.empty(
        len(merged_pc),
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")],
    )
    vertex["x"] = merged_pc[:, 0].astype(np.float32)
    vertex["y"] = merged_pc[:, 1].astype(np.float32)
    vertex["z"] = merged_pc[:, 2].astype(np.float32)
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(args.out_dir / "points_merged.ply"))
    print(f"Wrote {args.out_dir / 'gaussians_merged.ply'}")
    print(f"Gaussians total: {merged_gs['vertex'].count}")


if __name__ == "__main__":
    main()