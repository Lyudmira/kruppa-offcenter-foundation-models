#!/usr/bin/env python3
"""Align and merge two WorldMirror runs via ICP on points.ply.

Each run's camera_params.json stores camera-to-world (c2w) 4x4 matrices in that
run's own normalized world frame (independent per inference). With no shared
input frames, we estimate a Sim(3) transform from point-cloud registration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation


def load_points_ply(path: Path, max_samples: int | None = None, seed: int = 0) -> np.ndarray:
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    pts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    mask = np.isfinite(pts).all(axis=1)
    pts = pts[mask]
    if max_samples and len(pts) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pts), max_samples, replace=False)
        pts = pts[idx]
    return pts


def load_gaussians_ply(path: Path) -> PlyData:
    return PlyData.read(str(path))


def transform_gaussians_ply(ply: PlyData, matrix: np.ndarray, scale: float) -> PlyData:
    """Apply Sim(3) matrix (4x4, uniform scale in linear part) to Gaussian PLY."""
    v = ply["vertex"].data.copy()
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    R = matrix[:3, :3]
    t = matrix[:3, 3]
    # Remove uniform scale from R for quaternion update
    s = scale
    R_pure = R / s
    rot = Rotation.from_matrix(R_pure)
    xyz_new = (xyz @ R.T) + t

    quat = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float64)
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    q_align = rot.as_quat()  # x,y,z,w
    q_new = (rot * Rotation.from_quat(quat)).as_quat()

    v["x"] = xyz_new[:, 0].astype(np.float32)
    v["y"] = xyz_new[:, 1].astype(np.float32)
    v["z"] = xyz_new[:, 2].astype(np.float32)
    v["rot_0"] = q_new[:, 0].astype(np.float32)
    v["rot_1"] = q_new[:, 1].astype(np.float32)
    v["rot_2"] = q_new[:, 2].astype(np.float32)
    v["rot_3"] = q_new[:, 3].astype(np.float32)
    # log-scales: add log(s) uniformly
    log_s = np.log(s)
    v["scale_0"] = (v["scale_0"] + log_s).astype(np.float32)
    v["scale_1"] = (v["scale_1"] + log_s).astype(np.float32)
    v["scale_2"] = (v["scale_2"] + log_s).astype(np.float32)

    normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=1).astype(np.float64)
    n_new = normals @ R_pure.T
    v["nx"] = n_new[:, 0].astype(np.float32)
    v["ny"] = n_new[:, 1].astype(np.float32)
    v["nz"] = n_new[:, 2].astype(np.float32)

    return PlyData([PlyElement.describe(v, "vertex")], text=ply.text)


def merge_vertex_ply(ply_a: PlyData, ply_b: PlyData) -> PlyData:
    va, vb = ply_a["vertex"].data, ply_b["vertex"].data
    merged = np.concatenate([va, vb])
    return PlyData([PlyElement.describe(merged, "vertex")], text=ply_a.text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True, help="Reference run output dir")
    parser.add_argument("--src-dir", type=Path, required=True, help="Run to align into ref frame")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--icp-samples", type=int, default=40000)
    args = parser.parse_args()

    ref_pts = load_points_ply(args.ref_dir / "points.ply", args.icp_samples, seed=1)
    src_pts = load_points_ply(args.src_dir / "points.ply", args.icp_samples, seed=2)

    matrix, transformed, cost = trimesh.registration.icp(
        src_pts, ref_pts, max_iterations=50, threshold=1e-5
    )
    scale = np.cbrt(np.linalg.det(matrix[:3, :3]))
    meta = {
        "ref": str(args.ref_dir),
        "src": str(args.src_dir),
        "icp_cost": float(cost),
        "transform_4x4": matrix.tolist(),
        "uniform_scale": float(scale),
        "note": "Maps src world frame into ref world frame; c2w in camera_params.json are per-run.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "merge_transform.json", "w") as f:
        json.dump(meta, f, indent=2)

    ref_gs = load_gaussians_ply(args.ref_dir / "gaussians.ply")
    src_gs = load_gaussians_ply(args.src_dir / "gaussians.ply")
    src_aligned = transform_gaussians_ply(src_gs, matrix, scale)
    merged_gs = merge_vertex_ply(ref_gs, src_aligned)
    merged_gs.write(str(args.out_dir / "gaussians_merged.ply"))

    ref_pc = load_points_ply(args.ref_dir / "points.ply")
    src_pc = load_points_ply(args.src_dir / "points.ply")
    src_pc_t = trimesh.transform_points(src_pc, matrix)
    merged_pc = np.concatenate([ref_pc, src_pc_t], axis=0)
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    # points.ply from HY-World has color - load simply as xyz only for merged
    vertex = np.empty(len(merged_pc), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertex["x"] = merged_pc[:, 0].astype(np.float32)
    vertex["y"] = merged_pc[:, 1].astype(np.float32)
    vertex["z"] = merged_pc[:, 2].astype(np.float32)
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(args.out_dir / "points_merged.ply"))

    print(f"ICP cost: {cost:.6f}, scale: {scale:.4f}")
    print(f"Wrote {args.out_dir / 'gaussians_merged.ply'}")
    print(f"Wrote {args.out_dir / 'merge_transform.json'}")


if __name__ == "__main__":
    main()