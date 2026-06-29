#!/usr/bin/env python3
"""Export aligned pool52 HY-World batches as a ShortSplatting / COLMAP scene.

Uses merge_transforms.json (shared-frame c2w alignment) to place all batch
cameras in batch-0's world frame, deduplicates overlap views, and copies the
merged Gaussian PLY as ``input_gaussians.ply`` for ``--init_ply`` training.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from merge_runs_shared_cameras import load_frame_c2w


def resolve_images_dir(batch_input: Path) -> Path:
    images_sub = batch_input / "images"
    return images_sub if images_sub.is_dir() else batch_input


def c2w_to_colmap_w2c(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w2c = np.linalg.inv(c2w)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    q = Rotation.from_matrix(R).as_quat()  # x,y,z,w
    qvec = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)  # w,x,y,z
    return qvec, t


def load_intrinsics(
    output_dir: Path,
    input_dir: Path,
    frame_ids: list[str],
    use_prior: bool,
) -> dict[str, tuple[float, float, float, float]]:
    """Return frame_id -> (fx, fy, cx, cy)."""
    if use_prior:
        with open(input_dir / "prior_intrinsics.json") as f:
            data = json.load(f)
        out = {}
        for entry in data["intrinsics"]:
            K = np.array(entry["matrix"], dtype=np.float64)
            fid = str(entry["camera_id"])
            out[fid] = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        return out

    img_dir = resolve_images_dir(input_dir)
    frames = sorted(
        p.stem for p in img_dir.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )
    with open(output_dir / "camera_params.json") as f:
        data = json.load(f)
    intr = {int(e["camera_id"]): np.array(e["matrix"], dtype=np.float64) for e in data["intrinsics"]}
    out = {}
    for i, fid in enumerate(frames):
        K = intr[i]
        out[fid] = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    return out


def write_colmap_text(
    out_sparse: Path,
    frames: list[dict],
    width: int,
    height: int,
) -> None:
    out_sparse.mkdir(parents=True, exist_ok=True)
    camera_params: dict[tuple[float, float, float, float], int] = {}
    camera_lines: list[str] = []
    image_lines: list[str] = []

    for entry in frames:
        fx, fy, cx, cy = entry["intrinsics"]
        key = (fx, fy, cx, cy)
        if key not in camera_params:
            cam_id = len(camera_params) + 1
            camera_params[key] = cam_id
            camera_lines.append(
                f"{cam_id} PINHOLE {width} {height} {fx} {fy} {cx} {cy}"
            )
        cam_id = camera_params[key]
        qvec, tvec = entry["qvec"], entry["tvec"]
        image_lines.append(
            f"{entry['image_id']} "
            f"{qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} "
            f"{tvec[0]} {tvec[1]} {tvec[2]} {cam_id} {entry['name']}"
        )
        image_lines.append("")

    (out_sparse / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "# Number of cameras: {}\n".format(len(camera_lines))
        + "\n".join(camera_lines)
        + "\n"
    )
    (out_sparse / "images.txt").write_text(
        "# Image list with two lines of data per image:\n"
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        "# Number of images: {}\n".format(len(frames))
        + "\n".join(image_lines)
        + "\n"
    )


def write_points3d_ply_from_gaussians(gaussians_ply: Path, out_ply: Path, max_points: int) -> None:
    """Sparse COLMAP-style point cloud sampled from Gaussian centers."""
    ply = PlyData.read(str(gaussians_ply))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    sh0 = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float64)
    if len(xyz) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xyz), max_points, replace=False)
        xyz = xyz[idx]
        sh0 = sh0[idx]
    rgb = np.clip((sh0 * 0.28209479177387814 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz, dtype=np.float32)
    elements = np.empty(len(xyz), dtype=dtype)
    attributes = np.concatenate([xyz.astype(np.float32), normals, rgb], axis=1)
    elements[:] = list(map(tuple, attributes))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(out_ply))


def link_images(image_root: Path, frame_ids: list[str], out_images: Path) -> None:
    out_images.mkdir(parents=True, exist_ok=True)
    for fid in frame_ids:
        for ext in (".jpeg", ".jpg", ".png", ".JPG", ".JPEG", ".PNG"):
            src = image_root / f"{fid}{ext}"
            if src.exists():
                dst = out_images / src.name
                if not dst.exists():
                    dst.symlink_to(src.resolve())
                break
        else:
            raise FileNotFoundError(f"No image for frame {fid} under {image_root}")


def collect_aligned_frames(
    run_dirs: list[Path],
    input_dirs: list[Path],
    transforms: list[np.ndarray],
    use_prior: bool,
) -> list[dict]:
    seen: set[str] = set()
    frames: list[dict] = []
    image_id = 1

    for batch_idx, (out_dir, in_dir, T) in enumerate(zip(run_dirs, input_dirs, transforms)):
        img_dir = resolve_images_dir(in_dir)
        c2w_map = load_frame_c2w(out_dir, img_dir)
        intr_map = load_intrinsics(out_dir, in_dir, list(c2w_map), use_prior)
        for fid in sorted(c2w_map):
            if fid in seen:
                continue
            seen.add(fid)
            c2w = T @ c2w_map[fid]
            qvec, tvec = c2w_to_colmap_w2c(c2w)
            img_path = next(
                p for p in img_dir.iterdir()
                if p.stem == fid and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
            )
            frames.append(
                {
                    "frame_id": fid,
                    "batch": batch_idx,
                    "image_id": image_id,
                    "name": img_path.name,
                    "qvec": qvec.tolist(),
                    "tvec": tvec.tolist(),
                    "intrinsics": intr_map[fid],
                    "c2w_aligned": c2w.tolist(),
                }
            )
            image_id += 1
    return frames


def load_transform_chain(merge_json: Path, n_runs: int) -> list[np.ndarray]:
    with open(merge_json) as f:
        meta = json.load(f)
    chain = meta["chain"]
    if len(chain) != n_runs:
        raise ValueError(f"Expected {n_runs} chain entries, got {len(chain)}")
    return [np.array(step["T_to_ref"], dtype=np.float64) for step in chain]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge-json", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="HY-World output dirs in order")
    parser.add_argument("--inputs", nargs="+", required=True, help="matching input image dirs")
    parser.add_argument("--gaussians-ply", type=Path, required=True, help="merged gaussians.ply")
    parser.add_argument("--image-root", type=Path, required=True, help="full-scene images dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=518)
    parser.add_argument("--use-prior-intrinsics", action="store_true")
    parser.add_argument("--points3d-samples", type=int, default=100000)
    args = parser.parse_args()

    run_dirs = [Path(p) for p in args.runs]
    input_dirs = [Path(p) for p in args.inputs]
    if len(run_dirs) != len(input_dirs):
        raise SystemExit("--runs and --inputs must match")

    transforms = load_transform_chain(args.merge_json, len(run_dirs))
    frames = collect_aligned_frames(run_dirs, input_dirs, transforms, args.use_prior_intrinsics)
    frame_ids = [f["frame_id"] for f in frames]

    out_sparse = args.out_dir / "sparse" / "0"
    out_images = args.out_dir / "images"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    write_colmap_text(out_sparse, frames, args.width, args.height)
    link_images(args.image_root, frame_ids, out_images)
    write_points3d_ply_from_gaussians(
        args.gaussians_ply, out_sparse / "points3D.ply", args.points3d_samples
    )
    shutil.copy2(args.gaussians_ply, args.out_dir / "input_gaussians.ply")
    shutil.copy2(args.merge_json, args.out_dir / "merge_transforms.json")

    scene_meta = {
        "format": "shortsplatting_colmap_v1",
        "reference_batch": 0,
        "num_batches": len(run_dirs),
        "num_unique_frames": len(frames),
        "frame_ids": frame_ids,
        "use_prior_intrinsics": args.use_prior_intrinsics,
        "init_gaussians": "input_gaussians.ply",
        "alignment": {
            "method": "shared_frame_c2w",
            "merge_json": "merge_transforms.json",
            "note": "c2w_global = T_to_ref[batch] @ c2w_batch; Gaussians already in batch-0 frame.",
        },
        "frames": frames,
    }
    with open(args.out_dir / "scene_meta.json", "w") as f:
        json.dump(scene_meta, f, indent=2)

    print(f"Wrote ShortSplatting scene to {args.out_dir}")
    print(f"  unique frames: {len(frames)}")
    print(f"  init gaussians: {args.out_dir / 'input_gaussians.ply'}")
    print("Train with:")
    print(
        f"  python example_train.py -s {args.out_dir} -m <model_out> "
        f"--init_ply {args.out_dir / 'input_gaussians.ply'}"
    )


if __name__ == "__main__":
    main()