#!/usr/bin/env python3
"""Evaluate a merged Gaussian on stride4-used vs omitted source frames.

The merged HY-World scene lives in the batch-0/merged coordinate frame. Frames
that were not part of the stride4 HY-World inputs are taken from the original
COLMAP sparse model, then aligned into the merged frame with a Sim3 estimated
from the shared stride4 frames.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from eval_gaussian_ply import evaluate


IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".JPG", ".JPEG", ".PNG"}


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    return Rotation.from_quat([qvec[1], qvec[2], qvec[3], qvec[0]]).as_matrix()


def rotmat_to_qvec(rot: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(rot).as_quat()  # x, y, z, w
    return np.array([quat[3], quat[0], quat[1], quat[2]], dtype=np.float64)


def c2w_to_colmap(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w2c = np.linalg.inv(c2w)
    return rotmat_to_qvec(w2c[:3, :3]), w2c[:3, 3]


def colmap_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = qvec_to_rotmat(qvec)
    w2c[:3, 3] = tvec
    return np.linalg.inv(w2c)


def read_colmap_images(images_txt: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with open(images_txt) as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            qvec = np.array([float(x) for x in elems[1:5]], dtype=np.float64)
            tvec = np.array([float(x) for x in elems[5:8]], dtype=np.float64)
            name = Path(elems[9]).name
            out[Path(name).stem] = colmap_to_c2w(qvec, tvec)
            f.readline()
    return out


def read_prior_intrinsics(prior_json: Path) -> dict[str, tuple[float, float, float, float]]:
    data = json.loads(prior_json.read_text())
    out = {}
    for entry in data["intrinsics"]:
        k = np.array(entry["matrix"], dtype=np.float64)
        out[str(entry["camera_id"])] = (
            float(k[0, 0]),
            float(k[1, 1]),
            float(k[0, 2]),
            float(k[1, 2]),
        )
    return out


def estimate_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return s, R, t such that dst ~= s * R @ src + t."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src0 = src - src_mean
    dst0 = dst - dst_mean
    cov = (dst0.T @ src0) / len(src)
    u, singular, vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        d[-1, -1] = -1
    rot = u @ d @ vt
    var = (src0 * src0).sum() / len(src)
    scale = float(np.trace(np.diag(singular) @ d) / var)
    trans = dst_mean - scale * (rot @ src_mean)
    return scale, rot, trans


def apply_sim3(c2w: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot @ c2w[:3, :3]
    out[:3, 3] = scale * (rot @ c2w[:3, 3]) + trans
    return out


def write_colmap_scene(
    out_dir: Path,
    image_root: Path,
    frames: list[dict],
    width: int,
    height: int,
    points3d_ply: Path | None = None,
) -> None:
    sparse = out_dir / "sparse" / "0"
    images = out_dir / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    cam_ids: dict[tuple[float, float, float, float], int] = {}
    camera_lines = []
    image_lines = []
    for frame in frames:
        intr = tuple(frame["intrinsics"])
        if intr not in cam_ids:
            cam_ids[intr] = len(cam_ids) + 1
            camera_lines.append(f"{cam_ids[intr]} PINHOLE {width} {height} {' '.join(map(str, intr))}")
        qvec, tvec = c2w_to_colmap(np.array(frame["c2w"], dtype=np.float64))
        image_lines.append(
            f"{frame['image_id']} {' '.join(map(str, qvec))} {' '.join(map(str, tvec))} "
            f"{cam_ids[intr]} {frame['name']}"
        )
        image_lines.append("")
        src = image_root / frame["name"]
        dst = images / frame["name"]
        if not dst.exists():
            dst.symlink_to(src.resolve())

    (sparse / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"# Number of cameras: {len(camera_lines)}\n"
        + "\n".join(camera_lines)
        + "\n"
    )
    (sparse / "images.txt").write_text(
        "# Image list with two lines of data per image:\n"
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        f"# Number of images: {len(frames)}\n"
        + "\n".join(image_lines)
        + "\n"
    )
    if points3d_ply is not None:
        shutil.copy2(points3d_ply, sparse / "points3D.ply")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-scene", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-sparse", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=518)
    parser.add_argument("--sh-degree", type=int, default=0)
    parser.add_argument("--cluster-size", type=int, default=128)
    args = parser.parse_args()

    scene_meta = json.loads((args.merged_scene / "scene_meta.json").read_text())
    trained_ids = set(scene_meta["frame_ids"])
    merged_c2w = {
        f["frame_id"]: np.array(f["c2w_aligned"], dtype=np.float64)
        for f in scene_meta["frames"]
    }
    source_c2w = read_colmap_images(args.source_sparse / "images.txt")
    intrinsics = read_prior_intrinsics(args.source_root / "prior_intrinsics.json")

    common = sorted(trained_ids & source_c2w.keys() & merged_c2w.keys())
    if len(common) < 3:
        raise SystemExit(f"Need at least 3 shared frames to align, got {len(common)}")
    src_centers = np.stack([source_c2w[fid][:3, 3] for fid in common])
    dst_centers = np.stack([merged_c2w[fid][:3, 3] for fid in common])
    scale, rot, trans = estimate_sim3(src_centers, dst_centers)
    aligned_centers = np.stack([apply_sim3(source_c2w[fid], scale, rot, trans)[:3, 3] for fid in common])
    align_rmse = float(np.sqrt(np.mean(np.sum((aligned_centers - dst_centers) ** 2, axis=1))))

    image_files = sorted(p for p in (args.source_root / "images").iterdir() if p.suffix in IMAGE_EXTS)
    frames = []
    for image_id, img in enumerate(image_files, start=1):
        fid = img.stem
        if fid in trained_ids:
            c2w = merged_c2w[fid]
            split = "trained"
        else:
            if fid not in source_c2w:
                continue
            c2w = apply_sim3(source_c2w[fid], scale, rot, trans)
            split = "not_trained"
        frames.append(
            {
                "image_id": image_id,
                "frame_id": fid,
                "name": img.name,
                "split": split,
                "intrinsics": intrinsics[fid],
                "c2w": c2w.tolist(),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    points3d_ply = args.merged_scene / "sparse" / "0" / "points3D.ply"
    write_colmap_scene(
        args.out_dir,
        args.source_root / "images",
        frames,
        args.resolution,
        args.resolution,
        points3d_ply,
    )
    shutil.copy2(args.ply, args.out_dir / "input_gaussians.ply")
    (args.out_dir / "trained_not_trained_meta.json").write_text(
        json.dumps(
            {
                "trained_count": sum(f["split"] == "trained" for f in frames),
                "not_trained_count": sum(f["split"] == "not_trained" for f in frames),
                "sim3_source": str(args.source_sparse),
                "sim3_shared_frames": common,
                "sim3_scale": scale,
                "sim3_rotation": rot.tolist(),
                "sim3_translation": trans.tolist(),
                "sim3_shared_center_rmse": align_rmse,
                "frames": [{"frame_id": f["frame_id"], "name": f["name"], "split": f["split"]} for f in frames],
            },
            indent=2,
        )
        + "\n"
    )

    result = {"ply": str(args.out_dir / "input_gaussians.ply"), "splits": {}}
    for split in ("trained", "not_trained"):
        split_dir = args.out_dir / f"_{split}_scene"
        split_frames = [f for f in frames if f["split"] == split]
        write_colmap_scene(
            split_dir,
            args.source_root / "images",
            split_frames,
            args.resolution,
            args.resolution,
            points3d_ply,
        )
        shutil.copy2(args.ply, split_dir / "input_gaussians.ply")
        split_result = evaluate(
            split_dir,
            split_dir / "input_gaussians.ply",
            resolution=args.resolution,
            sh_degree=args.sh_degree,
            cluster_size=args.cluster_size,
            eval_split=False,
        )
        result["splits"][split] = split_result["splits"]["all"]

    result["split_definition"] = {
        "trained": "The 31 unique frames present in the stride4 merged HY-World scene.",
        "not_trained": "The remaining source frames, aligned from the original COLMAP sparse model by Sim3.",
        "sim3_shared_center_rmse": align_rmse,
    }
    text = json.dumps(result, indent=2)
    print(text)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(text + "\n")


if __name__ == "__main__":
    main()
