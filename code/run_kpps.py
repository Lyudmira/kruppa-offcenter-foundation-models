#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from kpps.fisheye_rect import infer_largest_valid_rect, rectify_images
from kpps.flow_f import FlowConfig, estimate_fundamentals
from kpps.io import Camera, collect_images, write_camera_txt
from kpps.kruppa import estimate_full_k_traditional, principal_errors, solve_lgc_principal_point
from kpps.tinysr import generate_tinysr_x4_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full KPPS chain: image formation -> RAFT/USAC_MAGSAC Fs -> trad-Kruppa -> LGC-Kruppa."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Raw fisheye or already-rectified input image directory.")
    parser.add_argument("--image-list", type=Path, default=None, help="Optional newline-delimited image list. Entries may be absolute or relative to --input-dir.")
    parser.add_argument("--meta", type=Path, default=None, help="OpenCVFisheye camMeta.json. Required unless --skip-image-formation is used with --camera.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--image-formation",
        choices=("linear", "lanczos4", "tinysr_x4_prewarp_lanczos4_area_x1"),
        default="tinysr_x4_prewarp_lanczos4_area_x1",
    )
    parser.add_argument("--skip-image-formation", action="store_true", help="Treat --input-dir as the rectified image directory.")
    parser.add_argument("--tinysr-x4-dir", type=Path, default=None, help="Directory containing x4 TinySR images named like inputs or 00000000.jpeg.")
    parser.add_argument("--generate-tinysr-x4", action="store_true", help="Generate x4 TinySR images before rectilinear formation.")
    parser.add_argument("--tinysr-dir", type=Path, default=Path("TinySR"))
    parser.add_argument(
        "--tinysr-model-x4",
        type=Path,
        default=Path("TinySR/model_zoo/swinir/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"),
    )
    parser.add_argument("--tinysr-device", default="cuda")
    parser.add_argument("--tinysr-tile", type=int, default=0)
    parser.add_argument("--tinysr-tile-overlap", type=int, default=32)
    parser.add_argument("--grid-width", type=int, default=1800)
    parser.add_argument("--pair-stride", type=int, default=1)
    parser.add_argument("--camera", type=float, nargs=6, metavar=("W", "H", "FX", "FY", "CX", "CY"), default=None)
    parser.add_argument("--raft-max-flow-points", type=int, default=200000)
    parser.add_argument("--raft-ransac-threshold", type=float, default=0.75)
    parser.add_argument("--raft-ransac-iters", type=int, default=20000)
    parser.add_argument("--bidirectional-verify", action="store_true", help="Enable forward-backward RAFT consistency. Uses much more GPU memory at full resolution.")
    parser.add_argument("--progress", action="store_true")
    return parser.parse_args()


def camera_from_args(values: list[float] | None) -> Camera | None:
    if values is None:
        return None
    width, height, fx, fy, cx, cy = values
    return Camera(int(width), int(height), float(fx), float(fy), float(cx), float(cy))


def read_image_list(path: Path, input_dir: Path, *, limit: int = 0) -> list[Path]:
    images = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        candidate = Path(stripped)
        if not candidate.is_absolute():
            candidate = input_dir / candidate
        images.append(candidate)
    if limit > 0:
        images = images[:limit]
    missing = [str(path) for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing images from --image-list:\n" + "\n".join(missing[:20]))
    return images


def copy_rectified_inputs(input_images: list[Path], out_dir: Path, camera: Camera) -> list[Path]:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    write_camera_txt(out_dir / "sparse" / "cameras.txt", camera)
    copied = []
    for idx, image_path in enumerate(input_images):
        dst = images_dir / f"{idx:08d}{image_path.suffix.lower() if image_path.suffix else '.jpeg'}"
        shutil.copy2(image_path, dst)
        copied.append(dst)
    return copied


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_images = (
        read_image_list(args.image_list, args.input_dir, limit=args.limit)
        if args.image_list is not None
        else collect_images(args.input_dir, recursive=args.recursive, limit=args.limit)
    )
    if len(input_images) < 3:
        raise ValueError(f"Need at least three images, got {len(input_images)} from {args.input_dir}")

    target_camera = camera_from_args(args.camera)
    if target_camera is None:
        if args.meta is None:
            raise ValueError("--meta is required when --camera is not provided.")
        target_camera, rect_info = infer_largest_valid_rect(args.meta, grid_width=args.grid_width)
    else:
        rect_info = {"target_camera": target_camera.to_json()}

    if args.skip_image_formation:
        rectified_paths = copy_rectified_inputs(input_images, args.out_dir / "rectified", target_camera)
        image_formation_summary = {"method": "skipped", "num_images": len(rectified_paths), **rect_info}
    else:
        tinysr_x4_dir = args.tinysr_x4_dir
        if args.image_formation == "tinysr_x4_prewarp_lanczos4_area_x1" and args.generate_tinysr_x4:
            tinysr_x4_dir = args.out_dir / "tinysr_x4"
            generate_tinysr_x4_dir(
                input_dir=args.input_dir,
                out_dir=tinysr_x4_dir,
                tinysr_dir=args.tinysr_dir,
                model_path=args.tinysr_model_x4,
                recursive=args.recursive,
                limit=args.limit,
                device=args.tinysr_device,
                tile=args.tinysr_tile,
                tile_overlap=args.tinysr_tile_overlap,
            )
        if args.meta is None:
            raise ValueError("--meta is required for image formation.")
        target_camera, image_formation_summary = rectify_images(
            meta_path=args.meta,
            input_images=input_images,
            out_dir=args.out_dir / "rectified",
            method=args.image_formation,
            target_camera=target_camera,
            tinysr_x4_dir=tinysr_x4_dir,
            grid_width=args.grid_width,
        )
        rectified_paths = collect_images(args.out_dir / "rectified" / "images")

    flow_config = FlowConfig(
        bidirectional_verify=args.bidirectional_verify,
        max_flow_points=args.raft_max_flow_points,
        ransac_threshold=args.raft_ransac_threshold,
        ransac_iterations=args.raft_ransac_iters,
    )
    Fs, pair_stats = estimate_fundamentals(rectified_paths, pair_stride=args.pair_stride, config=flow_config, progress=args.progress)
    K_trad, trad_loss = estimate_full_k_traditional(Fs, width=target_camera.width, height=target_camera.height)
    lgc = solve_lgc_principal_point(Fs, fx=float(K_trad[0, 0]), fy=float(K_trad[1, 1]), camera=target_camera)

    K_gt = target_camera.K
    result = {
        "method": "KPPS",
        "image_formation": image_formation_summary,
        "target_camera": target_camera.to_json(),
        "num_images": len(rectified_paths),
        "num_valid_Fs": len(Fs),
        "pair_stats": pair_stats,
        "trad_kruppa": {
            "K_est": K_trad.tolist(),
            "loss": trad_loss,
            "principal_errors": principal_errors(K_trad, K_gt),
        },
        "lgc_kruppa": {
            **lgc,
            "principal_errors": principal_errors((lgc["cx_est"], lgc["cy_est"]), K_gt),
        },
    }
    fs_path = args.out_dir / "fundamental_matrices.npy"
    np.save(fs_path, np.stack(Fs, axis=0))
    result["fundamental_matrices"] = str(fs_path)
    result_path = args.out_dir / "kpps_result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"result": str(result_path), "lgc_kruppa": result["lgc_kruppa"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
