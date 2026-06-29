#!/usr/bin/env python3
"""Render metrics (PSNR / SSIM / LPIPS) for a 3DGS PLY against a COLMAP scene."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import lpip, psnr, ssim

# LiteGS lives in ShorterSplatting checkout on this instance.
sys.path.insert(0, "/workspace/ShorterSplatting")
import litegs  # noqa: E402


def evaluate(
    source_path: Path,
    ply_path: Path,
    images: str = "images",
    resolution: int = 518,
    sh_degree: int = 3,
    cluster_size: int = 128,
    eval_split: bool = False,
) -> dict:
    cameras_info, camera_frames, _, _ = litegs.io_manager.load_colmap_result(
        str(source_path), images
    )
    for frame in camera_frames:
        frame.load_image(resolution)

    if eval_split:
        training_frames = [c for i, c in enumerate(camera_frames) if i % 8 != 0]
        test_frames = [c for i, c in enumerate(camera_frames) if i % 8 == 0]
        splits = {"train": training_frames, "test": test_frames}
    else:
        splits = {"all": camera_frames}

    xyz, scale, rot, sh_0, sh_rest, opacity = litegs.io_manager.load_ply(
        str(ply_path), sh_degree
    )
    xyz = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    scale = torch.tensor(scale, dtype=torch.float32, device="cuda")
    rot = torch.tensor(rot, dtype=torch.float32, device="cuda")
    sh_0 = torch.tensor(sh_0, dtype=torch.float32, device="cuda")
    sh_rest = torch.tensor(sh_rest, dtype=torch.float32, device="cuda")
    opacity = torch.tensor(opacity, dtype=torch.float32, device="cuda")

    cluster_origin = cluster_extend = None
    if cluster_size > 0:
        xyz, scale, rot, sh_0, sh_rest, opacity = litegs.scene.point.spatial_refine(
            False, None, xyz, scale, rot, sh_0, sh_rest, opacity
        )
        xyz, scale, rot, sh_0, sh_rest, opacity = litegs.scene.cluster.cluster_points(
            cluster_size, xyz, scale, rot, sh_0, sh_rest, opacity
        )
        cluster_origin, cluster_extend = litegs.scene.cluster.get_cluster_AABB(
            xyz, scale.exp(), torch.nn.functional.normalize(rot, dim=0)
        )

    ssim_m = ssim.StructuralSimilarityIndexMeasure(data_range=(0.0, 1.0)).cuda()
    psnr_m = psnr.PeakSignalNoiseRatio(data_range=(0.0, 1.0)).cuda()
    lpips_m = lpip.LearnedPerceptualImagePatchSimilarity(net_type="vgg").cuda()

    pp = litegs.arguments.PipelineParams.get_class_default_obj()
    pp.cluster_size = cluster_size
    op = litegs.arguments.OptimizationParams.get_class_default_obj()

    gaussian_count = int(xyz.shape[1] * xyz.shape[2])
    out: dict = {"ply": str(ply_path), "gaussian_count": gaussian_count, "splits": {}}

    for split_name, frames in splits.items():
        dataset = litegs.data.CameraFrameDataset(
            cameras_info, frames, resolution, pp.device_preload
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        psnr_list, ssim_list, lpips_list = [], [], []
        for view_matrix, proj_matrix, frustumplane, gt_image, _ in loader:
            view_matrix = view_matrix.cuda()
            proj_matrix = proj_matrix.cuda()
            frustumplane = frustumplane.cuda()
            gt_image = gt_image.cuda() / 255.0

            _, cx, cs, cr, csh0, cshrest, cop = litegs.render.render_preprocess(
                cluster_origin,
                cluster_extend,
                frustumplane,
                xyz,
                scale,
                rot,
                sh_0,
                sh_rest,
                opacity,
                op,
                pp,
            )
            img, _, _, _, _, _, _ = litegs.render.render(
                view_matrix,
                proj_matrix,
                cx,
                cs,
                cr,
                csh0,
                cshrest,
                cop,
                sh_degree,
                gt_image.shape[2:],
                pp,
                False,
            )
            psnr_list.append(psnr_m(img, gt_image).unsqueeze(0))
            ssim_list.append(ssim_m(img, gt_image).unsqueeze(0))
            lpips_list.append(lpips_m(img, gt_image).unsqueeze(0))

        out["splits"][split_name] = {
            "num_views": len(frames),
            "psnr": float(torch.cat(psnr_list).mean()),
            "ssim": float(torch.cat(ssim_list).mean()),
            "lpips": float(torch.cat(lpips_list).mean()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("-i", "--images", default="images")
    parser.add_argument("-r", "--resolution", type=int, default=518)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--cluster_size", type=int, default=128)
    parser.add_argument("--eval_split", action="store_true")
    parser.add_argument("-o", "--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = evaluate(
        args.source,
        args.ply,
        args.images,
        args.resolution,
        args.sh_degree,
        args.cluster_size,
        args.eval_split,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text)


if __name__ == "__main__":
    main()