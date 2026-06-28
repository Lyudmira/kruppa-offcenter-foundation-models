from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from .geometry import rank2_normalize_fundamental, sampson_errors
from .io import read_rgb_tensor


@dataclass(frozen=True)
class FlowConfig:
    image_rescale_factor: float | None = None
    bidirectional_verify: bool = True
    consistency_threshold: float = 1.0
    max_flow_points: int = 200000
    ransac_iterations: int = 20000
    ransac_threshold: float = 0.75
    ransac_confidence: float = 0.999
    min_inliers: int = 500
    seed: int = 13
    bidir_cache_dir: Path | None = None


class RaftMatcher:
    def __init__(self, config: FlowConfig):
        if not torch.cuda.is_available():
            raise RuntimeError("RAFT inference requires CUDA in this KPPS implementation.")
        self.config = config
        self.device = torch.device("cuda")
        self.model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(self.device).eval()
        self.transform = Raft_Large_Weights.DEFAULT.transforms()

    @torch.inference_mode()
    def _forward(self, image1: torch.Tensor, image2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image1 = image1.to(self.device)
        image2 = image2.to(self.device)
        if self.config.image_rescale_factor is not None:
            scale = self.config.image_rescale_factor
            image1 = F.interpolate(image1[None], scale_factor=scale)[0]
            image2 = F.interpolate(image2[None], scale_factor=scale)[0]
        transformed = self.transform(image1, image2)
        flows = self.model(transformed[0][None], transformed[1][None])
        flow = flows[-1][0].permute(1, 2, 0).detach()
        if hasattr(self.model, "corr_block") and hasattr(self.model.corr_block, "corr_pyramid"):
            self.model.corr_block.corr_pyramid = []
        height, width = image1.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=self.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=self.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        uv1 = torch.stack([xx, yy], dim=-1).float()
        uv2 = uv1 + flow
        del flows, flow, transformed
        torch.cuda.empty_cache()
        mask = (uv2[..., 0] > 0) & (uv2[..., 0] < width) & (uv2[..., 1] > 0) & (uv2[..., 1] < height)
        if self.config.image_rescale_factor is not None:
            scale = self.config.image_rescale_factor
            uv1 = uv1 / scale
            uv2 = uv2 / scale
            uv1 = F.interpolate(uv1.permute(2, 0, 1)[None], scale_factor=1 / scale)[0].permute(1, 2, 0)
            uv2 = F.interpolate(uv2.permute(2, 0, 1)[None], scale_factor=1 / scale)[0].permute(1, 2, 0)
            mask = F.interpolate(mask[None, None].float(), scale_factor=1 / scale)[0, 0].bool()
        return uv1, uv2, mask

    @torch.inference_mode()
    def match(self, image1_path: Path, image2_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        image1 = read_rgb_tensor(image1_path)
        image2 = read_rgb_tensor(image2_path)
        uv1, uv2, mask = self._forward(image1, image2)
        if self.config.bidirectional_verify:
            torch.cuda.empty_cache()
            back_uv1, back_uv2, _ = self._forward(image2, image1)
            height, width = back_uv2.shape[:2]
            grid = uv2 / torch.tensor([max(width - 1, 1), max(height - 1, 1)], device=self.device)
            grid = grid * 2.0 - 1.0
            reprojected = F.grid_sample(
                back_uv2[None].permute(0, 3, 1, 2),
                grid[None],
                align_corners=True,
            )[0].permute(1, 2, 0)
            mask = mask & ((reprojected - uv1).norm(dim=-1) < self.config.consistency_threshold)
        return uv1[mask].detach().cpu(), uv2[mask].detach().cpu()


def estimate_f_usac(points1: torch.Tensor, points2: torch.Tensor, config: FlowConfig) -> tuple[np.ndarray | None, dict]:
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    if points1.shape[0] > config.max_flow_points:
        indices = torch.randperm(points1.shape[0], generator=generator)[: config.max_flow_points]
        points1 = points1[indices]
        points2 = points2[indices]
    stats: dict[str, float | int | str] = {"num_sampled_points": int(points1.shape[0]), "f_estimator": "usac_magsac"}
    if points1.shape[0] < max(8, config.min_inliers):
        stats["status"] = "too_few_points"
        return None, stats
    p1 = points1.numpy().astype(np.float64)
    p2 = points2.numpy().astype(np.float64)
    F_raw, mask_raw = cv2.findFundamentalMat(
        p1,
        p2,
        cv2.USAC_MAGSAC,
        ransacReprojThreshold=config.ransac_threshold,
        confidence=config.ransac_confidence,
        maxIters=config.ransac_iterations,
    )
    F_est = rank2_normalize_fundamental(F_raw)
    if F_est is None:
        stats["status"] = "degenerate_f"
        return None, stats
    errors = sampson_errors(p1, p2, F_est)
    mask = errors < config.ransac_threshold**2 if mask_raw is None else mask_raw.reshape(-1).astype(bool)
    stats.update(
        {
            "status": "ok",
            "num_inliers": int(np.sum(mask)),
            "inlier_ratio": float(np.mean(mask)),
            "median_sampson": float(np.median(errors)),
            "p95_sampson": float(np.percentile(errors, 95)),
        }
    )
    if int(stats["num_inliers"]) < config.min_inliers:
        stats["status"] = "too_few_inliers"
        return None, stats
    return F_est, stats


def cached_bidir_match_pair(
    image1_path: Path,
    image2_path: Path,
    *,
    config: FlowConfig,
    pair_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if config.bidir_cache_dir is None:
        raise ValueError("cached_bidir_match_pair requires FlowConfig.bidir_cache_dir.")
    cache_dir = Path(config.bidir_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    forward_npz = cache_dir / f"{pair_key}_forward.npz"
    points_npz = cache_dir / f"{pair_key}_points.npz"

    base_args = [
        sys.executable,
        "-m",
        "kpps.flow_f",
        "--image-rescale-factor",
        "none" if config.image_rescale_factor is None else str(config.image_rescale_factor),
        "--consistency-threshold",
        str(config.consistency_threshold),
    ]
    if not forward_npz.exists():
        subprocess.run(
            [
                *base_args,
                "dump-forward",
                "--image1",
                str(image1_path),
                "--image2",
                str(image2_path),
                "--out",
                str(forward_npz),
            ],
            check=True,
        )
    if not points_npz.exists():
        subprocess.run(
            [
                *base_args,
                "verify-backward",
                "--image1",
                str(image1_path),
                "--image2",
                str(image2_path),
                "--forward",
                str(forward_npz),
                "--out",
                str(points_npz),
            ],
            check=True,
        )

    data = np.load(points_npz)
    return torch.from_numpy(data["points1"].astype(np.float32)), torch.from_numpy(data["points2"].astype(np.float32))


def estimate_fundamentals(image_paths: list[Path], *, pair_stride: int = 1, config: FlowConfig | None = None, progress: bool = True) -> tuple[list[np.ndarray], list[dict]]:
    config = config or FlowConfig()
    matcher = None if config.bidir_cache_dir is not None and config.bidirectional_verify else RaftMatcher(config)
    Fs: list[np.ndarray] = []
    stats_list: list[dict] = []
    for idx in range(len(image_paths) - pair_stride):
        image1 = image_paths[idx]
        image2 = image_paths[idx + pair_stride]
        if matcher is None:
            points1, points2 = cached_bidir_match_pair(
                image1,
                image2,
                config=config,
                pair_key=f"pair_{idx:04d}_{idx + pair_stride:04d}",
            )
        else:
            points1, points2 = matcher.match(image1, image2)
        F_est, stats = estimate_f_usac(points1, points2, config)
        stats.update({"pair_index": idx, "image1": str(image1), "image2": str(image2), "num_flow_points": int(points1.shape[0])})
        if F_est is not None:
            Fs.append(F_est)
            stats_list.append(stats)
        if progress:
            print(
                f"pair {idx + 1}/{len(image_paths) - pair_stride} {image1.name}->{image2.name} "
                f"status={stats.get('status')} inliers={stats.get('num_inliers', 0)} ratio={stats.get('inlier_ratio', 0.0):.3f}",
                flush=True,
            )
    if len(Fs) < 2:
        raise ValueError(f"Need at least two valid fundamental matrices; got {len(Fs)}.")
    return Fs, stats_list


def _flow_config_from_cli(args: argparse.Namespace) -> FlowConfig:
    image_rescale_factor = None if args.image_rescale_factor == "none" else float(args.image_rescale_factor)
    return FlowConfig(
        image_rescale_factor=image_rescale_factor,
        bidirectional_verify=False,
        consistency_threshold=float(args.consistency_threshold),
    )


def _dump_forward(args: argparse.Namespace) -> None:
    config = _flow_config_from_cli(args)
    matcher = RaftMatcher(config)
    image1 = read_rgb_tensor(Path(args.image1))
    image2 = read_rgb_tensor(Path(args.image2))
    uv1, uv2, mask = matcher._forward(image1, image2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        uv1=uv1.detach().cpu().numpy().astype(np.float32),
        uv2=uv2.detach().cpu().numpy().astype(np.float32),
        mask=mask.detach().cpu().numpy().astype(bool),
    )


def _verify_backward(args: argparse.Namespace) -> None:
    config = _flow_config_from_cli(args)
    forward = np.load(args.forward)
    uv1 = torch.from_numpy(forward["uv1"].astype(np.float32)).to("cuda")
    uv2 = torch.from_numpy(forward["uv2"].astype(np.float32)).to("cuda")
    mask = torch.from_numpy(forward["mask"].astype(bool)).to("cuda")

    matcher = RaftMatcher(config)
    image1 = read_rgb_tensor(Path(args.image1))
    image2 = read_rgb_tensor(Path(args.image2))
    _back_uv1, back_uv2, _back_mask = matcher._forward(image2, image1)
    height, width = back_uv2.shape[:2]
    grid = uv2 / torch.tensor([max(width - 1, 1), max(height - 1, 1)], device="cuda")
    grid = grid * 2.0 - 1.0
    reprojected = F.grid_sample(
        back_uv2[None].permute(0, 3, 1, 2),
        grid[None],
        align_corners=True,
    )[0].permute(1, 2, 0)
    mask = mask & ((reprojected - uv1).norm(dim=-1) < config.consistency_threshold)
    points1 = uv1[mask].detach().cpu().numpy().astype(np.float32)
    points2 = uv2[mask].detach().cpu().numpy().astype(np.float32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, points1=points1, points2=points2)


def main() -> int:
    parser = argparse.ArgumentParser(description="KPPS RAFT helper subprocess commands.")
    parser.add_argument("--image-rescale-factor", default="none")
    parser.add_argument("--consistency-threshold", type=float, default=1.0)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump = subparsers.add_parser("dump-forward")
    dump.add_argument("--image1", required=True)
    dump.add_argument("--image2", required=True)
    dump.add_argument("--out", required=True)

    verify = subparsers.add_parser("verify-backward")
    verify.add_argument("--image1", required=True)
    verify.add_argument("--image2", required=True)
    verify.add_argument("--forward", required=True)
    verify.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.command == "dump-forward":
        _dump_forward(args)
    elif args.command == "verify-backward":
        _verify_backward(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
