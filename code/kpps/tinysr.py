from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from .io import collect_images, write_bgr

WINDOW_SIZE = 8


def _import_swinir(tinysr_dir: Path):
    if str(tinysr_dir) not in sys.path:
        sys.path.insert(0, str(tinysr_dir))
    from models.network_swinir import SwinIR as Net

    return Net


def load_tinysr_x4_model(tinysr_dir: Path, model_path: Path, *, device: str = "cuda") -> tuple[torch.nn.Module, torch.device]:
    if not (tinysr_dir / "models" / "network_swinir.py").exists():
        raise FileNotFoundError(f"TinySR SwinIR source not found: {tinysr_dir}")
    if not model_path.exists():
        raise FileNotFoundError(f"TinySR checkpoint not found: {model_path}")
    torch_device = torch.device(device if not device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    net = _import_swinir(tinysr_dir)
    model = net(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="nearest+conv",
        resi_connection="1conv",
    )
    checkpoint = torch.load(model_path, map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model.to(torch_device), torch_device


def _run_tiles(image: torch.Tensor, model: torch.nn.Module, *, scale: int, tile: int, tile_overlap: int) -> torch.Tensor:
    if tile <= 0:
        return model(image)
    _, channels, height, width = image.shape
    tile = min(tile, height, width)
    if tile % WINDOW_SIZE != 0:
        raise ValueError("tile must be a multiple of 8")
    stride = tile - tile_overlap
    if stride <= 0:
        raise ValueError("tile_overlap must be smaller than tile")
    h_idx = list(range(0, height - tile, stride)) + [height - tile]
    w_idx = list(range(0, width - tile, stride)) + [width - tile]
    output = torch.zeros(1, channels, height * scale, width * scale, device=image.device)
    weight = torch.zeros_like(output)
    for y in h_idx:
        for x in w_idx:
            patch = image[..., y : y + tile, x : x + tile]
            out_patch = model(patch)
            output[..., y * scale : (y + tile) * scale, x * scale : (x + tile) * scale].add_(out_patch)
            weight[..., y * scale : (y + tile) * scale, x * scale : (x + tile) * scale].add_(1.0)
    return output / weight


def upscale_image_x4(image_path: Path, model: torch.nn.Module, device: torch.device, *, tile: int = 0, tile_overlap: int = 32) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    array = image.astype(np.float32) / 255.0
    array = np.transpose(array[:, :, [2, 1, 0]], (2, 0, 1))
    tensor = torch.from_numpy(array).float().unsqueeze(0).to(device)
    with torch.no_grad():
        _, _, old_h, old_w = tensor.shape
        h_pad = (old_h // WINDOW_SIZE + 1) * WINDOW_SIZE - old_h
        w_pad = (old_w // WINDOW_SIZE + 1) * WINDOW_SIZE - old_w
        tensor = torch.cat([tensor, torch.flip(tensor, [2])], dim=2)[:, :, : old_h + h_pad, :]
        tensor = torch.cat([tensor, torch.flip(tensor, [3])], dim=3)[:, :, :, : old_w + w_pad]
        output = _run_tiles(tensor, model, scale=4, tile=tile, tile_overlap=tile_overlap)
        output = output[..., : old_h * 4, : old_w * 4]
    out = output.squeeze(0).float().cpu().clamp_(0, 1).numpy()
    out = np.transpose(out[[2, 1, 0], :, :], (1, 2, 0))
    return (out * 255.0).round().astype(np.uint8)


def generate_tinysr_x4_dir(
    *,
    input_dir: Path,
    out_dir: Path,
    tinysr_dir: Path,
    model_path: Path,
    input_images: list[Path] | None = None,
    recursive: bool = False,
    limit: int = 0,
    device: str = "cuda",
    tile: int = 0,
    tile_overlap: int = 32,
) -> list[Path]:
    images = input_images if input_images is not None else collect_images(input_dir, recursive=recursive, limit=limit)
    model, torch_device = load_tinysr_x4_model(tinysr_dir, model_path, device=device)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for idx, image_path in enumerate(images):
        output = upscale_image_x4(image_path, model, torch_device, tile=tile, tile_overlap=tile_overlap)
        out_path = out_dir / f"{idx:08d}.jpeg"
        write_bgr(out_path, output)
        outputs.append(out_path)
    return outputs
