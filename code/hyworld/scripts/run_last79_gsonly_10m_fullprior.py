#!/usr/bin/env python3
"""Run last79 GS-only HY-World with injected intrinsics and a 10M save cap.

For each xoff case, this script:

1. selects the last 79 frames from the 125-frame source sequence;
2. writes a matching 79-camera ``prior_intrinsics.json``;
3. runs HY-World with only camera+GS heads enabled;
4. saves Gaussians with ``compress_gs_max_points=10000000``;
5. archives outputs under ``hyworld_runs/merged/{hyoutput,result}/full-prior``.

It does not modify legacy ``hyworld_runs/pool52_merged`` or
``hyworld_runs/stride4_merged``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
SCENE_PREFIX = "indoor_scene_01"


@dataclass(frozen=True)
class Paths:
    xoff: str
    repo: Path
    workspace: Path
    hyworld_code: Path
    model_root: str

    @property
    def slug(self) -> str:
        return f"xoff{self.xoff}"

    @property
    def tag(self) -> str:
        return f"{self.slug}_last79_gsonly_10m"

    @property
    def src_root(self) -> Path:
        return self.repo / "data/worldgen_ablation" / f"{SCENE_PREFIX}_{self.slug}_518"

    @property
    def run_root(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_hyworld_fullprior_last79_stride1_gsonly_10m"

    @property
    def input_root(self) -> Path:
        return self.run_root / "input_last79_stride1"

    @property
    def image_dir(self) -> Path:
        return self.input_root / "images"

    @property
    def prior_path(self) -> Path:
        return self.input_root / "prior_intrinsics.json"

    @property
    def manifest_path(self) -> Path:
        return self.run_root / "batches_last79_stride1_fullprior_gsonly_10m.json"

    @property
    def output_dir(self) -> Path:
        return self.run_root / "output" / "input_last79_stride1_gsonly_10m_fullprior"

    @property
    def ply_path(self) -> Path:
        return self.output_dir / "gaussians.ply"

    @property
    def timing_path(self) -> Path:
        return self.output_dir / "pipeline_timing.json"

    @property
    def archive_hyoutput(self) -> Path:
        return self.repo / "hyworld_runs/merged/hyoutput/full-prior" / self.tag

    @property
    def archive_result(self) -> Path:
        return self.repo / "hyworld_runs/merged/result/full-prior" / self.tag


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare_input(paths: Paths, *, force: bool) -> None:
    src_images = paths.src_root / "images"
    src_prior = paths.src_root / "prior_intrinsics.json"
    if not src_images.is_dir():
        raise FileNotFoundError(f"Missing image directory: {src_images}")
    if not src_prior.is_file():
        raise FileNotFoundError(f"Missing prior intrinsics: {src_prior}")

    if force and paths.run_root.exists():
        shutil.rmtree(paths.run_root)
    if paths.image_dir.exists():
        shutil.rmtree(paths.image_dir)
    paths.image_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(src_images.glob("*.jpeg"))[-79:]
    if len(images) != 79:
        raise ValueError(f"Expected 79 images, got {len(images)} under {src_images}")
    for image in images:
        os.symlink(image.resolve(), paths.image_dir / image.name)

    full_prior = load_json(src_prior)
    by_id = {str(entry["camera_id"]): entry for entry in full_prior["intrinsics"]}
    prior = {
        "num_cameras": len(images),
        "extrinsics": [],
        "intrinsics": [by_id[image.stem] for image in images],
    }
    write_json(paths.prior_path, prior)

    manifest = {
        "scheme": "last79_stride1_gsonly_10m_full_prior",
        "source": str(paths.src_root),
        "stride": 1,
        "selection": "last 79 frames",
        "batches": [
            {
                "batch": 1,
                "name": "input_last79_stride1",
                "count": len(images),
                "img_dir": str(paths.image_dir),
                "prior": str(paths.prior_path),
                "out_dir": str(paths.output_dir),
                "images": [image.name for image in images],
            }
        ],
    }
    write_json(paths.manifest_path, manifest)

    cx_values = [entry["matrix"][0][2] for entry in prior["intrinsics"]]
    print(
        f"prepared {paths.slug}: count={len(images)} "
        f"first={images[0].name} last={images[-1].name} "
        f"cx={min(cx_values):.6g}-{max(cx_values):.6g}"
    )


def run_hyworld(paths: Paths, *, skip_existing: bool) -> None:
    if skip_existing and paths.ply_path.is_file() and paths.timing_path.is_file():
        print(f"skip HY-World: existing {paths.ply_path}")
        return

    env = os.environ.copy()
    env["HF_HOME"] = env.get("HF_HOME", str(paths.workspace / ".hf_home"))
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    )
    py_path = str(paths.hyworld_code.resolve())
    env["PYTHONPATH"] = py_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    cmd = [
        sys.executable,
        "-m",
        "hyworld2.worldrecon.pipeline",
        "--input_path",
        str(paths.image_dir),
        "--pretrained_model_name_or_path",
        paths.model_root,
        "--output_path",
        str(paths.run_root),
        "--strict_output_path",
        str(paths.output_dir),
        "--target_size",
        "518",
        "--enable_bf16",
        "--prior_cam_path",
        str(paths.prior_path),
        "--disable_heads",
        "depth",
        "normal",
        "points",
        "--no_save_depth",
        "--no_save_normal",
        "--no_save_camera",
        "--no_save_points",
        "--no_sky_mask",
        "--no_edge_mask",
        "--compress_gs_max_points",
        "10000000",
        "--no_interactive",
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(paths.repo), check=True, env=env)


def ply_vertex_count(path: Path) -> int:
    with open(path, "rb") as f:
        for _ in range(128):
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("element vertex "):
                return int(line.split()[2])
            if line == "end_header":
                break
    raise ValueError(f"Could not find vertex count in {path}")


def zip_ply(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(src, arcname="gaussians.ply")


def archive(paths: Paths) -> None:
    if not paths.ply_path.is_file():
        raise FileNotFoundError(f"Missing output PLY: {paths.ply_path}")
    if not paths.timing_path.is_file():
        raise FileNotFoundError(f"Missing timing JSON: {paths.timing_path}")

    if paths.archive_hyoutput.exists():
        shutil.rmtree(paths.archive_hyoutput)
    if paths.archive_result.exists():
        shutil.rmtree(paths.archive_result)
    paths.archive_hyoutput.mkdir(parents=True, exist_ok=True)
    paths.archive_result.mkdir(parents=True, exist_ok=True)

    shutil.copy2(paths.manifest_path, paths.archive_hyoutput / paths.manifest_path.name)
    shutil.copy2(paths.prior_path, paths.archive_hyoutput / "prior_intrinsics.json")
    shutil.copytree(paths.run_root / "output", paths.archive_hyoutput / "output")

    shutil.copy2(paths.timing_path, paths.archive_result / "pipeline_timing.json")
    zip_path = paths.archive_result / "gaussians_merged.zip"
    zip_ply(paths.ply_path, zip_path)

    prior = load_json(paths.prior_path)
    timing = load_json(paths.timing_path)
    count = ply_vertex_count(paths.archive_hyoutput / "output/input_last79_stride1_gsonly_10m_fullprior/gaussians.ply")
    cx_values = [entry["matrix"][0][2] for entry in prior["intrinsics"]]
    summary = {
        "case": paths.slug,
        "variant": "last79_stride1_gsonly_full_prior_10m",
        "frames": 79,
        "prior": (
            f"intrinsics loaded 79/79; "
            f"cx range {min(cx_values):.6g}-{max(cx_values):.6g}"
        ),
        "heads": "camera+gs only; depth/normal/points disabled",
        "compress_gs_max_points": 10000000,
        "gaussian_count": count,
        "gaussian_ply": str(
            (paths.archive_hyoutput / "output/input_last79_stride1_gsonly_10m_fullprior/gaussians.ply")
            .relative_to(paths.repo)
        ),
        "gaussians_zip": str(zip_path.relative_to(paths.repo)),
        "timing": timing,
        "manifest": str((paths.archive_hyoutput / paths.manifest_path.name).relative_to(paths.repo)),
        "prior_file": str((paths.archive_hyoutput / "prior_intrinsics.json").relative_to(paths.repo)),
    }
    write_json(paths.archive_result / "summary.json", summary)

    (paths.archive_hyoutput / "README.md").write_text(
        f"# HY-World output: `{paths.slug}` last79 GS-only full-prior 10M\n\n"
        f"Single HY-World run over the last 79 frames of `{paths.slug}`, with matching "
        "`prior_intrinsics.json` passed as `prior_cam_path`. Only camera and GS heads "
        "were enabled; depth, normal, and points heads were disabled. Saved with "
        "`compress_gs_max_points=10000000`.\n\n"
        f"- gaussian_count: {count:,}\n"
        "- output: `output/input_last79_stride1_gsonly_10m_fullprior/gaussians.ply`\n"
    )
    (paths.archive_result / "README.md").write_text(
        f"# Result: `{paths.slug}` last79 GS-only full-prior 10M\n\n"
        "79-frame GS-only full-prior run with the Gaussian save cap set to 10M.\n\n"
        f"- gaussian_count: {count:,}\n"
        f"- inference time: {timing.get('inference', 0):.3f}s\n"
        f"- total time: {timing.get('case_total', 0):.3f}s\n"
        "- `gaussians_merged.zip` contains `gaussians.ply`.\n"
    )
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"Invalid zip: {zip_path}")
    print(f"archived {paths.slug}: {count:,} Gaussians -> {paths.archive_result}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xoff", required=True, help="x offset tag, e.g. +0, -10, -100")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--hyworld-code", type=Path, default=DEFAULT_WORKSPACE / "HY-World-2.0")
    parser.add_argument("--model-root", default="tencent/HY-World-2.0")
    parser.add_argument("--force", action="store_true", help="remove existing scratch run before preparing")
    parser.add_argument("--skip-existing", action="store_true", help="skip HY-World if scratch PLY exists")
    parser.add_argument("--archive-only", action="store_true", help="archive existing scratch outputs only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = Paths(
        xoff=args.xoff,
        repo=args.repo.resolve(),
        workspace=args.workspace.resolve(),
        hyworld_code=args.hyworld_code.resolve(),
        model_root=args.model_root,
    )
    if not args.archive_only:
        prepare_input(paths, force=args.force)
        run_hyworld(paths, skip_existing=args.skip_existing)
    archive(paths)


if __name__ == "__main__":
    main()
