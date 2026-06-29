#!/usr/bin/env python3
"""Run and archive the HY-World no-prior 0-iteration ablation.

This script reproduces the xoff-50 no-prior run used to test whether passing
off-center intrinsics into HY-World changes the initial merged Gaussian result:

  prepare   build pool52 3x13 inputs, then set every manifest prior to null
  hyworld   run WorldMirror batches without prior_cam_path
  merge     merge the three batch Gaussian PLYs using shared predicted cameras
  export    export a ShorterSplatting/COLMAP scene using real prior intrinsics
  eval      evaluate input_gaussians.ply at iter 0 with sh_degree=0
  archive   copy artifacts into hyworld_runs/merged/{hyoutput,result}/no-prior/

The legacy hyworld_runs/pool52_merged and hyworld_runs/stride4_merged directories
are not modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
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
POOL52_NAMES = (
    "input_pool52_0_stride4",
    "input_pool52_37_stride4",
    "input_pool52_73_stride4",
)
STAGES = ("prepare", "hyworld", "merge", "export", "eval", "archive")


@dataclass(frozen=True)
class Paths:
    xoff_tag: str
    repo: Path
    workspace: Path
    hyworld_code: Path
    model_root: str

    @property
    def slug(self) -> str:
        return f"xoff{self.xoff_tag}"

    @property
    def src_root(self) -> Path:
        return self.repo / "data/worldgen_ablation" / f"{SCENE_PREFIX}_{self.slug}_518"

    @property
    def run_root(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_hyworld_noprior"

    @property
    def manifest(self) -> Path:
        return self.run_root / "batches_pool52_3x13_stride4.json"

    @property
    def summary(self) -> Path:
        return self.run_root / "pool52_3x13_stride4_summary.json"

    @property
    def output_root(self) -> Path:
        return self.run_root / "output"

    @property
    def merge_dir(self) -> Path:
        return self.run_root / "merged"

    @property
    def merged_ply(self) -> Path:
        return self.merge_dir / "gaussians_merged.ply"

    @property
    def merge_json(self) -> Path:
        return self.merge_dir / "merge_transforms.json"

    @property
    def colmap_scene(self) -> Path:
        return self.run_root / "colmap_scene"

    @property
    def eval_json(self) -> Path:
        return self.run_root / "eval_iter_00000_sh0.json"

    @property
    def archive_base(self) -> Path:
        return self.repo / "hyworld_runs" / "merged"

    @property
    def archive_hyoutput(self) -> Path:
        return self.archive_base / "hyoutput" / "no-prior" / self.slug

    @property
    def archive_result(self) -> Path:
        return self.archive_base / "result" / "no-prior" / self.slug


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    dry_run: bool,
    label: str,
    env: dict[str, str] | None = None,
) -> None:
    display = " ".join(shlex.quote(c) for c in cmd)
    print(f"== {label}\n{display}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def ensure_nonempty(path: Path, label: str, min_bytes: int = 1) -> None:
    if not path.is_file() or path.stat().st_size < min_bytes:
        raise FileNotFoundError(f"Missing {label}: {path}")


def load_manifest(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_manifest(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def no_prior_manifest(path: Path) -> None:
    data = load_manifest(path)
    for batch in data["batches"]:
        batch["prior"] = None
    write_manifest(path, data)


def batch_runs(paths: Paths) -> list[Path]:
    if paths.manifest.is_file():
        names = [b["name"] for b in load_manifest(paths.manifest)["batches"]]
    else:
        names = list(POOL52_NAMES)
    return [paths.output_root / name for name in names]


def batch_inputs(paths: Paths, *, with_images_dir: bool) -> list[Path]:
    if paths.manifest.is_file():
        names = [b["name"] for b in load_manifest(paths.manifest)["batches"]]
    else:
        names = list(POOL52_NAMES)
    base = [paths.run_root / name for name in names]
    return [p / "images" for p in base] if with_images_dir else base


def stage_prepare(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.manifest.is_file():
        print(f"skip prepare: {paths.manifest} exists")
        return
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "prepare_pool52_batches.py"),
        "--src-root",
        str(paths.src_root),
        "--run-root",
        str(paths.run_root),
    ]
    run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label="prepare pool52 batches")
    if not dry_run:
        no_prior_manifest(paths.manifest)
        data = load_manifest(paths.manifest)
        priors = [b["prior"] for b in data["batches"]]
        if priors != [None, None, None]:
            raise RuntimeError(f"Expected all priors to be null, got {priors}")
        print(f"wrote no-prior manifest: {paths.manifest}")


def stage_hyworld(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and all((p / "gaussians.ply").is_file() for p in batch_runs(paths)):
        print("skip hyworld: all batch gaussians exist")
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
        str(SCRIPT_DIR / "run_worldmirror_batches.py"),
        "--manifest",
        str(paths.manifest),
        "--model-root",
        paths.model_root,
        "--summary-out",
        str(paths.summary),
    ]
    if not skip_existing:
        cmd.append("--no-skip-existing")
    run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label="run HY-World no-prior", env=env)


def stage_merge(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.merged_ply.is_file() and paths.merge_json.is_file():
        print("skip merge: merged outputs exist")
        return
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "merge_runs_shared_cameras.py"),
        "--runs",
        *[str(p) for p in batch_runs(paths)],
        "--inputs",
        *[str(p) for p in batch_inputs(paths, with_images_dir=True)],
        "--out-dir",
        str(paths.merge_dir),
    ]
    run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label="merge no-prior batches")


def stage_export(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    scene_meta = paths.colmap_scene / "scene_meta.json"
    if skip_existing and scene_meta.is_file():
        print("skip export: colmap scene exists")
        return
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "export_shortsplatting_scene.py"),
        "--merge-json",
        str(paths.merge_json),
        "--runs",
        *[str(p) for p in batch_runs(paths)],
        "--inputs",
        *[str(p) for p in batch_inputs(paths, with_images_dir=False)],
        "--gaussians-ply",
        str(paths.merged_ply),
        "--image-root",
        str(paths.src_root / "images"),
        "--out-dir",
        str(paths.colmap_scene),
        "--use-prior-intrinsics",
    ]
    run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label="export eval scene")


def stage_eval(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.eval_json.is_file():
        print("skip eval: iter_00000 json exists")
        return
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "eval_gaussian_ply.py"),
        "-s",
        str(paths.colmap_scene),
        "--ply",
        str(paths.colmap_scene / "input_gaussians.ply"),
        "--sh_degree",
        "0",
        "--eval_split",
        "-o",
        str(paths.eval_json),
    ]
    run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label="0iter eval sh0")


def copytree_replace(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True)


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def zip_merged_ply(src_ply: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(src_ply, arcname="gaussians_merged.ply")


def write_eval_report(eval_json: Path, report_csv: Path) -> None:
    data = json.loads(eval_json.read_text())
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(report_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "iter",
                "split",
                "num_views",
                "psnr",
                "ssim",
                "lpips",
                "gaussian_count",
                "train_sec",
                "ply",
            ],
        )
        writer.writeheader()
        for split, metrics in data["splits"].items():
            writer.writerow(
                {
                    "iter": 0,
                    "split": split,
                    "num_views": metrics["num_views"],
                    "psnr": round(metrics["psnr"], 4),
                    "ssim": round(metrics["ssim"], 5),
                    "lpips": round(metrics["lpips"], 5),
                    "gaussian_count": data["gaussian_count"],
                    "train_sec": 0.0,
                    "ply": data["ply"],
                }
            )


def write_readmes(paths: Paths) -> None:
    merged_readme = paths.archive_base / "README.md"
    if not merged_readme.exists():
        merged_readme.write_text(
            "# HY-World merged layout\n\n"
            "This directory is a forward-compatible layout for paired HY-World "
            "outputs and merged/evaluated results.\n\n"
            "- `hyoutput/`: per-batch HY-World outputs.\n"
            "- `result/`: merged Gaussians, COLMAP exports, and evaluation reports.\n"
            "- `full-prior/`: reserved for runs where camera priors are passed into HY-World.\n"
            "- `no-prior/`: runs where HY-World inference does not receive camera priors.\n\n"
            "The legacy directories `pool52_merged/` and `stride4_merged/` are "
            "intentionally left unchanged.\n"
        )
    (paths.archive_hyoutput / "README.md").write_text(
        f"# HY-World outputs: `{paths.slug}` no-prior\n\n"
        "HY-WorldMirror was run on the usual three `pool52_stride4_x3` batches, "
        "but with `prior` set to `null` in the manifest.\n\n"
        "Outputs:\n\n"
        "- `output/input_pool52_0_stride4`\n"
        "- `output/input_pool52_37_stride4`\n"
        "- `output/input_pool52_73_stride4`\n\n"
        "Each batch contains HY-World `camera_params.json`, depth/normal outputs, "
        "`points.ply`, and `gaussians.ply`.\n"
    )
    eval_data = json.loads(paths.eval_json.read_text())
    train = eval_data["splits"]["train"]
    test = eval_data["splits"]["test"]
    (paths.archive_result / "README.md").write_text(
        f"# Merged result: `{paths.slug}` no-prior\n\n"
        "This is the merged/evaluated result for the HY-World no-prior ablation. "
        "HY-World inference did not receive camera priors. The exported COLMAP "
        "scene still uses the real prior intrinsics, matching the existing "
        "0-iteration evaluation setup.\n\n"
        "0-iteration evaluation (`sh_degree=0`, eval split):\n\n"
        "| split | views | PSNR | SSIM | LPIPS |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| train | {train['num_views']} | {train['psnr']:.4f} | {train['ssim']:.5f} | {train['lpips']:.5f} |\n"
        f"| test | {test['num_views']} | {test['psnr']:.4f} | {test['ssim']:.5f} | {test['lpips']:.5f} |\n\n"
        "Files:\n\n"
        "- `gaussians_merged.zip`: zipped merged Gaussian PLY.\n"
        "- `colmap_scene/`: ShorterSplatting/COLMAP scene with `input_gaussians.ply`.\n"
        "- `output/eval/iter_00000.json`: 0-iteration evaluation metrics.\n"
    )


def stage_archive(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    del skip_existing
    print(f"== archive into {paths.archive_base}")
    if dry_run:
        return
    for path in [
        paths.summary,
        paths.manifest,
        paths.merged_ply,
        paths.merge_json,
        paths.colmap_scene / "scene_meta.json",
        paths.eval_json,
    ]:
        ensure_nonempty(path, path.name)

    for placeholder in [
        paths.archive_base / "hyoutput" / "full-prior" / ".gitkeep",
        paths.archive_base / "result" / "full-prior" / ".gitkeep",
    ]:
        placeholder.parent.mkdir(parents=True, exist_ok=True)
        placeholder.touch()

    copytree_replace(paths.output_root, paths.archive_hyoutput / "output")
    copy_file(paths.manifest, paths.archive_hyoutput / paths.manifest.name)
    copy_file(paths.summary, paths.archive_hyoutput / paths.summary.name)

    copytree_replace(paths.colmap_scene, paths.archive_result / "colmap_scene")
    copy_file(paths.merge_json, paths.archive_result / "merge_transforms.json")
    copy_file(paths.eval_json, paths.archive_result / "output" / "eval" / "iter_00000.json")
    write_eval_report(
        paths.archive_result / "output" / "eval" / "iter_00000.json",
        paths.archive_result / "output" / "eval" / "report.csv",
    )
    zip_merged_ply(paths.merged_ply, paths.archive_result / "gaussians_merged.zip")
    write_readmes(paths)

    manifest = load_manifest(paths.archive_hyoutput / paths.manifest.name)
    priors = [b["prior"] for b in manifest["batches"]]
    if priors != [None, None, None]:
        raise RuntimeError(f"Archived manifest is not no-prior: {priors}")
    if not zipfile.is_zipfile(paths.archive_result / "gaussians_merged.zip"):
        raise RuntimeError("Archived gaussians_merged.zip is invalid")


def run_stage(paths: Paths, stage: str, *, dry_run: bool, skip_existing: bool) -> None:
    if stage == "prepare":
        stage_prepare(paths, dry_run=dry_run, skip_existing=skip_existing)
    elif stage == "hyworld":
        stage_hyworld(paths, dry_run=dry_run, skip_existing=skip_existing)
    elif stage == "merge":
        stage_merge(paths, dry_run=dry_run, skip_existing=skip_existing)
    elif stage == "export":
        stage_export(paths, dry_run=dry_run, skip_existing=skip_existing)
    elif stage == "eval":
        stage_eval(paths, dry_run=dry_run, skip_existing=skip_existing)
    elif stage == "archive":
        stage_archive(paths, dry_run=dry_run, skip_existing=skip_existing)
    else:
        raise ValueError(stage)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xoff", default="-50", help="x offset tag, e.g. -50")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--hyworld-code", type=Path, default=DEFAULT_WORKSPACE / "HY-World-2.0")
    parser.add_argument(
        "--model-root",
        default="tencent/HY-World-2.0",
        help="HF repo id or local weight root for WorldMirrorPipeline.from_pretrained",
    )
    parser.add_argument("--stage", choices=STAGES, action="append", help="run only selected stage(s)")
    parser.add_argument("--archive-only", action="store_true", help="shortcut for --stage archive")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = Paths(
        xoff_tag=args.xoff,
        repo=args.repo.resolve(),
        workspace=args.workspace.resolve(),
        hyworld_code=args.hyworld_code.resolve(),
        model_root=args.model_root,
    )
    stages = ["archive"] if args.archive_only else (args.stage or list(STAGES))
    skip_existing = not args.no_skip_existing
    for stage in stages:
        run_stage(paths, stage, dry_run=args.dry_run, skip_existing=skip_existing)


if __name__ == "__main__":
    main()
