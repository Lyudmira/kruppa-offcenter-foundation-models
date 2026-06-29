#!/usr/bin/env python3
"""Run and archive the HY-World *pad-prior* 0-iteration ablation.

pad-prior strategy
------------------
Instead of feeding off-center camera priors into HY-World (the "full-prior"
route, which fails because the camera head cannot express an off-center
principal point), we pad the input images so the true principal point lands at
the canvas center. HY-World's hardcoded ``cx = W'/2`` then becomes physically
correct, and the model's *own* output intrinsics are right -- no prior needed.

Stages:
  build     pad the original xoff images so PP -> canvas center (new dataset)
  prepare   build pool52 3x13 inputs from the PADDED set, priors set to null
  hyworld   run WorldMirror batches without prior_cam_path
  merge     merge the three batch Gaussian PLYs using shared predicted cameras
  export    export a ShorterSplatting/COLMAP scene using the MODEL's own
            intrinsics (NOT --use-prior-intrinsics): padded canvas size, cx=W'/2
  eval      evaluate input_gaussians.ply at iter 0 with sh_degree=0
            (this is the quick padded-canvas sanity eval; the headline
             trained/not-trained eval against the ORIGINAL images is run
             separately by run_trained_not_trained_evals.py)
  archive   copy artifacts into hyworld_runs/merged/{hyoutput,result}/pad-prior/

The legacy hyworld_runs/pool52_merged and hyworld_runs/stride4_merged
directories are not modified.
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
BUILD_SCRIPT = REPO_ROOT / "code" / "build_padded_xoff_dataset.py"
POOL52_NAMES = (
    "input_pool52_0_stride4",
    "input_pool52_37_stride4",
    "input_pool52_73_stride4",
)
STAGES = ("build", "prepare", "hyworld", "merge", "export", "eval", "archive")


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
    def orig_src_root(self) -> Path:
        """Original (un-padded) xoff case -- used by the headline eval."""
        return self.repo / "data/worldgen_ablation" / f"{SCENE_PREFIX}_{self.slug}_518"

    @property
    def padded_out_root(self) -> Path:
        return self.repo / "data/worldgen_ablation_padded"

    @property
    def src_root(self) -> Path:
        """Padded dataset that HY-World actually ingests."""
        return self.padded_out_root / f"{SCENE_PREFIX}_{self.slug}_padded"

    @property
    def padding_meta(self) -> Path:
        return self.src_root / "padding_meta.json"

    @property
    def run_root(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_hyworld_padprior"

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
        return self.archive_base / "hyoutput" / "pad-prior" / self.slug

    @property
    def archive_result(self) -> Path:
        return self.archive_base / "result" / "pad-prior" / self.slug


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


def padded_canvas_size(paths: Paths) -> tuple[int, int]:
    meta = json.loads(paths.padding_meta.read_text())
    w, h = meta["padded_size"]
    return int(w), int(h)


def stage_build(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.padding_meta.is_file():
        print(f"skip build: {paths.src_root} exists")
        return
    cmd = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--src-root",
        str(paths.orig_src_root),
        "--out-root",
        str(paths.padded_out_root),
        "--slug",
        paths.slug,
        "--scene",
        SCENE_PREFIX,
    ]
    run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label="build padded dataset")


def stage_prepare(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.manifest.is_file():
        print(f"skip prepare: {paths.manifest} exists")
        return
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code/hyworld/scripts/prepare_pool52_batches.py"),
        "--src-root",
        str(paths.src_root),
        "--run-root",
        str(paths.run_root),
    ]
    run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label="prepare pool52 batches (padded)")
    if not dry_run:
        no_prior_manifest(paths.manifest)
        data = load_manifest(paths.manifest)
        priors = [b["prior"] for b in data["batches"]]
        if priors != [None, None, None]:
            raise RuntimeError(f"Expected all priors to be null, got {priors}")
        print(f"wrote null-prior manifest: {paths.manifest}")


def stage_hyworld(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and all((p / "gaussians.ply").is_file() for p in batch_runs(paths)):
        print("skip hyworld: all batch gaussians exist")
        return
    env = os.environ.copy()
    env["HF_HOME"] = env.get("HF_HOME", str(paths.workspace / ".hf_home"))
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    py_path = str(paths.hyworld_code.resolve())
    env["PYTHONPATH"] = py_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code/hyworld/scripts/run_worldmirror_batches.py"),
        "--manifest",
        str(paths.manifest),
        "--model-root",
        paths.model_root,
        "--summary-out",
        str(paths.summary),
    ]
    if not skip_existing:
        cmd.append("--no-skip-existing")
    run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label="run HY-World pad-prior (null prior)", env=env)


def stage_merge(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and paths.merged_ply.is_file() and paths.merge_json.is_file():
        print("skip merge: merged outputs exist")
        return
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code/hyworld/scripts/merge_runs_shared_cameras.py"),
        "--runs",
        *[str(p) for p in batch_runs(paths)],
        "--inputs",
        *[str(p) for p in batch_inputs(paths, with_images_dir=True)],
        "--out-dir",
        str(paths.merge_dir),
    ]
    run_cmd(
        cmd,
        cwd=REPO_ROOT / "code/hyworld/scripts",
        dry_run=dry_run,
        label="merge pad-prior batches",
    )


def stage_export(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    """Export using the MODEL's own intrinsics (no --use-prior-intrinsics)."""
    scene_meta = paths.colmap_scene / "scene_meta.json"
    if skip_existing and scene_meta.is_file():
        print("skip export: colmap scene exists")
        return
    if dry_run and not paths.padding_meta.is_file():
        new_w, new_h = 0, 0
    else:
        new_w, new_h = padded_canvas_size(paths)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code/hyworld/scripts/export_shortsplatting_scene.py"),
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
        "--width",
        str(new_w),
        "--height",
        str(new_h),
        # NOTE: deliberately NOT --use-prior-intrinsics (model intrinsics are correct).
    ]
    run_cmd(
        cmd,
        cwd=REPO_ROOT / "code/hyworld/scripts",
        dry_run=dry_run,
        label="export eval scene (model intrinsics, padded canvas)",
    )


def stage_eval(paths: Paths, *, dry_run: bool, skip_existing: bool) -> None:
    """Quick padded-canvas sanity eval at iter 0."""
    if skip_existing and paths.eval_json.is_file():
        print("skip eval: iter_00000 json exists")
        return
    cmd = [
        sys.executable,
        str(REPO_ROOT / "code/hyworld/scripts/eval_gaussian_ply.py"),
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
    run_cmd(
        cmd,
        cwd=REPO_ROOT / "code/hyworld/scripts",
        dry_run=dry_run,
        label="0iter eval sh0 (padded canvas sanity)",
    )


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
    meta = json.loads(paths.padding_meta.read_text())
    eval_data = json.loads(paths.eval_json.read_text())
    train = eval_data["splits"]["train"]
    test = eval_data["splits"]["test"]
    (paths.archive_hyoutput / "README.md").write_text(
        f"# HY-World outputs: `{paths.slug}` pad-prior\n\n"
        "HY-WorldMirror was run on the three `pool52_stride4_x3` batches built "
        "from the PADDED dataset (black borders added so the true principal "
        "point sits at the canvas center). `prior` was `null` in the manifest.\n\n"
        f"Padding: {meta['orig_size']} pp={meta['orig_principal_point']} -> "
        f"{meta['padded_size']} pp={meta['padded_principal_point']} "
        f"(center={meta['padded_center']}), pad LRTB={meta['pad_lrtb']}.\n"
    )
    (paths.archive_result / "README.md").write_text(
        f"# Merged result: `{paths.slug}` pad-prior\n\n"
        "Padded-input ablation: HY-World ingests black-border-padded images so "
        "its hardcoded `cx=W'/2` equals the true principal point. The exported "
        "COLMAP scene uses the model's OWN intrinsics (no `--use-prior-intrinsics`) "
        "with the padded canvas size.\n\n"
        "Quick padded-canvas 0-iteration eval (`sh_degree=0`, eval split):\n\n"
        "| split | views | PSNR | SSIM | LPIPS |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| train | {train['num_views']} | {train['psnr']:.4f} | {train['ssim']:.5f} | {train['lpips']:.5f} |\n"
        f"| test | {test['num_views']} | {test['psnr']:.4f} | {test['ssim']:.5f} | {test['lpips']:.5f} |\n\n"
        "NOTE: the headline trained/not-trained comparison vs no-prior is produced "
        "by `run_trained_not_trained_evals.py`, which renders against the ORIGINAL "
        "un-padded images + intrinsics (only `--ply` differs between conditions).\n\n"
        "Files:\n\n"
        "- `gaussians_merged.zip`: zipped merged Gaussian PLY.\n"
        "- `colmap_scene/`: ShorterSplatting/COLMAP scene with `input_gaussians.ply`.\n"
        "- `output/eval/iter_00000.json`: padded-canvas 0-iteration metrics.\n"
        "- `padding_meta.json`: padding parameters.\n"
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
        paths.padding_meta,
    ]:
        ensure_nonempty(path, path.name)

    copytree_replace(paths.output_root, paths.archive_hyoutput / "output")
    copy_file(paths.manifest, paths.archive_hyoutput / paths.manifest.name)
    copy_file(paths.summary, paths.archive_hyoutput / paths.summary.name)

    copytree_replace(paths.colmap_scene, paths.archive_result / "colmap_scene")
    copy_file(paths.merge_json, paths.archive_result / "merge_transforms.json")
    copy_file(paths.padding_meta, paths.archive_result / "padding_meta.json")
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
        raise RuntimeError(f"Archived manifest is not null-prior: {priors}")
    if not zipfile.is_zipfile(paths.archive_result / "gaussians_merged.zip"):
        raise RuntimeError("Archived gaussians_merged.zip is invalid")


def run_stage(paths: Paths, stage: str, *, dry_run: bool, skip_existing: bool) -> None:
    dispatch = {
        "build": stage_build,
        "prepare": stage_prepare,
        "hyworld": stage_hyworld,
        "merge": stage_merge,
        "export": stage_export,
        "eval": stage_eval,
        "archive": stage_archive,
    }
    if stage not in dispatch:
        raise ValueError(stage)
    dispatch[stage](paths, dry_run=dry_run, skip_existing=skip_existing)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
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
