#!/usr/bin/env python3
"""End-to-end xoff ablation pipeline: images → HY-World → merge → ShortSplatting → eval.

Stages (in order):
  prepare   symlink pool52 3×13 batches + manifest
  hyworld   WorldMirror inference (3 batches, ~3× GPU-heavy)
  merge     shared-frame c2w chain merge → gaussians_merged.ply
  export    COLMAP scene + input_gaussians.ply for LiteGS
  train     single LiteGS run with save_epochs checkpoints
  eval      PSNR/SSIM/LPIPS at iter 0 / 2k / 5k / 10k
  publish   copy curated artifacts into hyworld_runs/

Storage (plan A): canonical copy lives under ``hyworld_runs/`` only.
``/workspace/runs/`` is scratch; removed after each case publishes (use ``--keep-runs`` to retain).

Example (all negative cases, one invocation, sequential):
  python run_xoff_pipeline.py --negative

Cases: ``--negative`` → xoff-10, -25, -50, -75, -100 (5 cases, in that order).
``--all`` adds xoff+0 (6 cases).

Case-level skip (default): if ``hyworld_runs/`` already has report + zip + colmap +
pool52 outputs + sh0 for a case, the whole case is skipped (unless ``--stage`` or
``--no-skip-existing``).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

DEFAULT_WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
DEFAULT_HYWORLD = DEFAULT_WORKSPACE / "HY-World-2.0"
DEFAULT_SHORTSPLAT = DEFAULT_WORKSPACE / "ShorterSplatting"

XOFF_TAGS = ("+0", "-10", "-25", "-50", "-75", "-100")
NEGATIVE_TAGS = ("-10", "-25", "-50", "-75", "-100")
SCENE_PREFIX = "indoor_scene_01"
STAGES = ("prepare", "hyworld", "merge", "export", "train", "eval", "publish")
TRAIN_ITERS = (0, 2000, 5000, 10000)
IPE = 200


@dataclass(frozen=True)
class Paths:
    xoff_tag: str
    workspace: Path
    repo: Path
    hyworld_model: Path
    shortsplat: Path

    @property
    def slug(self) -> str:
        return f"xoff{self.xoff_tag}"

    @property
    def src_root(self) -> Path:
        return self.repo / "data/worldgen_ablation" / f"{SCENE_PREFIX}_{self.slug}_518"

    @property
    def hyworld_run(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_hyworld"

    @property
    def manifest(self) -> Path:
        return self.hyworld_run / "batches_pool52_3x13_stride4.json"

    @property
    def merge_dir(self) -> Path:
        return self.hyworld_run / "merge"

    @property
    def merged_ply(self) -> Path:
        return self.merge_dir / "gaussians_merged.ply"

    @property
    def merge_json(self) -> Path:
        return self.merge_dir / "merge_transforms.json"

    @property
    def shortsplat_scene(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_shortsplatting"

    @property
    def train_dir(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_shortsplat_10k"

    @property
    def eval_root(self) -> Path:
        return self.workspace / "runs" / f"{self.slug}_eval_ckpt"

    @property
    def pool52_curated(self) -> Path:
        return self.repo / "hyworld_runs/pool52_merged" / self.slug

    @property
    def merged_curated(self) -> Path:
        return self.repo / "hyworld_runs/stride4_merged" / self.slug


def load_manifest(paths: Paths) -> dict:
    return json.loads(paths.manifest.read_text())


POOL52_NAMES = (
    "input_pool52_0_stride4",
    "input_pool52_37_stride4",
    "input_pool52_73_stride4",
)


def batch_paths(paths: Paths) -> tuple[list[Path], list[Path], list[Path]]:
    if paths.manifest.is_file():
        manifest = load_manifest(paths)
        names = [b["name"] for b in manifest["batches"]]
    else:
        names = list(POOL52_NAMES)
    runs, inputs, outputs = [], [], []
    for name in names:
        inputs.append(paths.hyworld_run / name)
        runs.append(paths.hyworld_run / "output" / name)
        outputs.append(paths.hyworld_run / "output" / name)
    return runs, inputs, outputs


def env_prefix(hyworld_model: Path) -> str:
    return (
        f"export HF_HOME=${{HF_HOME:-/workspace/.hf_home}} "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"PYTHONPATH={hyworld_model.resolve()}"
    )


def iter_to_save_epoch(it: int) -> int:
    """LiteGS CLI only (--save_epochs); on-disk dirs use iter_{it:05d}."""
    epochs = it // IPE
    if it % IPE != 0:
        raise ValueError(f"iter {it} must be multiple of {IPE}")
    return epochs - 1


def stage_prepare(paths: Paths, *, dry_run: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "prepare_pool52_batches.py"),
        "--src-root",
        str(paths.src_root),
        "--run-root",
        str(paths.hyworld_run),
    ]
    return [run_cmd(cmd, cwd=paths.repo, dry_run=dry_run, label=f"[{paths.slug}] prepare")]


def stage_hyworld(paths: Paths, *, dry_run: bool, skip_existing: bool) -> list[str]:
    summary = paths.hyworld_run / "output" / "pool52_3x13_stride4_summary.json"
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "run_worldmirror_batches.py"),
        "--manifest",
        str(paths.manifest),
        "--model-root",
        str(paths.hyworld_model),
        "--summary-out",
        str(summary),
    ]
    if not skip_existing:
        cmd.append("--no-skip-existing")
    return [
        run_cmd(
            cmd,
            cwd=paths.hyworld_model,
            dry_run=dry_run,
            label=f"[{paths.slug}] hyworld",
            shell_prefix=env_prefix(paths.hyworld_model),
        )
    ]


def stage_merge(paths: Paths, *, dry_run: bool, skip_existing: bool) -> list[str]:
    if skip_existing and paths.merged_ply.exists() and paths.merge_json.exists():
        return [f"# [{paths.slug}] merge: skip (merged ply exists)"]
    runs, inputs, _ = batch_paths(paths)
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "merge_runs_shared_cameras.py"),
        "--runs",
        *[str(p) for p in runs],
        "--inputs",
        *[str(p / "images") for p in inputs],
        "--out-dir",
        str(paths.merge_dir),
    ]
    return [run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label=f"[{paths.slug}] merge")]


def stage_export(paths: Paths, *, dry_run: bool, skip_existing: bool) -> list[str]:
    scene_meta = paths.shortsplat_scene / "scene_meta.json"
    if skip_existing and scene_meta.exists():
        return [f"# [{paths.slug}] export: skip (colmap scene exists)"]
    runs, inputs, _ = batch_paths(paths)
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "export_shortsplatting_scene.py"),
        "--merge-json",
        str(paths.merge_json),
        "--runs",
        *[str(p) for p in runs],
        "--inputs",
        *[str(p) for p in inputs],
        "--gaussians-ply",
        str(paths.merged_ply),
        "--image-root",
        str(paths.src_root / "images"),
        "--out-dir",
        str(paths.shortsplat_scene),
        "--use-prior-intrinsics",
    ]
    return [run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label=f"[{paths.slug}] export")]


def stage_train(paths: Paths, *, dry_run: bool, skip_existing: bool) -> list[str]:
    finish = paths.train_dir / "point_cloud" / "finish" / "point_cloud.ply"
    if skip_existing and finish.exists():
        return [f"# [{paths.slug}] train: skip (finish ply exists)"]
    save_epochs = sorted({iter_to_save_epoch(it) for it in TRAIN_ITERS if it > 0})
    cmd = [
        sys.executable,
        str(paths.shortsplat / "example_train.py"),
        "-s",
        str(paths.shortsplat_scene),
        "-m",
        str(paths.train_dir),
        "--init_ply",
        str(paths.shortsplat_scene / "input_gaussians.ply"),
        "--iterations",
        str(max(TRAIN_ITERS)),
        "--position_lr_max_steps",
        str(max(TRAIN_ITERS)),
        "--sh_degree",
        "3",
        "--resolution",
        "518",
        "--save_epochs",
        *[str(e) for e in save_epochs],
        "--checkpoint_epochs",
        *[str(e) for e in save_epochs],
    ]
    return [run_cmd(cmd, cwd=paths.shortsplat, dry_run=dry_run, label=f"[{paths.slug}] train")]


def stage_eval(paths: Paths, *, dry_run: bool, skip_existing: bool) -> list[str]:
    report = paths.eval_root / "report.csv"
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "build_iter_report.py"),
        "-s",
        str(paths.shortsplat_scene),
        "--init-ply",
        str(paths.shortsplat_scene / "input_gaussians.ply"),
        "--runs-root",
        str(paths.eval_root),
        "--model-dir",
        str(paths.train_dir),
        "--iters",
        *[str(it) for it in TRAIN_ITERS],
        "--skip-train",
        "--eval-split",
        "-o",
        str(report),
    ]
    if skip_existing and report.exists():
        return [f"# [{paths.slug}] eval: skip (report.csv exists)"]
    return [run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label=f"[{paths.slug}] eval")]


def scratch_dirs(paths: Paths) -> list[Path]:
    return [paths.hyworld_run, paths.shortsplat_scene, paths.train_dir, paths.eval_root]


def first_existing_file(candidates: list[Path], *, min_bytes: int = 1) -> Path | None:
    for path in candidates:
        if path.is_file() and path.stat().st_size >= min_bytes:
            return path
    return None


def case_completion_status(paths: Paths) -> tuple[bool, list[str]]:
    """Return (complete, missing artifacts) using canonical hyworld_runs/ layout."""
    required = {
        "pool52 batch outputs (×3)": paths.pool52_curated / "output",
        "merge zip": paths.merged_curated / "gaussians_merged.zip",
        "merge transforms": paths.merged_curated / "merge_transforms.json",
        "colmap scene": paths.merged_curated / "colmap_scene" / "scene_meta.json",
        "10k sh0 ply": paths.merged_curated / "output" / "10kiter" / "point_cloud_sh0.ply",
        "eval report": paths.merged_curated / "output" / "eval" / "report.csv",
    }
    missing: list[str] = []
    batches = list((paths.pool52_curated / "output").glob("input_pool52_*_stride4"))
    if len(batches) < 3:
        missing.append(f"pool52 batch outputs (×3) (found {len(batches)})")
    zip_path = paths.merged_curated / "gaussians_merged.zip"
    if not zip_path.is_file() or zip_path.stat().st_size < 1_000_000:
        missing.append("merge zip")
    for label, path in required.items():
        if label.startswith("pool52"):
            continue
        if label == "merge zip":
            continue
        if not path.is_file():
            missing.append(label)
    return len(missing) == 0, missing


def is_case_complete(paths: Paths) -> bool:
    complete, _ = case_completion_status(paths)
    return complete


def resolve_merged_ply(paths: Paths) -> Path:
    found = first_existing_file(
        [
            paths.merged_ply,
            paths.merged_curated / "colmap_scene" / "input_gaussians.ply",
            paths.shortsplat_scene / "input_gaussians.ply",
        ],
        min_bytes=1_000_000,
    )
    if found is None:
        raise FileNotFoundError(
            f"[{paths.slug}] no merged gaussians ply in scratch or hyworld_runs "
            f"(tried {paths.merged_ply}, colmap_scene/input_gaussians.ply)"
        )
    return found


def stage_publish(paths: Paths, *, dry_run: bool, clean_runs: bool) -> list[str]:
    """Publish once into hyworld_runs/; optionally delete /workspace/runs scratch."""
    lines: list[str] = []
    summary = paths.hyworld_run / "output" / "pool52_3x13_stride4_summary.json"
    pool_out = paths.pool52_curated / "output"
    merged_out = paths.merged_curated
    colmap_store = merged_out / "colmap_scene"
    train_out = merged_out / "output/10kiter"
    eval_out = merged_out / "output/eval"
    finish_ply = first_existing_file(
        [
            paths.train_dir / "point_cloud/finish/point_cloud.ply",
            train_out / "point_cloud/finish/point_cloud.ply",
        ],
        min_bytes=1_000_000,
    )
    sh0_ply = train_out / "point_cloud_sh0.ply"
    zip_path = merged_out / "gaussians_merged.zip"
    merged_ply = resolve_merged_ply(paths) if not dry_run else paths.merged_ply

    copies = [
        (paths.manifest, paths.pool52_curated / paths.manifest.name),
        (summary, paths.pool52_curated / "pool52_3x13_stride4_summary.json"),
        (paths.merge_json, merged_out / "merge_transforms.json"),
    ]
    _, _, outputs = batch_paths(paths)
    for src in outputs:
        copies.append((src, pool_out / src.name))

    for src, dst in copies:
        lines.append(publish_copy(src, dst, dry_run=dry_run, optional=True))

    lines.append(
        publish_zip(
            merged_ply,
            zip_path,
            dry_run=dry_run,
            label=f"[{paths.slug}] zip merged ply",
            min_zip_bytes=1_000_000,
        )
    )
    if paths.shortsplat_scene.exists() or dry_run:
        lines.append(
            publish_copytree(
                paths.shortsplat_scene,
                colmap_store,
                dry_run=dry_run,
                label=f"[{paths.slug}] colmap scene",
                optional=True,
            )
        )
    elif not colmap_store.is_dir():
        lines.append(f"# [{paths.slug}] colmap: skip (no scratch, no colmap_scene)")

    if finish_ply is not None or sh0_ply.is_file() or dry_run:
        lines.append(
            publish_cmd_export_sh0(
                finish_ply or paths.train_dir / "point_cloud/finish/point_cloud.ply",
                sh0_ply,
                dry_run=dry_run,
                label=f"[{paths.slug}] export sh0",
                optional=finish_ply is None,
            )
        )
        for name in ("training_time.txt", "gaussian_count.txt"):
            src = paths.train_dir / name
            lines.append(publish_copy(src, train_out / name, dry_run=dry_run, optional=True))
        pc_root = paths.train_dir / "point_cloud"
        if pc_root.is_dir() or dry_run:
            lines.append(
                publish_copytree(
                    pc_root,
                    train_out / "point_cloud",
                    dry_run=dry_run,
                    label=f"[{paths.slug}] train checkpoints",
                    optional=True,
                )
            )

    report = first_existing_file([paths.eval_root / "report.csv", eval_out / "report.csv"])
    if report is not None and report.resolve() != (eval_out / "report.csv").resolve():
        lines.append(publish_copy(report, eval_out / "report.csv", dry_run=dry_run, optional=True))
    elif report is not None:
        lines.append(f"OK [{paths.slug}] eval report already in hyworld_runs")
    elif dry_run:
        lines.append(publish_copy(paths.eval_root / "report.csv", eval_out / "report.csv", dry_run=True))
    metrics_dir = paths.eval_root / "eval"
    for src in sorted(metrics_dir.glob("iter_*.json")) if metrics_dir.is_dir() else []:
        lines.append(publish_copy(src, eval_out / src.name, dry_run=dry_run))
    if dry_run and not metrics_dir.is_dir():
        lines.append(
            publish_copy(
                metrics_dir / "iter_00000.json",
                eval_out / "iter_00000.json",
                dry_run=True,
            )
        )

    if clean_runs:
        for d in scratch_dirs(paths):
            lines.append(clean_scratch_dir(d, dry_run=dry_run, label=f"[{paths.slug}] clean {d.name}"))

    return lines


def clean_scratch_dir(path: Path, *, dry_run: bool, label: str) -> str:
    if dry_run:
        return f"DRY-RUN {label}: rm -rf {path}"
    if path.exists():
        subprocess.run(["rm", "-rf", str(path)], check=True)
    return f"OK {label}"


def publish_copytree(
    src: Path, dst: Path, *, dry_run: bool, label: str, optional: bool = False
) -> str:
    if dry_run:
        return f"DRY-RUN {label}: cp -a {src} {dst}"
    if not src.exists():
        if optional and dst.exists():
            return f"OK {label}: keep existing {dst}"
        raise FileNotFoundError(f"publish_copytree missing source: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        subprocess.run(["rm", "-rf", str(dst)], check=True)
    subprocess.run(["cp", "-a", str(src), str(dst)], check=True)
    return f"OK {label}: {dst}"


def publish_copy(src: Path, dst: Path, *, dry_run: bool, optional: bool = False) -> str:
    rel = dst.relative_to(REPO_ROOT) if dst.is_relative_to(REPO_ROOT) else dst
    display = f"mkdir -p {shlex.quote(str(dst.parent))} && cp -a {shlex.quote(str(src))} {shlex.quote(str(dst))}"
    if dry_run:
        return f"DRY-RUN publish {rel}: {display}"
    if not src.exists():
        if optional and dst.exists():
            return f"OK publish {rel}: keep existing"
        raise FileNotFoundError(f"publish_copy missing source: {src}")
    if src.resolve() == dst.resolve():
        return f"OK publish {rel}: already in place"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", str(src), str(dst)], check=True)
    return f"OK publish {rel}"


def publish_zip(
    src_ply: Path,
    zip_path: Path,
    *,
    dry_run: bool,
    label: str,
    min_zip_bytes: int = 0,
) -> str:
    if dry_run:
        return f"DRY-RUN {label}: zip {src_ply} → {zip_path}"
    if zip_path.is_file() and zip_path.stat().st_size >= min_zip_bytes:
        return f"OK {label}: keep existing {zip_path}"
    if not src_ply.is_file():
        raise FileNotFoundError(f"publish_zip missing source ply: {src_ply}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(src_ply, arcname="gaussians_merged.ply")
    return f"OK {label}: {zip_path}"


def publish_cmd_export_sh0(
    src: Path, dst: Path, *, dry_run: bool, label: str, optional: bool = False
) -> str:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "export_ply_sh0.py"),
        str(src),
        "-o",
        str(dst),
    ]
    if not dry_run and not src.exists():
        if optional and dst.is_file() and dst.stat().st_size > 1_000_000:
            return f"OK {label}: keep existing {dst}"
        raise FileNotFoundError(f"export sh0 missing source: {src}")
    return run_cmd(cmd, cwd=SCRIPT_DIR, dry_run=dry_run, label=label)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    dry_run: bool,
    label: str,
    shell_prefix: str = "",
) -> str:
    if shell_prefix:
        full = f"{shell_prefix} && {' '.join(shlex.quote(c) for c in cmd)}"
        if dry_run:
            return f"DRY-RUN {label}: {full}"
        subprocess.run(full, cwd=str(cwd), check=True, shell=True, executable="/bin/bash")
        return f"OK {label}"
    display = " ".join(shlex.quote(c) for c in cmd)
    if dry_run:
        return f"DRY-RUN {label}: {display}"
    subprocess.run(cmd, cwd=str(cwd), check=True)
    return f"OK {label}"


def run_stage(
    paths: Paths,
    stage: str,
    *,
    dry_run: bool,
    skip_existing: bool,
    clean_runs: bool,
) -> list[str]:
    if stage == "prepare":
        return stage_prepare(paths, dry_run=dry_run)
    if stage == "hyworld":
        if not paths.manifest.exists() and not dry_run:
            raise FileNotFoundError(f"Missing manifest: {paths.manifest} (run prepare first)")
        return stage_hyworld(paths, dry_run=dry_run, skip_existing=skip_existing)
    if stage == "merge":
        return stage_merge(paths, dry_run=dry_run, skip_existing=skip_existing)
    if stage == "export":
        return stage_export(paths, dry_run=dry_run, skip_existing=skip_existing)
    if stage == "train":
        return stage_train(paths, dry_run=dry_run, skip_existing=skip_existing)
    if stage == "eval":
        return stage_eval(paths, dry_run=dry_run, skip_existing=skip_existing)
    if stage == "publish":
        return stage_publish(paths, dry_run=dry_run, clean_runs=clean_runs)
    raise ValueError(f"Unknown stage: {stage}")


def validate_hyworld_import(hyworld_model: Path) -> str | None:
    import sys

    root = str(hyworld_model.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import hyworld2  # noqa: F401
    except ImportError as exc:
        return f"cannot import hyworld2 from {hyworld_model}: {exc}"
    return None


def validate_inputs(paths: Paths, *, stages: tuple[str, ...]) -> list[str]:
    issues = []
    if not paths.src_root.is_dir():
        issues.append(f"missing src_root: {paths.src_root}")
    else:
        n = len(list((paths.src_root / "images").glob("*.jpeg")))
        if n != 125:
            issues.append(f"{paths.src_root}: expected 125 images, got {n}")
        if not (paths.src_root / "prior_intrinsics.json").is_file():
            issues.append(f"missing prior_intrinsics.json under {paths.src_root}")
    if not paths.hyworld_model.is_dir():
        issues.append(f"missing HY-World model root: {paths.hyworld_model}")
    if not paths.shortsplat.is_dir():
        issues.append(f"missing ShorterSplatting root: {paths.shortsplat}")
    if "hyworld" in stages:
        err = validate_hyworld_import(paths.hyworld_model)
        if err:
            issues.append(err)
    return issues


_LONG_OPTS = {
    "-xoff",
    "-negative",
    "-all",
    "-stage",
    "-from-stage",
    "-dry-run",
    "-no-skip-existing",
    "-keep-runs",
    "-workspace",
    "-repo",
    "-hyworld-model",
    "-shortsplat",
}


def normalize_argv(argv: list[str]) -> list[str]:
    """Accept ``-xoff`` / ``-from-stage`` (single dash) as aliases for ``--``."""
    out: list[str] = []
    for arg in argv:
        if arg in _LONG_OPTS:
            out.append("-" + arg)
        else:
            out.append(arg)
    return out


def main() -> None:
    sys.argv = [sys.argv[0], *normalize_argv(sys.argv[1:])]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--xoff", choices=XOFF_TAGS, help="single xoff case tag, e.g. +0 or -10")
    group.add_argument("--negative", action="store_true", help="xoff-10, -25, -50, -75, -100")
    group.add_argument("--all", action="store_true", help="all six ablation cases")
    parser.add_argument("--stage", choices=STAGES, help="run only this stage")
    parser.add_argument("--from-stage", choices=STAGES, help="run this stage through publish")
    parser.add_argument("--dry-run", action="store_true", help="print commands only; never launch GPU work")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument(
        "--keep-runs",
        action="store_true",
        help="keep /workspace/runs scratch after publish (default: delete)",
    )
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--hyworld-model", type=Path, default=DEFAULT_HYWORLD)
    parser.add_argument("--shortsplat", type=Path, default=DEFAULT_SHORTSPLAT)
    args = parser.parse_args()

    if args.all:
        tags = list(XOFF_TAGS)
    elif args.negative:
        tags = list(NEGATIVE_TAGS)
    else:
        tags = [args.xoff]
    if args.stage:
        stages = [args.stage]
    elif args.from_stage:
        start = STAGES.index(args.from_stage)
        stages = list(STAGES[start:])
    else:
        stages = list(STAGES)

    skip_existing = not args.no_skip_existing
    clean_runs = not args.keep_runs
    all_lines: list[str] = []

    print(
        f"Pipeline plan: cases={[f'xoff{t}' for t in tags]} "
        f"({len(tags)} sequential) stages={stages} "
        f"canonical=hyworld_runs clean_runs={clean_runs} dry_run={args.dry_run}"
    )
    print()

    for tag in tags:
        paths = Paths(
            xoff_tag=tag,
            workspace=args.workspace,
            repo=args.repo,
            hyworld_model=args.hyworld_model,
            shortsplat=args.shortsplat,
        )
        issues = validate_inputs(paths, stages=tuple(stages))
        if issues:
            print(f"=== xoff{tag} VALIDATION ISSUES ===")
            for issue in issues:
                print(f"  - {issue}")
            if not args.dry_run:
                raise SystemExit(1)
            print()

        if skip_existing and args.stage is None and is_case_complete(paths):
            print(f"=== xoff{tag} SKIP (complete in hyworld_runs) ===")
            print(f"  canonical: {paths.merged_curated}")
            print()
            continue

        for stage in stages:
            print(f"=== xoff{tag} / {stage} ===")
            try:
                lines = run_stage(
                    paths,
                    stage,
                    dry_run=args.dry_run,
                    skip_existing=skip_existing,
                    clean_runs=clean_runs,
                )
            except FileNotFoundError as exc:
                if args.dry_run:
                    lines = [f"DRY-RUN skip: {exc}"]
                else:
                    raise
            for line in lines:
                print(line)
                all_lines.append(line)
            print()

    if args.dry_run:
        print(f"Total commands/steps: {len(all_lines)} (dry-run, nothing executed)")


if __name__ == "__main__":
    main()