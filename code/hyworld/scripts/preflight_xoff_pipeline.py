#!/usr/bin/env python3
"""Smoke-test every pipeline stage without long GPU jobs."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
WORKSPACE = Path("/workspace")
HYWORLD = WORKSPACE / "HY-World-2.0"
SHORTSPLAT = WORKSPACE / "ShorterSplatting"
NEGATIVE = ("-10", "-25", "-50", "-75", "-100")
SCENE_PREFIX = "indoor_scene_01"


def ok(msg: str) -> None:
    print(f"  OK  {msg}")


def fail(msg: str) -> None:
    print(f"  FAIL {msg}")
    raise SystemExit(1)


def check(name: str, fn) -> None:
    print(f"\n=== {name} ===")
    try:
        fn()
        ok(name)
    except Exception as exc:
        fail(f"{name}: {type(exc).__name__}: {exc}")


def main() -> None:
    sys.path.insert(0, str(SCRIPT_DIR))
    import run_xoff_pipeline as rx
    errors: list[str] = []

    print("=== 0. full dry-run (--negative) ===")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "run_xoff_pipeline.py"), "--negative", "--dry-run"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        fail(f"dry-run exit {proc.returncode}\n{proc.stderr[-2000:]}")
    n_dry = proc.stdout.count("DRY-RUN")
    ok(f"dry-run completed ({n_dry} steps)")

    print("\n=== 1. inputs (6 cases) ===")
    for tag in NEGATIVE:
        src = REPO / "data/worldgen_ablation" / f"{SCENE_PREFIX}_xoff{tag}_518"
        n = len(list((src / "images").glob("*.jpeg")))
        if n != 125:
            errors.append(f"xoff{tag}: {n} images")
        elif not (src / "prior_intrinsics.json").is_file():
            errors.append(f"xoff{tag}: missing prior_intrinsics.json")
        else:
            ok(f"xoff{tag}: 125 images + prior")
    if errors:
        fail("; ".join(errors))

    print("\n=== 2. prepare manifests ===")
    for tag in NEGATIVE:
        manifest = WORKSPACE / "runs" / f"xoff{tag}_hyworld" / "batches_pool52_3x13_stride4.json"
        if not manifest.is_file():
            errors.append(f"xoff{tag}: missing manifest")
            continue
        data = json.loads(manifest.read_text())
        if len(data.get("batches", [])) != 3:
            errors.append(f"xoff{tag}: expected 3 batches")
        else:
            ok(f"xoff{tag}: manifest 3 batches")
    if errors:
        fail("; ".join(errors))

    print("\n=== 3. hyworld import ===")
    err = rx.validate_hyworld_import(HYWORLD)
    if err:
        fail(err)
    ok("hyworld2 import")

    print("\n=== 4. merge (xoff+0 smoke) ===")
    runs = [
        WORKSPACE / "runs/xoff+0_hyworld/output/input_pool52_0_stride4",
        WORKSPACE / "runs/xoff+0_hyworld/output/input_pool52_37_stride4",
        WORKSPACE / "runs/xoff+0_hyworld/output/input_pool52_73_stride4",
    ]
    inputs = [
        WORKSPACE / "runs/xoff+0_hyworld/input_pool52_0_stride4/images",
        WORKSPACE / "runs/xoff+0_hyworld/input_pool52_37_stride4/images",
        WORKSPACE / "runs/xoff+0_hyworld/input_pool52_73_stride4/images",
    ]
    for p in runs + inputs:
        if not p.exists():
            fail(f"missing xoff+0 merge smoke input: {p}")
    merge_out = WORKSPACE / "runs/_preflight_merge_smoke"
    if merge_out.exists():
        subprocess.run(["rm", "-rf", str(merge_out)], check=True)
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "merge_runs_shared_cameras.py"),
            "--runs",
            *[str(p) for p in runs],
            "--inputs",
            *[str(p) for p in inputs],
            "--out-dir",
            str(merge_out),
        ],
        cwd=str(SCRIPT_DIR),
        check=True,
    )
    for name in ("gaussians_merged.ply", "merge_transforms.json", "points_merged.ply"):
        p = merge_out / name
        if not p.is_file() or p.stat().st_size < 1000:
            fail(f"merge smoke missing {name}")
    ok(f"merge smoke → {merge_out}")

    print("\n=== 5. export colmap (xoff+0 smoke) ===")
    colmap_out = WORKSPACE / "runs/_preflight_colmap_smoke"
    if colmap_out.exists():
        subprocess.run(["rm", "-rf", str(colmap_out)], check=True)
    in_dirs = [p.parent for p in inputs]
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "export_shortsplatting_scene.py"),
            "--merge-json",
            str(merge_out / "merge_transforms.json"),
            "--runs",
            *[str(p) for p in runs],
            "--inputs",
            *[str(p) for p in in_dirs],
            "--gaussians-ply",
            str(merge_out / "gaussians_merged.ply"),
            "--image-root",
            str(REPO / "data/worldgen_ablation/indoor_scene_01_xoff+0_518/images"),
            "--out-dir",
            str(colmap_out),
            "--use-prior-intrinsics",
        ],
        cwd=str(SCRIPT_DIR),
        check=True,
    )
    for rel in (
        "sparse/0/cameras.txt",
        "sparse/0/images.txt",
        "sparse/0/points3D.ply",
        "input_gaussians.ply",
        "scene_meta.json",
    ):
        if not (colmap_out / rel).is_file():
            fail(f"colmap smoke missing {rel}")
    ok(f"colmap smoke → {colmap_out} ({len(json.loads((colmap_out/'scene_meta.json').read_text())['frame_ids'])} frames)")

    print("\n=== 6. shortsplat import + train CLI ===")
    subprocess.run(
        [sys.executable, str(SHORTSPLAT / "example_train.py"), "--help"],
        cwd=str(SHORTSPLAT),
        check=True,
        capture_output=True,
    )
    if "init_ply" not in subprocess.run(
        [sys.executable, str(SHORTSPLAT / "example_train.py"), "--help"],
        cwd=str(SHORTSPLAT),
        capture_output=True,
        text=True,
    ).stdout:
        fail("example_train.py missing --init_ply")
    ok("LiteGS example_train.py --help")

    print("\n=== 7. eval import (xoff+0 init ply only, no render) ===")
    # import-only; full render is GPU-heavy
    spec = importlib.util.spec_from_file_location("eval_gaussian_ply", SCRIPT_DIR / "eval_gaussian_ply.py")
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)
    ok("eval_gaussian_ply imports")

    spec2 = importlib.util.spec_from_file_location("build_iter_report", SCRIPT_DIR / "build_iter_report.py")
    bir = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(bir)
    sec = bir.read_training_seconds(WORKSPACE / "runs/xoff+0_shortsplat_10k")
    if sec <= 0:
        fail("read_training_seconds returned 0")
    ok(f"read_training_seconds → {sec:.1f}s")
    ply = bir.ply_for_iter(WORKSPACE / "runs/xoff+0_shortsplat_10k", 2000, 10000)
    if bir.ply_for_iter(WORKSPACE / "runs/xoff+0_eval_ckpt/train_once", 2000, 10000).exists():
        ok(f"ply_for_iter 2000 → iter_02000 exists")
    elif (WORKSPACE / "runs/xoff+0_shortsplat_10k/point_cloud/finish/point_cloud.ply").exists():
        ok("ply_for_iter mapping (finish ply exists for 10k)")
    else:
        fail("no checkpoint plys for ply_for_iter smoke")

    print("\n=== 8. export_ply_sh0 CLI ===")
    sh0_out = WORKSPACE / "runs/_preflight_sh0.ply"
    if sh0_out.exists():
        sh0_out.unlink()
    finish = WORKSPACE / "runs/xoff+0_shortsplat_10k/point_cloud/finish/point_cloud.ply"
    if not finish.is_file():
        fail(f"missing {finish}")
    subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "export_ply_sh0.py"), str(finish), "-o", str(sh0_out)],
        cwd=str(SCRIPT_DIR),
        check=True,
    )
    if not sh0_out.is_file() or sh0_out.stat().st_size < 1_000_000:
        fail("export_ply_sh0 smoke failed")
    ok(f"export_ply_sh0 → {sh0_out.stat().st_size // 1_000_000} MB")

    print("\n=== 9. publish dry-run (one case) ===")
    proc2 = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "run_xoff_pipeline.py"), "--xoff", "-10", "--stage", "publish", "--dry-run"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if proc2.returncode != 0:
        fail(f"publish dry-run: {proc2.stderr}")
    if "colmap_scene" not in proc2.stdout:
        fail("publish dry-run missing colmap_scene")
    ok("publish dry-run")

    print("\n=== 10. orchestrator validation (all negative) ===")
    for tag in NEGATIVE:
        paths = rx.Paths(tag, WORKSPACE, REPO, HYWORLD, SHORTSPLAT)
        issues = rx.validate_inputs(paths, stages=rx.STAGES)
        if issues:
            errors.extend(issues)
    if errors:
        fail("; ".join(errors))
    ok("all negative cases pass validate_inputs")

    print("\n=== 11. case-level completion (xoff-10) ===")
    paths10 = rx.Paths("-10", WORKSPACE, REPO, HYWORLD, SHORTSPLAT)
    complete, missing = rx.case_completion_status(paths10)
    if not complete:
        fail(f"xoff-10 not complete: missing {missing}")
    ok("xoff-10 marked complete in hyworld_runs")

    print("\n" + "=" * 50)
    print("PREFLIGHT PASSED — safe to run:")
    print("  python3 code/hyworld/scripts/run_xoff_pipeline.py --negative --from-stage hyworld")
    print("=" * 50)


if __name__ == "__main__":
    main()