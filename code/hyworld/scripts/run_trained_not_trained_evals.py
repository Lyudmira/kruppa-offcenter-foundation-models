#!/usr/bin/env python3
"""Run trained/not-trained evals for archived xoff merged scenes."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


REPO = Path("/var/tmp/workspace/kruppa-offcenter-foundation-models")
SOURCE_PREFIX = "indoor_scene_01"
SOURCE_SPARSE = Path(
    "/path/to/dataset"
    "outputs/baseline/depth_True_normal_True/a308945/exports/colmap/sparse"
)
SCRIPT = REPO / "code/hyworld/scripts/eval_trained_not_trained.py"


def is_real_ply(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with open(path, "rb") as f:
        return f.read(3) == b"ply"


def materialize_ply(case_dir: Path) -> Path | None:
    direct = case_dir / "colmap_scene/input_gaussians.ply"
    if is_real_ply(direct):
        return direct

    zip_path = case_dir / "gaussians_merged.zip"
    if not zipfile.is_zipfile(zip_path):
        return None

    out = case_dir / "trained_not_trained_scene/source_gaussians_merged.ply"
    if is_real_ply(out):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".ply")]
        if not names:
            return None
        with zf.open(names[0]) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out if is_real_ply(out) else None


def discover_cases() -> list[tuple[str, str, Path]]:
    cases: list[tuple[str, str, Path]] = []
    for case_dir in sorted((REPO / "hyworld_runs/stride4_merged").glob("xoff*")):
        if (
            (case_dir / "colmap_scene/scene_meta.json").exists()
            and (
                (case_dir / "colmap_scene/input_gaussians.ply").exists()
                or (case_dir / "gaussians_merged.zip").exists()
            )
        ):
            cases.append(("with-prior", case_dir.name, case_dir))
    for case_dir in sorted((REPO / "hyworld_runs/merged/result/no-prior").glob("xoff*")):
        if (
            (case_dir / "colmap_scene/scene_meta.json").exists()
            and (
                (case_dir / "colmap_scene/input_gaussians.ply").exists()
                or (case_dir / "gaussians_merged.zip").exists()
            )
        ):
            cases.append(("no-prior", case_dir.name, case_dir))
    for case_dir in sorted((REPO / "hyworld_runs/merged/result/pad-prior").glob("xoff*")):
        if (
            (case_dir / "colmap_scene/scene_meta.json").exists()
            and (
                (case_dir / "colmap_scene/input_gaussians.ply").exists()
                or (case_dir / "gaussians_merged.zip").exists()
            )
        ):
            cases.append(("pad-prior", case_dir.name, case_dir))
    return cases


def write_summary() -> Path:
    rows = []
    for mode_base, mode in [
        (REPO / "hyworld_runs/stride4_merged", "with-prior"),
        (REPO / "hyworld_runs/merged/result/no-prior", "no-prior"),
        (REPO / "hyworld_runs/merged/result/pad-prior", "pad-prior"),
    ]:
        for case_dir in sorted(mode_base.glob("xoff*")):
            path = case_dir / "output/eval/trained_not_trained_iter_00000.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            row = {
                "mode": mode,
                "case": case_dir.name,
                "align_rmse": data.get("split_definition", {}).get("sim3_shared_center_rmse"),
            }
            for split in ["trained", "not_trained"]:
                metrics = data["splits"][split]
                for key, value in metrics.items():
                    row[f"{split}_{key}"] = value
            rows.append(row)

    out = REPO / "hyworld_runs/trained_not_trained_eval_summary.csv"
    fields = [
        "mode",
        "case",
        "trained_num_views",
        "trained_psnr",
        "trained_ssim",
        "trained_lpips",
        "not_trained_num_views",
        "not_trained_psnr",
        "not_trained_ssim",
        "not_trained_lpips",
        "align_rmse",
    ]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["with-prior", "no-prior", "pad-prior"], action="append")
    parser.add_argument("--case", action="append", help="Case name, e.g. xoff-50")
    parser.add_argument("--summary-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.summary_only:
        print(write_summary())
        return

    cases = discover_cases()
    if args.mode:
        modes = set(args.mode)
        cases = [c for c in cases if c[0] in modes]
    if args.case:
        names = set(args.case)
        cases = [c for c in cases if c[1] in names]

    print(f"Discovered {len(cases)} cases", flush=True)
    for idx, (mode, name, case_dir) in enumerate(cases, 1):
        source_root = REPO / "data/worldgen_ablation" / f"{SOURCE_PREFIX}_{name}_518"
        if not source_root.exists():
            raise FileNotFoundError(source_root)

        ply = materialize_ply(case_dir)
        if ply is None:
            print(f"SKIP {mode} {name}: no real PLY or valid gaussians_merged.zip", flush=True)
            continue

        out_json = case_dir / "output/eval/trained_not_trained_iter_00000.json"
        out_dir = case_dir / "trained_not_trained_scene"
        print(f"===== [{idx}/{len(cases)}] {mode} {name} =====", flush=True)
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--merged-scene",
            str(case_dir / "colmap_scene"),
            "--source-root",
            str(source_root),
            "--source-sparse",
            str(SOURCE_SPARSE),
            "--ply",
            str(ply),
            "--out-dir",
            str(out_dir),
            "--out-json",
            str(out_json),
        ]
        subprocess.run(cmd, check=True)

    summary = write_summary()
    print(f"===== ALL DONE =====\nsummary: {summary}", flush=True)


if __name__ == "__main__":
    main()
