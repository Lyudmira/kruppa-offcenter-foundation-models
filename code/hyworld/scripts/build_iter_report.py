#!/usr/bin/env python3
"""Single training run with save_epochs checkpoints; evaluate each → report.csv."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL = SCRIPT_DIR / "eval_gaussian_ply.py"
EXPORT_SH0 = SCRIPT_DIR / "export_ply_sh0.py"
SHORTSPLAT = Path("/workspace/ShorterSplatting")
IPE = 200  # iterations_per_epoch (LiteGS default)
_TRAIN_SEC_RE = re.compile(r"([\d.]+)\s*seconds", re.IGNORECASE)


def read_training_seconds(model_dir: Path) -> float:
    timing = model_dir / "training_time.txt"
    if not timing.is_file():
        return 0.0
    for line in timing.read_text().splitlines():
        m = _TRAIN_SEC_RE.search(line)
        if m:
            return float(m.group(1))
    return 0.0


def iter_to_save_epoch(it: int) -> int:
    """LiteGS CLI only: map global iter → 0-based epoch for --save_epochs."""
    if it <= 0:
        raise ValueError("iter must be positive for save_epoch mapping")
    epochs = it // IPE
    if it % IPE != 0:
        raise ValueError(f"iter {it} must be a multiple of {IPE}")
    return epochs - 1


def ply_for_iter(model_dir: Path, it: int, max_iter: int) -> Path:
    if it == max_iter:
        return model_dir / "point_cloud" / "finish" / "point_cloud.ply"
    return model_dir / "point_cloud" / f"iter_{it:05d}" / "point_cloud.ply"


def run_train(
    source: Path,
    model_path: Path,
    init_ply: Path,
    max_iter: int,
    save_iters: list[int],
    resolution: int = 518,
) -> float:
    model_path.mkdir(parents=True, exist_ok=True)
    save_epochs = sorted({iter_to_save_epoch(it) for it in save_iters if it > 0})
    t0 = time.time()
    cmd = [
        sys.executable,
        str(SHORTSPLAT / "example_train.py"),
        "-s",
        str(source),
        "-m",
        str(model_path),
        "--init_ply",
        str(init_ply),
        "--iterations",
        str(max_iter),
        "--position_lr_max_steps",
        str(max_iter),
        "--sh_degree",
        "3",
        "--resolution",
        str(resolution),
        "--save_epochs",
        *[str(e) for e in save_epochs],
        "--checkpoint_epochs",
        *[str(e) for e in save_epochs],
    ]
    subprocess.run(cmd, cwd=str(SHORTSPLAT), check=True)
    return time.time() - t0


def run_eval(source: Path, ply: Path, out_json: Path, eval_split: bool) -> dict:
    cmd = [
        sys.executable,
        str(EVAL),
        "-s",
        str(source),
        "--ply",
        str(ply),
        "-r",
        "518",
        "--sh_degree",
        "3",
        "-o",
        str(out_json),
    ]
    if eval_split:
        cmd.append("--eval_split")
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", type=Path, required=True)
    parser.add_argument("--init-ply", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--iters", type=int, nargs="+", default=[0, 2000, 5000, 10000])
    parser.add_argument("--model-dir", type=Path, default=None, help="single train output dir")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--eval-split", action="store_true")
    parser.add_argument("-o", "--report-csv", type=Path, required=True)
    args = parser.parse_args()

    train_iters = [it for it in args.iters if it > 0]
    max_iter = max(train_iters) if train_iters else 0
    model_dir = args.model_dir or (args.runs_root / "train_once")
    eval_root = args.runs_root / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)

    train_sec = 0.0
    finish = model_dir / "point_cloud" / "finish" / "point_cloud.ply"
    if train_iters and not args.skip_train and not finish.exists():
        print(f"=== single train → {max_iter} iters, checkpoints at {train_iters} ===")
        train_sec = run_train(args.source, model_dir, args.init_ply, max_iter, train_iters)
    else:
        train_sec = read_training_seconds(model_dir)

    rows: list[dict] = []
    for it in sorted(args.iters):
        tag = f"iter_{it:05d}"
        metrics_json = eval_root / f"{tag}.json"

        if it == 0:
            ply = args.init_ply
            row_train_sec = 0.0
        else:
            ply = ply_for_iter(model_dir, it, max_iter)
            if not ply.exists():
                raise FileNotFoundError(f"Missing checkpoint ply for iter {it}: {ply}")
            row_train_sec = train_sec if it == max_iter else ""

        print(f"=== eval {tag} ({ply.name}) ===")
        metrics = run_eval(args.source, ply, metrics_json, args.eval_split)
        n_gs = metrics["gaussian_count"]

        for split_name, m in metrics["splits"].items():
            rows.append(
                {
                    "iter": it,
                    "split": split_name,
                    "num_views": m["num_views"],
                    "psnr": round(m["psnr"], 4),
                    "ssim": round(m["ssim"], 5),
                    "lpips": round(m["lpips"], 5),
                    "gaussian_count": n_gs,
                    "train_sec": round(row_train_sec, 1) if row_train_sec != "" else "",
                    "ply": str(ply),
                }
            )

    fields = [
        "iter",
        "split",
        "num_views",
        "psnr",
        "ssim",
        "lpips",
        "gaussian_count",
        "train_sec",
        "ply",
    ]
    args.report_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.report_csv}")


if __name__ == "__main__":
    main()