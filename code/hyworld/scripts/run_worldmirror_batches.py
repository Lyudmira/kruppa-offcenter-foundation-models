#!/usr/bin/env python3
"""Run HY-WorldMirror on each batch listed in batches_win64_4x13.json."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch


def run_batches(
    manifest_path: Path,
    *,
    model_root: Path,
    subfolder: str = "HY-WorldMirror-2.0",
    target_size: int = 518,
    enable_bf16: bool = True,
    skip_existing: bool = True,
) -> list[dict]:
    import sys

    root = model_root.resolve()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

    manifest = json.load(open(manifest_path))
    results = []
    for b in manifest["batches"]:
        name = b["name"]
        out_dir = Path(b["out_dir"])
        ply = out_dir / "gaussians.ply"
        if skip_existing and ply.exists():
            results.append(
                {"batch": b["batch"], "name": name, "success": True, "skipped": True, "output": str(out_dir)}
            )
            print(f"SKIP {name}: {ply} exists")
            continue

        device = torch.device("cuda")
        torch.cuda.empty_cache()
        gc.collect()
        pipe = WorldMirrorPipeline.from_pretrained(
            str(model_root), subfolder=subfolder, enable_bf16=enable_bf16
        )
        torch.cuda.reset_peak_memory_stats(device)
        ok, err = True, None
        try:
            pipe(
                b["img_dir"],
                strict_output_path=str(out_dir),
                prior_cam_path=b["prior"],
                target_size=target_size,
                save_rendered=False,
                log_time=True,
                save_gs=True,
            )
        except Exception as exc:
            ok, err = False, f"{type(exc).__name__}: {exc}"
        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        print(f"{name}: success={ok} peak={peak_alloc:.2f}GB")
        if err:
            print(f"  error: {err}")
        results.append(
            {
                "batch": b["batch"],
                "name": name,
                "success": ok,
                "error": err,
                "peak_alloc_gb": round(peak_alloc, 2),
                "peak_reserved_gb": round(peak_reserved, 2),
                "output": str(out_dir),
                "skipped": False,
            }
        )
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()
    results = run_batches(
        args.manifest,
        model_root=args.model_root,
        skip_existing=not args.no_skip_existing,
    )
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.summary_out}")


if __name__ == "__main__":
    main()