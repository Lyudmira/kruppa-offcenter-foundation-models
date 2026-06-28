#!/usr/bin/env python3
"""KPPS ablation harness.

Base-anchored ablation: a BASE config (our final method) is fixed, and each
axis varies ONE factor while holding the rest at BASE.
  - BASE                  : tinysr_x4_prewarp + usac_magsac + log_geig + condition
  - formation axis        : {linear, lanczos4, tinysr} x base_estimator
  - f_estimator axis      : base_formation x {gpu_ransac, opencv_ransac, usac_magsac}
  - backend grid (6x5)    : runs ONLY on BASE (NOT on gpu_ransac as in the old sweep)

For each (formation, estimator):
  1. Rectify images once (or reuse cached).
  2. Estimate Fs once with RAFT (or load cached .npy).
  3. Run full-K + production LGC on cached Fs. The 6x5 grid runs only on BASE.

GT principal point comes from infer_largest_valid_rect (free: it is the
rectification itself). No external GT file needed.

Usage example (wide_fisheye):
  python run_ablation.py \\
    --dataset wide_fisheye \\
      --meta .../fisheye_cam/camMeta.json \\
      --input-dir .../undistorted/raw/fisheye_cam \\
      --image-list .../Kruppa/wide_fisheye/source_images.txt \\
      --tinysr-x4-dir .../images_x4_tinysr \\
    --out-dir /tmp/kpps_ablation_wide_fisheye \\
    --bidirectional-verify \\
    --progress
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kpps.ablation import AGGREGATION_METHODS, RESIDUAL_TYPES, solve_grid
from kpps.fisheye_rect import infer_largest_valid_rect, rectify_images
from kpps.flow_f import FlowConfig, RaftMatcher, cached_bidir_match_pair, estimate_f_usac
from kpps.geometry import rank2_normalize_fundamental, sampson_errors
from kpps.io import Camera, collect_images, write_camera_txt
from kpps.kruppa import estimate_full_k_traditional, principal_errors, solve_lgc_principal_point
from kpps.tinysr import generate_tinysr_x4_dir


# ---------------------------------------------------------------------------
# F estimator variants
# ---------------------------------------------------------------------------

def _estimate_f_opencv_ransac(points1, points2, config):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    if points1.shape[0] > config.max_flow_points:
        indices = torch.randperm(points1.shape[0], generator=generator)[:config.max_flow_points]
        points1 = points1[indices]
        points2 = points2[indices]
    stats = {"num_sampled_points": int(points1.shape[0]), "f_estimator": "opencv_ransac"}
    if points1.shape[0] < max(8, config.min_inliers):
        stats["status"] = "too_few_points"
        return None, stats
    p1 = points1.numpy().astype(np.float64)
    p2 = points2.numpy().astype(np.float64)
    F_raw, mask_raw = cv2.findFundamentalMat(
        p1, p2, cv2.FM_RANSAC,
        ransacReprojThreshold=config.ransac_threshold,
        confidence=config.ransac_confidence,
        maxIters=config.ransac_iterations,
    )
    F_est = rank2_normalize_fundamental(F_raw)
    if F_est is None:
        stats["status"] = "degenerate_f"
        return None, stats
    errors = sampson_errors(p1, p2, F_est)
    mask = errors < config.ransac_threshold ** 2 if mask_raw is None else mask_raw.reshape(-1).astype(bool)
    stats.update({"status": "ok", "num_inliers": int(np.sum(mask)),
                  "inlier_ratio": float(np.mean(mask)),
                  "median_sampson": float(np.median(errors)),
                  "p95_sampson": float(np.percentile(errors, 95))})
    if stats["num_inliers"] < config.min_inliers:
        stats["status"] = "too_few_inliers"
        return None, stats
    return F_est, stats


def _estimate_f_gpu_ransac(points1, points2, config):
    """GPU RANSAC via cv2.USAC_GPU if available, else falls back to FM_RANSAC."""
    import torch
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    if points1.shape[0] > config.max_flow_points:
        indices = torch.randperm(points1.shape[0], generator=generator)[:config.max_flow_points]
        points1 = points1[indices]
        points2 = points2[indices]
    has_gpu = hasattr(cv2, "USAC_GPU")
    stats = {"num_sampled_points": int(points1.shape[0]), "f_estimator": "gpu_ransac",
             "backend_method": "USAC_GPU" if has_gpu else "FM_RANSAC_fallback"}
    if points1.shape[0] < max(8, config.min_inliers):
        stats["status"] = "too_few_points"
        return None, stats
    p1 = points1.numpy().astype(np.float64)
    p2 = points2.numpy().astype(np.float64)
    method = cv2.USAC_GPU if has_gpu else cv2.FM_RANSAC
    F_raw, mask_raw = cv2.findFundamentalMat(
        p1, p2, method,
        ransacReprojThreshold=config.ransac_threshold,
        confidence=config.ransac_confidence,
        maxIters=config.ransac_iterations,
    )
    F_est = rank2_normalize_fundamental(F_raw)
    if F_est is None:
        stats["status"] = "degenerate_f"
        return None, stats
    errors = sampson_errors(p1, p2, F_est)
    mask = errors < config.ransac_threshold ** 2 if mask_raw is None else mask_raw.reshape(-1).astype(bool)
    stats.update({"status": "ok", "num_inliers": int(np.sum(mask)),
                  "inlier_ratio": float(np.mean(mask)),
                  "median_sampson": float(np.median(errors)),
                  "p95_sampson": float(np.percentile(errors, 95))})
    if stats["num_inliers"] < config.min_inliers:
        stats["status"] = "too_few_inliers"
        return None, stats
    return F_est, stats


F_ESTIMATOR_FNS = {
    "usac_magsac": estimate_f_usac,
    "opencv_ransac": _estimate_f_opencv_ransac,
    "gpu_ransac": _estimate_f_gpu_ransac,
}


def estimate_fundamentals_with(image_paths, *, f_estimator, pair_stride=1, config, progress=False):
    """Like kpps.flow_f.estimate_fundamentals but with pluggable F estimator."""
    use_cached_bidir = config.bidirectional_verify and config.bidir_cache_dir is not None
    matcher = None if use_cached_bidir else RaftMatcher(config)
    fn = F_ESTIMATOR_FNS[f_estimator]
    Fs, stats_list = [], []
    total = len(image_paths) - pair_stride
    for idx in range(total):
        image1 = image_paths[idx]
        image2 = image_paths[idx + pair_stride]
        if use_cached_bidir:
            points1, points2 = cached_bidir_match_pair(
                image1,
                image2,
                config=config,
                pair_key=f"{f_estimator}_pair_{idx:04d}_{idx + pair_stride:04d}",
            )
        else:
            points1, points2 = matcher.match(image1, image2)
        F_est, stats = fn(points1, points2, config)
        stats.update({"pair_index": idx, "image1": str(image1), "image2": str(image2),
                      "num_flow_points": int(points1.shape[0])})
        if F_est is not None:
            Fs.append(F_est)
            stats_list.append(stats)
        if progress:
            print(f"  [{f_estimator}] pair {idx+1}/{total} {image1.name}->{image2.name} "
                  f"status={stats.get('status')} inliers={stats.get('num_inliers',0)} "
                  f"ratio={stats.get('inlier_ratio',0.0):.3f}", flush=True)
    if len(Fs) < 2:
        raise ValueError(f"Need at least 2 valid Fs; got {len(Fs)} for {f_estimator}.")
    return Fs, stats_list


# ---------------------------------------------------------------------------
# Dataset spec parser
# ---------------------------------------------------------------------------

def parse_dataset_specs(argv):
    """Parse --dataset blocks from argv.

    Each block starts with --dataset <name> and may contain:
      --meta, --input-dir, --image-list, --tinysr-x4-dir
    Returns list of dicts.
    """
    datasets = []
    current = None
    i = 0
    while i < len(argv):
        if argv[i] == "--dataset":
            if current is not None:
                datasets.append(current)
            current = {"name": argv[i + 1]}
            i += 2
        elif argv[i] == "--meta" and current is not None:
            current["meta"] = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--input-dir" and current is not None:
            current["input_dir"] = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--image-list" and current is not None:
            current["image_list"] = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--tinysr-x4-dir" and current is not None:
            current["tinysr_x4_dir"] = Path(argv[i + 1])
            i += 2
        else:
            i += 1
    if current is not None:
        datasets.append(current)
    return datasets


def parse_global_args():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, default=None,
                        help="Batch-discover constructed groups (dirs with camera.txt + images/) "
                             "under this root. Each is run in skip-rect mode (no fisheye undistort).")
    # Base-anchored ablation: the BASE config is our final method.
    # Each axis varies one factor while holding the others at BASE.
    parser.add_argument("--base-formation", default="tinysr_x4_prewarp_lanczos4_area_x1",
                        choices=["linear", "lanczos4", "tinysr_x4_prewarp_lanczos4_area_x1"],
                        help="Image formation of the BASE config (the grid runs on this).")
    parser.add_argument("--base-estimator", default="usac_magsac",
                        choices=list(F_ESTIMATOR_FNS.keys()),
                        help="F estimator of the BASE config (the grid runs on this).")
    parser.add_argument("--formation-axis", nargs="+",
                        default=["linear", "lanczos4", "tinysr_x4_prewarp_lanczos4_area_x1"],
                        choices=["linear", "lanczos4", "tinysr_x4_prewarp_lanczos4_area_x1"],
                        help="Formations to sweep, each paired with --base-estimator.")
    parser.add_argument("--estimator-axis", nargs="+",
                        default=["gpu_ransac", "opencv_ransac", "usac_magsac"],
                        choices=list(F_ESTIMATOR_FNS.keys()),
                        help="F estimators to sweep, each paired with --base-formation.")
    parser.add_argument("--skip-backend-grid", action="store_true",
                        help="Skip the 6x5 residual x aggregation grid (which runs only on BASE).")
    parser.add_argument("--grid-on-all-estimators", action="store_true",
                        help="Run the 6x5 grid on EVERY estimator (full 3x6x5=90), not just BASE.")
    parser.add_argument("--backend-workers", type=int, default=1,
                        help="Parallel worker processes for the backend residual x aggregation grid.")
    parser.add_argument("--pair-stride", type=int, default=1)
    parser.add_argument("--bidirectional-verify", action="store_true")
    parser.add_argument("--bidir-cache-dir", type=Path, default=None,
                        help="Use subprocess-split bidirectional RAFT verification with disk cache in this directory.")
    parser.add_argument("--raft-max-flow-points", type=int, default=200000)
    parser.add_argument("--raft-ransac-threshold", type=float, default=0.75)
    parser.add_argument("--raft-ransac-iters", type=int, default=20000)
    parser.add_argument("--grid-width", type=int, default=1800)
    parser.add_argument("--tinysr-dir", type=Path, default=Path("TinySR"))
    parser.add_argument("--tinysr-model-x4", type=Path,
                        default=Path("TinySR/model_zoo/swinir/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"))
    parser.add_argument("--tinysr-device", default="cuda")
    parser.add_argument("--tinysr-tile", type=int, default=0)
    parser.add_argument("--tinysr-tile-overlap", type=int, default=32)
    parser.add_argument("--progress", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def read_image_list(path, input_dir):
    images = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        candidate = Path(stripped)
        if not candidate.is_absolute():
            candidate = input_dir / candidate
        images.append(candidate)
    missing = [str(p) for p in images if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing images:\n" + "\n".join(missing[:10]))
    return images


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _find_tinysr_x4(image_path, idx, tinysr_x4_dir):
    if tinysr_x4_dir is None:
        return None
    candidate = tinysr_x4_dir / image_path.name
    if candidate.exists():
        return candidate
    candidate = tinysr_x4_dir / f"{idx:08d}{image_path.suffix.lower()}"
    if candidate.exists():
        return candidate
    return None


def _ensure_tinysr_x4(name, *, out_root, input_dir, input_images, tinysr_x4_dir, gargs):
    if tinysr_x4_dir is not None:
        missing = [
            image_path for idx, image_path in enumerate(input_images)
            if _find_tinysr_x4(image_path, idx, tinysr_x4_dir) is None
        ]
        if not missing:
            return tinysr_x4_dir
        if gargs.progress:
            print(f"[{name}] TinySR x4 cache is missing {len(missing)}/{len(input_images)} images; generating a per-run cache.", flush=True)
    out_dir = out_root / "tinysr_x4"
    if all((out_dir / f"{idx:08d}{p.suffix.lower()}").exists() for idx, p in enumerate(input_images)):
        return out_dir
    generate_tinysr_x4_dir(
        input_dir=input_dir,
        input_images=input_images,
        out_dir=out_dir,
        tinysr_dir=gargs.tinysr_dir,
        model_path=gargs.tinysr_model_x4,
        device=gargs.tinysr_device,
        tile=gargs.tinysr_tile,
        tile_overlap=gargs.tinysr_tile_overlap,
    )
    return out_dir


def _ensure_rectified(name, formation, *, out_root, meta_path, input_dir, input_images,
                      target_camera, tinysr_x4_dir, gargs):
    """Rectify (or reuse cached) images for a given formation. Returns paths or None."""
    rect_dir = out_root / f"rectified_{formation}"
    needs_tinysr = formation == "tinysr_x4_prewarp_lanczos4_area_x1"
    if (rect_dir / "images").exists() and any((rect_dir / "images").iterdir()):
        if gargs.progress:
            print(f"[{name}/{formation}] reusing cached rectified images", flush=True)
        return sorted((rect_dir / "images").glob("*.jpeg"))
    if needs_tinysr and tinysr_x4_dir is None:
        if gargs.progress:
            print(f"[{name}/{formation}] TinySR x4 cache not provided; generating a per-run cache.", flush=True)
    if needs_tinysr:
        tinysr_x4_dir = _ensure_tinysr_x4(
            name, out_root=out_root, input_dir=input_dir, input_images=input_images,
            tinysr_x4_dir=tinysr_x4_dir, gargs=gargs)
    if gargs.progress:
        print(f"[{name}/{formation}] rectifying ...", flush=True)
    rectify_images(
        meta_path=meta_path, input_images=input_images, out_dir=rect_dir,
        method=formation, target_camera=target_camera,
        tinysr_x4_dir=tinysr_x4_dir, grid_width=gargs.grid_width,
    )
    return sorted((rect_dir / "images").glob("*.jpeg"))


def _ensure_fundamentals(name, formation, estimator, *, out_root, rectified_paths,
                         flow_config, gargs):
    """Estimate (or load cached) Fs for a (formation, estimator) pair."""
    fs_cache = out_root / f"Fs_{formation}_{estimator}.npy"
    stats_cache = out_root / f"pair_stats_{formation}_{estimator}.json"
    if fs_cache.exists() and stats_cache.exists():
        if gargs.progress:
            print(f"  loading cached Fs from {fs_cache.name}", flush=True)
        return list(np.load(str(fs_cache))), json.loads(stats_cache.read_text(encoding="utf-8"))
    if gargs.progress:
        print(f"  estimating Fs with {estimator} ...", flush=True)
    Fs, pair_stats = estimate_fundamentals_with(
        rectified_paths, f_estimator=estimator,
        pair_stride=gargs.pair_stride, config=flow_config, progress=gargs.progress)
    np.save(str(fs_cache), np.stack(Fs, axis=0))
    stats_cache.write_text(json.dumps(pair_stats, indent=2), encoding="utf-8")
    if gargs.progress:
        print(f"  {len(Fs)} valid Fs cached", flush=True)
    return Fs, pair_stats


def _run_cheap_backends(Fs, *, target_camera, K_gt, gargs, run_record):
    """full-K only + production LGC (cheap, reuse cached Fs)."""
    K_trad, trad_loss = estimate_full_k_traditional(
        Fs, width=target_camera.width, height=target_camera.height)
    trad_err = principal_errors(K_trad, K_gt)
    run_record["backends"]["full_k_only"] = {
        "K_est": K_trad.tolist(), "loss": trad_loss, "principal_errors": trad_err}
    if gargs.progress:
        print(f"  full-K only:      pp_err={trad_err['pp_error_px']:.4f} px", flush=True)
    lgc = solve_lgc_principal_point(
        Fs, fx=float(K_trad[0, 0]), fy=float(K_trad[1, 1]), camera=target_camera)
    lgc_err = principal_errors((lgc["cx_est"], lgc["cy_est"]), K_gt)
    run_record["backends"]["lgc_fixed"] = {**lgc, "principal_errors": lgc_err}
    if gargs.progress:
        print(f"  LGC (production): pp_err={lgc_err['pp_error_px']:.4f} px", flush=True)
    return K_trad


def read_camera_txt(path: Path) -> Camera:
    """Parse a 'PINHOLE W H fx fy cx cy' line (optionally prefixed by a camera id)."""
    tokens = path.read_text(encoding="utf-8").split()
    # drop an optional leading camera id, find the PINHOLE marker
    if "PINHOLE" in tokens:
        i = tokens.index("PINHOLE")
        w, h, fx, fy, cx, cy = tokens[i + 1:i + 7]
    else:  # bare "W H fx fy cx cy"
        w, h, fx, fy, cx, cy = tokens[:6]
    return Camera(int(float(w)), int(float(h)), float(fx), float(fy), float(cx), float(cy))


def run_dataset(ds_spec, *, gargs, all_results):
    name = ds_spec["name"]
    out_root = gargs.out_dir / name
    out_root.mkdir(parents=True, exist_ok=True)

    skip_rect = ds_spec.get("skip_rect", False)
    if skip_rect:
        # Pre-rectified, pre-cropped dataset (water-like construction).
        # GT comes from camera.txt; images/ are fed directly to RAFT.
        # There is NO image-formation axis (no fisheye undistort / TinySR).
        group_dir = ds_spec["group_dir"]
        target_camera = read_camera_txt(group_dir / "camera.txt")
        input_images = sorted((group_dir / "images").glob("*"))
        meta_path = None
        tinysr_x4_dir = None
    else:
        meta_path = ds_spec["meta"]
        input_dir = ds_spec["input_dir"]
        image_list_path = ds_spec.get("image_list")
        tinysr_x4_dir = ds_spec.get("tinysr_x4_dir")
        input_images = (read_image_list(image_list_path, input_dir)
                        if image_list_path else collect_images(input_dir))
        # GT comes free from the largest-valid-rect computation
        target_camera, _ = infer_largest_valid_rect(meta_path, grid_width=gargs.grid_width)

    if len(input_images) < 3:
        raise ValueError(f"[{name}] Need at least 3 images, got {len(input_images)}")
    K_gt = target_camera.K
    if gargs.progress:
        print(f"\n[{name}] GT camera: {target_camera.width}x{target_camera.height} "
              f"cx={target_camera.cx:.4f} cy={target_camera.cy:.4f} "
              f"(offset from center: dx={target_camera.cx - target_camera.width/2:+.1f} "
              f"dy={target_camera.cy - target_camera.height/2:+.1f} px)", flush=True)

    flow_config = FlowConfig(
        bidirectional_verify=gargs.bidirectional_verify,
        bidir_cache_dir=gargs.bidir_cache_dir,
        max_flow_points=gargs.raft_max_flow_points,
        ransac_threshold=gargs.raft_ransac_threshold,
        ransac_iterations=gargs.raft_ransac_iters,
    )

    base_f = gargs.base_formation
    base_e = gargs.base_estimator
    ds_results = {
        "name": name, "target_camera": target_camera.to_json(),
        "base": {"formation": base_f, "estimator": base_e,
                 "backend": "log_geig_ratio + condition_aware_selection"},
        "runs": [],
    }

    if skip_rect:
        # No formation axis: a single fixed "formation" tag, sweep estimators only.
        anchored_pairs = []
        for e in gargs.estimator_axis:
            axis = "base" if e == base_e else "estimator_axis"
            anchored_pairs.append(("skip_rect", e, axis))
    else:
        # Base-anchored (formation, estimator) pairs:
        #   formation axis: each formation x base_estimator
        #   estimator axis: base_formation x each estimator
        # (base_formation, base_estimator) appears once.
        anchored_pairs = []
        for f in gargs.formation_axis:
            anchored_pairs.append((f, base_e, "formation_axis"))
        for e in gargs.estimator_axis:
            if (base_f, e) not in [(p[0], p[1]) for p in anchored_pairs]:
                anchored_pairs.append((base_f, e, "estimator_axis"))
        # Tag the base pair explicitly
        for i, (f, e, axis) in enumerate(anchored_pairs):
            if f == base_f and e == base_e:
                anchored_pairs[i] = (f, e, "base")

    rectified_cache = {}

    def get_rectified(formation):
        if formation == "skip_rect":
            return input_images
        if formation not in rectified_cache:
            rectified_cache[formation] = _ensure_rectified(
                name, formation, out_root=out_root, meta_path=meta_path,
                input_dir=input_dir, input_images=input_images, target_camera=target_camera,
                tinysr_x4_dir=tinysr_x4_dir, gargs=gargs)
        return rectified_cache[formation]

    for formation, estimator, axis in anchored_pairs:
        run_key = f"{name}/{formation}/{estimator}"
        if gargs.progress:
            print(f"\n=== {run_key}  [axis={axis}] ===", flush=True)
        rectified_paths = get_rectified(formation)
        if rectified_paths is None:
            continue
        Fs, pair_stats = _ensure_fundamentals(
            name, formation, estimator, out_root=out_root,
            rectified_paths=rectified_paths, flow_config=flow_config, gargs=gargs)

        run_record = {
            "formation": formation, "f_estimator": estimator, "axis": axis,
            "num_valid_Fs": len(Fs), "backends": {},
        }
        K_trad = _run_cheap_backends(
            Fs, target_camera=target_camera, K_gt=K_gt, gargs=gargs, run_record=run_record)

        # --- 6x5 residual x aggregation grid -------------------------------
        # By default the grid runs ONLY on the BASE estimator (anchored design).
        # With --grid-on-all-estimators it runs on EVERY estimator, giving the
        # full 3x6x5 = 90-cell backend ablation. This is the only way to see
        # whether the best backend depends on the F estimator (the historical
        # E.5 result was on gpu_ransac; our base is usac -- they may disagree).
        run_grid = not gargs.skip_backend_grid and (axis == "base" or gargs.grid_on_all_estimators)
        if run_grid:
            if gargs.progress:
                print(f"  running {len(RESIDUAL_TYPES)}x{len(AGGREGATION_METHODS)} backend grid "
                      f"on {formation} + {estimator} "
                      f"(workers={gargs.backend_workers}) ...", flush=True)
            grid = solve_grid(
                Fs, pair_stats, fx=float(K_trad[0, 0]), fy=float(K_trad[1, 1]),
                camera=target_camera, workers=gargs.backend_workers)
            grid_with_errors = {}
            for res_type, agg_map in grid.items():
                grid_with_errors[res_type] = {}
                for agg, result in agg_map.items():
                    if result.get("status") == "ok":
                        result["principal_errors"] = principal_errors(
                            (result["cx_est"], result["cy_est"]), K_gt)
                    grid_with_errors[res_type][agg] = result
            run_record["backends"]["grid"] = grid_with_errors
            if gargs.progress:
                print(f"  grid pp_error (px):", flush=True)
                header = "  " + " " * 28 + "  ".join(f"{a[:9]:>9}" for a in AGGREGATION_METHODS)
                print(header, flush=True)
                for res_type in RESIDUAL_TYPES:
                    row = []
                    for agg in AGGREGATION_METHODS:
                        cell = grid_with_errors[res_type][agg]
                        row.append(f"{cell['principal_errors']['pp_error_px']:.2f}"
                                   if cell.get("status") == "ok" else "fail")
                    print(f"    {res_type:26s}: " + "  ".join(f"{v:>9}" for v in row), flush=True)

        ds_results["runs"].append(run_record)
        out_json = gargs.out_dir / f"ablation_{name}.json"
        out_json.write_text(json.dumps(ds_results, indent=2), encoding="utf-8")

    all_results[name] = ds_results


def discover_skip_rect_groups(root: Path):
    """Find all constructed groups under `root` (recursively).

    A group is any directory containing both `camera.txt` and `images/`.
    Returns dataset specs with skip_rect=True.
    """
    specs = []
    for cam_txt in sorted(root.rglob("camera.txt")):
        group_dir = cam_txt.parent
        if (group_dir / "images").is_dir():
            specs.append({
                "name": group_dir.name,
                "skip_rect": True,
                "group_dir": group_dir,
            })
    return specs


def main():
    gargs = parse_global_args()
    gargs.out_dir.mkdir(parents=True, exist_ok=True)
    dataset_specs = parse_dataset_specs(sys.argv[1:])
    # Batch discovery of constructed (pre-rectified, pre-cropped) groups.
    if gargs.datasets_root is not None:
        discovered = discover_skip_rect_groups(gargs.datasets_root)
        print(f"Discovered {len(discovered)} skip-rect groups under {gargs.datasets_root}", flush=True)
        dataset_specs = dataset_specs + discovered
    if not dataset_specs:
        print("ERROR: no datasets. Use --dataset blocks or --datasets-root. See header.", file=sys.stderr)
        return 1
    all_results = {}
    for ds in dataset_specs:
        run_dataset(ds, gargs=gargs, all_results=all_results)

    # Consolidated summary
    summary_path = gargs.out_dir / "ablation_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nDone. Summary: {summary_path}", flush=True)

    # Print human-readable table
    for ds_name, ds_res in all_results.items():
        base = ds_res.get("base", {})
        print(f"\n{'='*78}")
        print(f"Dataset: {ds_name}  GT cx={ds_res['target_camera']['cx']:.2f} "
              f"cy={ds_res['target_camera']['cy']:.2f}")
        print(f"BASE: {base.get('formation')} + {base.get('estimator')} + {base.get('backend')}")
        print(f"{'axis':<14} {'formation':<34} {'estimator':<14} {'full_k':>8} {'lgc':>8}")
        print(f"{'-'*78}")
        for run in ds_res["runs"]:
            fk = run["backends"]["full_k_only"]["principal_errors"]["pp_error_px"]
            lk = run["backends"]["lgc_fixed"]["principal_errors"]["pp_error_px"]
            print(f"{run.get('axis',''):<14} {run['formation']:<34} {run['f_estimator']:<14} "
                  f"{fk:8.3f} {lk:8.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
