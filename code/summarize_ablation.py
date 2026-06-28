#!/usr/bin/env python3
"""Summarize the full ablation: 5 aggregation methods x N cameras.

Answers: does condition_aware_selection (= "use last 4 frames") actually beat
equal / robust / pair_reweight / pareto across independent cameras, or did it
only win on wide_fisheye?

Reads the per-group ablation JSONs (with the 6x5 grid) plus the wide_fisheye base run,
and prints, for the production residual (log_geig_ratio), each aggregation's
pp_error on every camera, with per-method win counts and median/mean.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

AGGS = ["equal_weight", "robust_loss", "pair_reweight", "condition_aware_selection", "pareto_scoring"]
RESIDUAL = "log_geig_ratio"


def load_results(d):
    return d["runs"] if "runs" in d else d[list(d)[0]]["runs"]


def base_run(d):
    runs = load_results(d)
    for r in runs:
        if r.get("axis") == "base" or "grid" in r.get("backends", {}):
            return r
    return runs[0]


def main():
    wide_fisheye_json = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kpps_ablation_wide_fisheye/ablation_wide_fisheye.json"
    group_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/wide_aspect_ablation"

    cameras = []  # (name, full_k_err, {agg: pp_err})
    files = []
    if os.path.exists(wide_fisheye_json):
        files.append(("wide_fisheye", wide_fisheye_json))
    for j in sorted(glob.glob(group_dir + "/ablation_*.json")):
        files.append((os.path.basename(j)[9:-5], j))

    for name, j in files:
        d = json.load(open(j))
        r = base_run(d)
        grid = r.get("backends", {}).get("grid")
        fk = r["backends"]["full_k_only"]["principal_errors"]["pp_error_px"]
        if grid is None:
            continue
        row = {}
        for agg in AGGS:
            cell = grid.get(RESIDUAL, {}).get(agg, {})
            row[agg] = cell["principal_errors"]["pp_error_px"] if cell.get("status") == "ok" else float("nan")
        cameras.append((name, fk, row))

    if not cameras:
        print("No grid results found yet. Is the ablation still running?")
        return 1

    # Table
    hdr = f"{'camera':<22}{'full_K':>9}" + "".join(f"{a[:11]:>13}" for a in AGGS)
    print(f"Residual = {RESIDUAL}   (condition_aware_selection == use-last-4-frames)")
    print(hdr)
    print("-" * len(hdr))
    wins = {a: 0 for a in AGGS}
    per_agg = {a: [] for a in AGGS}
    for name, fk, row in cameras:
        vals = [(a, row[a]) for a in AGGS]
        best = min((v for _, v in vals if v == v), default=float("nan"))
        cells = ""
        for a in AGGS:
            v = row[a]
            mark = "*" if (v == v and abs(v - best) < 1e-9) else " "
            cells += f"{v:>12.2f}{mark}" if v == v else f"{'fail':>12} "
            if v == v:
                per_agg[a].append(v)
        if best == best:
            for a in AGGS:
                if row[a] == row[a] and abs(row[a] - best) < 1e-9:
                    wins[a] += 1
        print(f"{name:<22}{fk:>9.2f}{cells}")
    print("-" * len(hdr))
    print(f"{'WINS (best on camera)':<31}" + "".join(f"{wins[a]:>13}" for a in AGGS))
    med = "".join(f"{st.median(per_agg[a]):>13.2f}" if per_agg[a] else f"{'-':>13}" for a in AGGS)
    mean = "".join(f"{st.mean(per_agg[a]):>13.2f}" if per_agg[a] else f"{'-':>13}" for a in AGGS)
    print(f"{'MEDIAN pp_error':<31}" + med)
    print(f"{'MEAN pp_error':<31}" + mean)
    print(f"\nCameras with grid results: {len(cameras)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
