# KPPS Code

This directory contains a refactored, self-contained implementation of the KPPS chain:

```text
input images
→ optional TinySR x4
→ fisheye largest-valid rectilinear formation
→ RAFT correspondences
→ USAC_MAGSAC fundamental matrices
→ traditional full-K Kruppa focal bootstrap
→ LGC-Kruppa fixed-focal principal-point search
→ kpps_result.json
```

The package intentionally removes the old residual sweep grid and unrelated KFPPS/PCCC reproduction code. The code here implements only the current KPPS path.

## Main Entry

```bash
python \
  code/run_kpps.py \
  --input-dir <raw-or-rectified-images> \
  --meta <camMeta.json> \
  --out-dir <run-output-dir>
```

## Reproduce Current wide_fisheye Best Result

Use the existing TinySR x4 images that were already generated:

```bash
python \
  code/run_kpps.py \
  --input-dir /path/to/fisheye_wide/undistorted/raw \
  --image-list /path/to/fisheye_wide/source_images.txt \
  --meta /path/to/fisheye_wide/raw/camMeta.json \
  --out-dir outputs/wide_fisheye_kpps_tinysr_usac \
  --image-formation tinysr_x4_prewarp_lanczos4_area_x1 \
  --tinysr-x4-dir /path/to/fisheye_wide/images_x4_tinysr \
  --bidirectional-verify \
  --progress
```

This should reproduce the same pipeline structure as the previous experiment:

```text
TinySR x4 raw
→ rectilinear x4 Lanczos4
→ area x1
→ RAFT + USAC_MAGSAC
→ trad-Kruppa focal bootstrap
→ LGC-Kruppa principal point
```

The refactored runner defaults to single-direction RAFT to fit full-resolution `3554×858` images conservatively. The wide_fisheye best run uses `--bidirectional-verify`, matching the original forward-backward consistency check. The refactor explicitly clears torchvision RAFT's cached correlation pyramid after each forward pass, so this mode now runs on the 24GB 4090 here.

Verified output from the refactored code:

```text
run: outputs/wide_fisheye_kpps_tinysr_usac_bidir/kpps_result.json
trad-Kruppa pp error: 3.0049 px
LGC-Kruppa pp error:  0.5123 px
LGC estimate:         cx=2428.1256, cy=368.3293
target:               cx=2428.3616, cy=367.8746
```

## Generate TinySR x4 Inside This Package

If `TinySR` and the SwinIR x4 checkpoint exist:

```bash
python \
  code/run_kpps.py \
  --input-dir <raw-images> \
  --meta <camMeta.json> \
  --out-dir <run-output-dir> \
  --image-formation tinysr_x4_prewarp_lanczos4_area_x1 \
  --generate-tinysr-x4 \
  --progress
```

## Run Without TinySR

```bash
python \
  code/run_kpps.py \
  --input-dir <raw-images> \
  --meta <camMeta.json> \
  --out-dir <run-output-dir> \
  --image-formation linear \
  --progress
```

## Outputs

Each run writes:

```text
rectified/images/
rectified/sparse/cameras.txt
rectified/summary.json
fundamental_matrices.npy
kpps_result.json
```

`kpps_result.json` contains target intrinsics, pair statistics, trad-Kruppa result, and final LGC-Kruppa principal-point estimate.
