# Calibration-Free Principal Point Recovery with Full-K Kruppa, Validated by a Downstream 3D Foundation Model

**Technical report / working draft**

> Status: draft. The previous version has been archived as
> [`TECH_REPORT-legacy.md`](TECH_REPORT-legacy.md). This version focuses on the
> simpler and more defensible traditional full-K Kruppa pipeline. The
> LingBot-Map downstream validation narrative is preserved, and the calibration
> result and ablation evidence are replaced with the current Full-K Kruppa results.

---

## Abstract

We study principal-point recovery for uncalibrated fisheye video after
largest-valid rectilinear formation. In this setting the principal point can be
hundreds of pixels away from the image center, while downstream 3D systems often
assume a centered pinhole camera. We use a classical DC/traditional full-K
Kruppa self-calibration pipeline, modernized with TinySR-assisted image
formation, dense RAFT correspondences, robust fundamental-matrix estimation, and
bidirectional flow verification. On the `wide_fisheye` sequence, a three-window
ablation over q25/q50/q75 temporal windows shows that **TinySR + USAC_MAGSAC +
bidirectional verification** is the most stable Full-K Kruppa configuration, with
mean principal-point error **4.08 px**, median **3.10 px**, and worst-window
error **6.13 px**.

Because physical ground-truth intrinsics are not available at scale, we propose
to validate the recovered off-center principal point through a downstream 3D
task: feed the same rectified frames into **LingBot-Map** and compare centered
unprojection against unprojection with our recovered `(cx, cy)`. This keeps the
image bytes fixed and changes only the principal point used in 3D
back-projection.

---

## 1. Introduction

Calibration is assumed solved. In practice it is solved only for cameras someone
paid to calibrate. Low-cost robots, consumer wearables, embedded fisheye modules,
and underwater cameras often have no reliable per-unit intrinsics. For these
cameras the principal point is not merely "near the center": manufacturing
asymmetry and, in our motivating case, an asymmetric field of view can move the
true optical axis hundreds of pixels away from the center of the largest valid
rectilinear crop.

This matters because downstream geometry systems unproject pixels through an
intrinsic matrix. If that matrix assumes a centered principal point while the
actual rectified camera is strongly off-center, every back-projected ray is
systematically mis-aimed. A feed-forward reconstructor can then produce geometry
that is warped by a camera-model error rather than by scene ambiguity.

This report focuses on two questions:

1. Can a classical full-K Kruppa self-calibration pipeline recover a useful
   off-center principal point from video alone?
2. Can a downstream 3D foundation model serve as an independent witness that the
   recovered principal point matters geometrically?

The answer to (1) is the DC/full-K Kruppa pipeline and ablation in Sec. 3. The
answer to (2) is the LingBot-Map A/B validation design in Sec. 4 and Appendix B.

---

## 2. Related Work

*(stub — to be expanded)*

- **Classical self-calibration / Kruppa equations.** Faugeras, Hartley, Sturm;
  the absolute conic / DIAC formulation. We use the traditional full-K Kruppa
  formulation as the calibration estimator rather than a fixed-focal
  principal-point-only solver.
- **Robust fundamental matrix estimation.** USAC / MAGSAC (`cv2.USAC_MAGSAC`)
  and GPU/OpenCV RANSAC baselines.
- **Dense correspondence.** RAFT optical flow with optional forward-backward
  verification.
- **Feed-forward 3D reconstruction.** VGGT and its streaming descendants
  (LingBot-Map). These models predict per-frame depth and a field-of-view-only
  pose encoding, then unproject through an intrinsic whose principal point is
  assumed to be the image center. This assumption is precisely what we probe.

---

## 3. DC/full-K Kruppa Pipeline

### 3.1 Overview

The current Full-K Kruppa chain uses:

```text
raw fisheye frames
  -> optional TinySR x4 super-resolution                 [kpps/tinysr.py]
  -> largest-valid rectilinear formation                 [kpps/fisheye_rect.py]
     (Lanczos4 at x4, then INTER_AREA downsample x1)
  -> RAFT dense optical flow                             [kpps/flow_f.py]
  -> optional bidirectional forward-backward verification [kpps/flow_f.py]
  -> fundamental matrices per adjacent pair              [kpps/flow_f.py]
  -> traditional full-K Kruppa self-calibration           [kpps/kruppa.py]
  -> K estimate / cameras.txt / ablation_summary.json
```

The DC-only ablation entry point is
[`run_fullk_kruppa_ablation.py`](code/run_fullk_kruppa_ablation.py). It is copied and
reduced from the existing ablation harness: it keeps dataset parsing,
image-formation caching, TinySR cache generation, RAFT/F estimation, and
`--bidir-axis`, but omits the residual/aggregation backend grid.

### 3.2 Why the principal point is off-center

The largest-valid rectification is where the pinhole image is formed and where
the off-center principal point arises as a physical consequence of the chosen
field of view. The fisheye field of view is asymmetric; the largest valid
rectilinear rectangle is therefore not centered on the optical axis. The
rectified camera has

```text
cx = -rxmin * fx ,   cy = -rymin * fy
```

as computed by
[`kpps/fisheye_rect.py`](code/kpps/fisheye_rect.py). Pushing the rectangle to the
largest valid extent maximizes usable field of view, but it also creates a
large principal-point offset. For `wide_fisheye`, the target rectified camera is
`3554 x 858` with

```text
cx = 2428.36, cy = 367.87
```

while the image center is roughly `(1777.0, 429.0)`.

### 3.3 Image formation, flow, and F estimation

TinySR x4 supplies finer source pixels before the severe fisheye-to-rectilinear
warp. The x4 rectified image is then area-downsampled to the final x1 image.
This does not change the Kruppa equations; it improves the upstream observation
quality before RAFT and F estimation.

RAFT provides dense correspondences. The important stability lever is
bidirectional forward-backward verification: a correspondence survives only if
the backward flow maps it back within a 1 px threshold. In the current DC
ablation this step consistently increases mean inlier ratios and reduces the
worst-case principal-point error.

Fundamental matrices are estimated from adjacent pairs using either:

- `gpu_ransac`
- `usac_magsac`

The full-K Kruppa estimator then fits `(fx, fy, cx, cy)` to all valid `F` via the
essential-matrix cubic constraint

```text
2 * E * E^T * E - tr(E * E^T) * E = 0
```

implemented in
[`estimate_full_k_traditional`](code/kpps/kruppa.py).

---

## 4. Full-K Kruppa Ablation on `wide_fisheye`

### 4.1 Experimental design

To reduce window-level accident, we run three temporal windows:

- `wide_fisheye_q25`
- `wide_fisheye_q50`
- `wide_fisheye_q75`

For each window we run the full 2 x 2 x 2 DC-only factorial:

```text
formation: linear / TinySR
estimator: gpu_ransac / usac_magsac
bidir:     false / true
```

This produces 24 DC/full-K Kruppa results. The output is
`code_runs/wide_fisheye_fullk_kruppa_ablation_q25_q50_q75_2x2x2/ablation_summary.json`.

### 4.2 Per-window results

| window | formation | estimator | bidir | pp error | dx | dy | mean inlier ratio |
|---|---|---|---:|---:|---:|---:|---:|
| q25 | linear | gpu_ransac | false | 27.815 | -27.200 | -5.815 | 0.178 |
| q25 | linear | gpu_ransac | true | 18.424 | 9.569 | -15.743 | 0.729 |
| q25 | linear | usac_magsac | false | 23.405 | 5.250 | -22.808 | 0.242 |
| q25 | linear | usac_magsac | true | 4.794 | -4.152 | 2.396 | 0.878 |
| q25 | TinySR | gpu_ransac | false | 27.079 | -26.102 | -7.206 | 0.184 |
| q25 | TinySR | gpu_ransac | true | 15.800 | -15.283 | 4.008 | 0.730 |
| q25 | TinySR | usac_magsac | false | 16.106 | -13.278 | -9.115 | 0.257 |
| q25 | TinySR | usac_magsac | true | 6.126 | -4.630 | 4.011 | 0.866 |
| q50 | linear | gpu_ransac | false | 5.764 | 5.242 | 2.397 | 0.349 |
| q50 | linear | gpu_ransac | true | 7.248 | 5.565 | 4.643 | 0.773 |
| q50 | linear | usac_magsac | false | 3.895 | 3.835 | -0.682 | 0.435 |
| q50 | linear | usac_magsac | true | 3.141 | 3.092 | 0.551 | 0.909 |
| q50 | TinySR | gpu_ransac | false | 3.674 | 3.654 | 0.382 | 0.339 |
| q50 | TinySR | gpu_ransac | true | 4.331 | 2.980 | 3.143 | 0.765 |
| q50 | TinySR | usac_magsac | false | 10.413 | 9.902 | 3.222 | 0.425 |
| q50 | TinySR | usac_magsac | true | 3.005 | 3.005 | -0.024 | 0.893 |
| q75 | linear | gpu_ransac | false | 13.464 | -13.196 | 2.674 | 0.252 |
| q75 | linear | gpu_ransac | true | 14.771 | 14.749 | 0.793 | 0.786 |
| q75 | linear | usac_magsac | false | 8.752 | 8.728 | 0.654 | 0.327 |
| q75 | linear | usac_magsac | true | 8.813 | 8.288 | 2.998 | 0.920 |
| q75 | TinySR | gpu_ransac | false | 4.891 | 3.096 | 3.787 | 0.275 |
| q75 | TinySR | gpu_ransac | true | 6.066 | -4.244 | -4.335 | 0.757 |
| q75 | TinySR | usac_magsac | false | 1.516 | 0.375 | 1.469 | 0.353 |
| q75 | TinySR | usac_magsac | true | 3.103 | 2.581 | -1.722 | 0.907 |

### 4.3 Summary across windows

| rank | formation | estimator | bidir | q25 | q50 | q75 | mean | median | max |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | TinySR | usac_magsac | true | 6.126 | 3.005 | 3.103 | **4.078** | **3.103** | **6.126** |
| 2 | linear | usac_magsac | true | 4.794 | 3.141 | 8.813 | 5.583 | 4.794 | 8.813 |
| 3 | TinySR | gpu_ransac | true | 15.800 | 4.331 | 6.066 | 8.733 | 6.066 | 15.800 |
| 4 | TinySR | usac_magsac | false | 16.106 | 10.413 | 1.516 | 9.345 | 10.413 | 16.106 |
| 5 | TinySR | gpu_ransac | false | 27.079 | 3.674 | 4.891 | 11.881 | 4.891 | 27.079 |
| 6 | linear | usac_magsac | false | 23.405 | 3.895 | 8.752 | 12.017 | 8.752 | 23.405 |
| 7 | linear | gpu_ransac | true | 18.424 | 7.248 | 14.771 | 13.481 | 14.771 | 18.424 |
| 8 | linear | gpu_ransac | false | 27.815 | 5.764 | 13.464 | 15.681 | 13.464 | 27.815 |

The strongest conclusion is not that every component wins in every individual
window. It is that the full combination **TinySR + USAC_MAGSAC + bidirectional
verification** has the best mean, best median, and lowest worst-window error.
Bidirectional verification is especially important: for TinySR + USAC, the mean
inlier ratio rises from `0.345` to `0.888`, and the mean DC/full-K principal
point error drops from `9.345 px` to `4.078 px`.

---

## 5. Validation Without Ground Truth: LingBot-Map as Witness

### 5.1 The idea

We have no calibrated physical reference for `(cx, cy)`. We therefore validate
the estimate by its downstream geometric consequence. We feed the rectified
frames into LingBot-Map (a feed-forward, image-only point-cloud reconstructor;
[`lingbot-map/demo.py`](../lingbot-map/demo.py)) and compare two conditions that
differ in exactly one variable: the principal point used when depth is
unprojected to 3D.

| condition | principal point in unprojection | images fed to model |
|---|---|---|
| A, control | image center `(W/2, H/2)` | identical |
| B, ours | recovered off-center `(cx, cy)` | identical |

Because the images are byte-identical, any difference in the point cloud is
attributable to the principal point alone. No cropping, padding, or resampling
is applied to the input frames; the off-center rectified frame is preserved.

### 5.2 Why this model is a valid witness

LingBot-Map encodes pose as `[T(3), quat(4), FoV(2)]` — focal/FoV only, no
principal point
([`pose_enc.py:56-65`](../lingbot-map/lingbot_map/utils/pose_enc.py#L56-L65)).
When it reconstructs an intrinsic matrix to unproject depth, it hard-codes the
principal point to image center
([`pose_enc.py:128-129`](../lingbot-map/lingbot_map/utils/pose_enc.py#L128-L129)).
The demo builds its point cloud by depth-unprojection through that intrinsic
([`demo.py` `use_point_map=False`](../lingbot-map/demo.py#L727);
unprojection math at
[`geometry.py:113-119`](../lingbot-map/lingbot_map/utils/geometry.py#L113-L119),
`x = (u - cu) / fu * depth`). The center assumption is reinforced in
preprocessing, which overwrites any supplied principal point to center
([`load_fn.py:234-235`](../lingbot-map/lingbot_map/utils/load_fn.py#L234-L235)).

So LingBot-Map is independent of the Kruppa estimator, provably sensitive to the
principal point through unprojection, and emits an inspectable point cloud.

### 5.3 Predicted outcomes

- **B markedly better than A**: correcting the principal point in unprojection
  yields measurable geometric gain; centered-principal-point assumptions are a
  systematic failure mode for this camera class.
- **B only marginally better**: the dominant distortion is upstream, baked into
  the depth/FoV predicted under the centered assumption; fixing unprojection
  alone is insufficient.

This A/B is implemented at the code level (Appendix B), but the point-cloud
quality evaluation is still pending.

### 5.4 HY-World / WorldMirror witness (xoff ablation)

A second downstream validation path uses the prepared off-center indoor benchmark
`xoff±N` image sets (`data/worldgen_ablation/`). Unlike the LingBot-Map A/B,
these frames are synthetic ablations: the JPEG bytes and `prior_intrinsics.json`
already encode the principal-point offset, so we can sweep `|xoff|` directly.

**HY-WorldMirror 2.0** accepts `prior_intrinsics.json` at inference time and
emits depth, normals, a dense point cloud, and a 3D Gaussian splat
(`gaussians.ply`). On a single 48 GB Turing GPU, global attention limits GS
inference to **13 frames @ 518** (~46.5 GB peak). We therefore tile the 125-frame
sequence as **4×13-frame batches** (64-frame sliding window, last-26 stride-2).
Curated `xoff+0` outputs are in `hyworld_runs/stride2/` and `hyworld_runs/stride4/`;
scripts and the Turing
FlashAttention patch are in `code/hyworld/`.

**Working hypothesis:** as `|xoff|` grows, saved geometry / GS quality should
degrade if custom intrinsics are ineffective or applied too late. **Status:**
`xoff+0` baseline batches complete; `xoff-10 … -100` runs pending.

---

## 6. Limitations

- Single scene and single camera family so far.
- The reference principal point used for pixel-error reporting comes from the
  rectification geometry, not an independent physical calibration.
- DC/full-K Kruppa is still sensitive to window choice; the q25/q50/q75 ablation
  reduces but does not eliminate this concern.
- LingBot-Map correction currently changes only the unprojection layer; upstream
  depth and FoV predictions remain center-assumption conditioned.
- Only one downstream witness is currently available at comparable quality.
- HY-World single-GPU runs cover 46/125 stride-2 samples; batches are not
  globally aligned. Saved `camera_params.json` may not reflect injected prior `cy`.

---

## Appendix A. The off-center principal point is physical, not a bug

The off-center principal point is not a broken undistortion. The rectified
rectangle is off-center because the camera's field of view is asymmetric.
Maximizing the valid rectangle places the optical axis away from the rectangle's
center. Moving the principal point to the image center would claim the optical
axis is somewhere it is not. The only honest centered-principal-point image is a
symmetric crop, which destroys the large offset that makes the problem
interesting. We therefore do not transform the image; we correct the consumer's
belief about where the principal point is.

---

## Appendix B. Implementation of the principal-point injection in LingBot-Map

The "transform to a centered-principal-point input" is realized without touching
a single pixel. We do not crop, pad, or resample the image. We correct the
principal point used by the model's final unprojection.

### B.1 Where the assumption lives

1. Pose encoding has no principal point:
   [`pose_enc.py:56-65`](../lingbot-map/lingbot_map/utils/pose_enc.py#L56-L65).
2. Intrinsic reconstruction hard-codes center:
   [`pose_enc.py:128-129`](../lingbot-map/lingbot_map/utils/pose_enc.py#L128-L129).
3. Preprocessing overwrites supplied pp to center:
   [`load_fn.py:234-235`](../lingbot-map/lingbot_map/utils/load_fn.py#L234-L235).

Point cloud is built by depth-unprojection through (2):
[`demo.py:727`](../lingbot-map/demo.py#L727) (`use_point_map=False`),
[`geometry.py:113-119`](../lingbot-map/lingbot_map/utils/geometry.py#L113-L119).

### B.2 Changes made

- `pose_encoding_to_extri_intri` gains an optional `principal_point=(cx, cy)`
  argument
  ([`pose_enc.py:72-130`](../lingbot-map/lingbot_map/utils/pose_enc.py#L72-L130)).
  When `None`, behavior is byte-identical to upstream. When provided, the given
  `(cx, cy)` is written into the reconstructed intrinsic.
- `demo.py` gains:
  - `parse_pinhole_cameras_txt`, which reads a COLMAP `PINHOLE` line
    (`1 PINHOLE W H fx fy cx cy`);
  - `map_principal_point_to_model_space`, which maps `(cx, cy)` from rectified
    image pixels into the model's 518-space while matching
    `load_and_preprocess_images(mode="pad")`;
  - CLI flags `--cameras_txt` and `--principal_point CX CY W H`, wired into
    `postprocess(..., principal_point=...)` before unprojection.
- `scripts/ab_principal_point.sh` runs condition A vs B with
  `--crop_aspect none` and exports both point clouds.

### B.3 Verification status

- Geometry mapper unit-tested: centered pp maps to model center within
  sub-pixel rounding; off-center offsets scale by the exact resize factor.
- Syntax / CLI registration / caller compatibility checked.
- Not yet run: end-to-end point-cloud A/B with a chosen metric.

---

## Appendix C. HY-World reproduction (xoff+0, 4×13 batches)

```bash
# 1. Clone HY-World-2.0 and apply Turing patch
git clone https://github.com/Tencent-Hunyuan/HY-World-2.0.git
cd HY-World-2.0
git apply ../kruppa-offcenter-foundation-models/code/hyworld/patches/attention_turing_sdpa_fallback.patch

# 2. Prepare batches (symlinks + prior subsets)
python ../kruppa-offcenter-foundation-models/code/hyworld/scripts/prepare_win64_batches.py \
  --src-root ../kruppa-offcenter-foundation-models/data/worldgen_ablation/indoor_scene_01_xoff+0_518 \
  --run-root /tmp/xoff+0_hyworld

# 3. Run WorldMirror (needs HY-WorldMirror-2.0 weights)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python ../kruppa-offcenter-foundation-models/code/hyworld/scripts/run_worldmirror_batches.py \
  --manifest /tmp/xoff+0_hyworld/batches_win64_4x13.json \
  --model-root . \
  --summary-out /tmp/xoff+0_hyworld/output/win64_4x13_summary.json
```

Committed outputs: `hyworld_runs/stride2/xoff+0/output/input_win64_s{000,020,040,061}_stride2/`
and `hyworld_runs/stride4/xoff+0/output/input_win64_s{000,061}_stride4/`.

---

## Appendix D. Open questions

1. **Second-order coupling.** Injecting `(cx, cy)` corrects only unprojection.
   The network's predicted depth and FoV were inferred under the centered
   principal-point assumption. The A/B magnitude tells us how large this
   remaining term is.
2. **Metric choice.** With no GT cloud, candidate metrics include multi-view
   self-consistency, planarity of known-flat structures, and confidence mass.
3. **Witness cross-validation.** A second image-only reconstructor would reduce
   dependence on LingBot-Map alone.
4. **Scale.** More cameras and scenes are needed.
5. **Magic numbers.** Bidirectional consistency threshold, RAFT sampling count,
   and RANSAC thresholds should be ablated.

---

## Appendix E. Reproduction Commands

DC-only 3-window 2 x 2 x 2 ablation:

```bash
cd ./code

python run_fullk_kruppa_ablation.py \
  --dataset wide_fisheye_q25 \
    --meta /path/to/fisheye_wide/raw/camMeta.json \
    --input-dir /path/to/fisheye_wide/undistorted/raw \
    --image-list ./wide_fisheye/source_images_q25.txt \
    --tinysr-x4-dir ./code_runs/wide_fisheye_tinysr_usac_bidir_q25_q75_30grid/wide_fisheye_q25/tinysr_x4 \
  --dataset wide_fisheye_q50 \
    --meta /path/to/fisheye_wide/raw/camMeta.json \
    --input-dir /path/to/fisheye_wide/undistorted/raw \
    --image-list /path/to/fisheye_wide/source_images.txt \
    --tinysr-x4-dir /path/to/fisheye_wide/images_x4_tinysr \
  --dataset wide_fisheye_q75 \
    --meta /path/to/fisheye_wide/raw/camMeta.json \
    --input-dir /path/to/fisheye_wide/undistorted/raw \
    --image-list ./wide_fisheye/source_images_q75.txt \
    --tinysr-x4-dir ./code_runs/wide_fisheye_tinysr_usac_bidir_q25_q75_30grid/wide_fisheye_q75/tinysr_x4 \
  --out-dir ./code_runs/wide_fisheye_fullk_kruppa_ablation_q25_q50_q75_2x2x2 \
  --formation-axis linear tinysr_x4_prewarp_lanczos4_area_x1 \
  --estimator-axis gpu_ransac usac_magsac \
  --full-factorial \
  --bidir-axis \
  --pair-stride 1 \
  --progress
```

LingBot-Map A/B validation:

```bash
cd /path/to/workspace
scripts/ab_principal_point.sh <model.pt> <rectified_images/> <cameras.txt> output/ab_pp
# A: output/ab_pp/A_center/sparse/0
# B: output/ab_pp/B_offcenter/sparse/0
```
