# HY-World / WorldMirror xoff ablation helpers

Scripts and patches for running [HY-WorldMirror 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0)
on the prepared `xoff` ablation image sets under `data/worldgen_ablation/`.

## One-shot instance setup

From a fresh Vast (or any CUDA) machine, after **`gh auth login`**:

```bash
gh repo clone Lyudmira/kruppa-offcenter-foundation-models
cd kruppa-offcenter-foundation-models
bash scripts/setup_workspace.sh
```

This clones all three GitHub repos, installs the **hyworld** + **litegs** Python stacks,
downloads `tencent/HY-World-2.0` → `HY-WorldMirror-2.0/`, applies the Turing patch,
and writes `${WORKSPACE}/.env`. The script **refuses to run** without `gh auth status`.

**LFS `.ply` policy (default):** Git LFS objects for `*.ply` larger than 10 MB are
**not** downloaded — an empty file with the same path is created instead. Smaller
`.ply` and all other LFS types (`.zip`, `.npy`, …) are pulled normally. To fetch
every `.ply`, run with `PULL_LARGE_PLY=1`.

## Turing GPU patch (required on sm75 and older)

FlashAttention in upstream HY-World requires Ampere (sm80+). On a Quadro RTX 8000
(Turing, sm75) apply:

```bash
cd /path/to/HY-World-2.0
git apply /path/to/kruppa-offcenter-foundation-models/code/hyworld/patches/attention_turing_sdpa_fallback.patch
```

This falls back to `F.scaled_dot_product_attention` when `major < 8`, and guards
FlashAttention import failures.

## Environment (tested 2026-06-28)

- Python 3.12, PyTorch 2.7.1+cu128
- `gsplat==1.5.3`, `flash-attn==2.8.3`
- Single Quadro RTX 8000 48GB: **max 13 frames @ 518 with GS head** (~46.5 GB peak)

## Batch layout (125 frames → 4×13)

Because global attention scales ~O(S²), we slide a **64-frame window** over the
sequence (starts `0 / 20 / 40 / 61`), take the **last 26** frames, **stride-2**
→ **13 frames** per GPU run. This yields 46 unique sampled frames spanning
indices 38–123 of the 125-frame sequence.

```bash
python code/hyworld/scripts/prepare_win64_batches.py \
  --src-root data/worldgen_ablation/indoor_scene_01_xoff+0_518 \
  --run-root /tmp/xoff+0_hyworld

cd /path/to/HY-World-2.0
export HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python /path/to/kruppa-offcenter-foundation-models/code/hyworld/scripts/run_worldmirror_batches.py \
  --manifest /tmp/xoff+0_hyworld/batches_win64_4x13.json \
  --model-root /path/to/HY-World-2.0 \
  --summary-out /tmp/xoff+0_hyworld/output/win64_4x13_summary.json
```

Curated outputs: `hyworld_runs/stride2/xoff+0/` (4×13),
`hyworld_runs/stride4/xoff+0/` (2×13), `hyworld_runs/stride5/xoff+0/` (1×13),
`hyworld_runs/stride6/xoff+0/` (1×13).
See `hyworld_runs/README.md`.

## No-prior 0-iteration ablation

To reproduce the `xoff-50` run where HY-World receives no camera prior, while the
exported COLMAP/eval scene still uses the real prior intrinsics:

```bash
python code/hyworld/scripts/run_no_prior_ablation.py
```

The script runs:

1. pool52 3x13 batch preparation;
2. manifest rewrite so each batch has `"prior": null`;
3. HY-World inference;
4. shared-camera merge;
5. ShorterSplatting/COLMAP export with `--use-prior-intrinsics`;
6. 0-iteration eval with `--sh_degree 0 --eval_split`;
7. archive into `hyworld_runs/merged/{hyoutput,result}/no-prior/xoff-50/`.

Useful variants:

```bash
# Re-archive already-computed /workspace/runs/xoff-50_hyworld_noprior only.
python code/hyworld/scripts/run_no_prior_ablation.py --archive-only

# Show commands without running them.
python code/hyworld/scripts/run_no_prior_ablation.py --dry-run
```
