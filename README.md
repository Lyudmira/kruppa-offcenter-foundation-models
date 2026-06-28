# Kruppa Off-Center Principal Point & 3D Foundation-Model Ablation

Research code, patches, and technical notes studying:

1. **Calibration-free principal-point recovery** on wide-aspect rectilinearized fisheye sequences using a modernized full-K Kruppa self-calibration pipeline (TinySR-assisted image formation, dense RAFT correspondences, USAC_MAGSAC fundamental matrix estimation, and bidirectional flow verification).
2. **Intrinsic mismatch analysis** ($H = \hat{K}^{-1} K^*$) and **off-center principal-point ablations** on downstream 3D foundation / world models (LingBot-Map and HY-World / WorldMirror).

## Contents

- `code/kpps/`: Core Python library (`kruppa.py`, `fisheye_rect.py`, `flow_f.py`, `geometry.py`, `tinysr.py`, `ablation.py`, `io.py`).
- `code/run_kpps.py`, `code/run_ablation.py`, `code/run_fullk_kruppa_ablation.py`, `code/summarize_ablation.py`: CLI runners and ablation aggregators.
- `code/build_padded_xoff_dataset.py`, `code/build_indoors_cropped.py`, `code/build_wide_aspect_datasets.py`: Synthetic off-center and padded principal-point dataset builders.
- `code/hyworld/`: Patches and batch evaluation / merging scripts for HY-World / WorldMirror off-center ablations.
- `docs/TECH_REPORT.md`: Technical report on calibration-free principal-point recovery and downstream 3D foundation-model validation.
- `docs/current_math_problem.md`: Mathematical formulation of intrinsic mismatch ($H = \hat{K}^{-1} K^*$), ray reparameterization, and canonicalization.
- `docs/ref.md`: Prior mathematical notes on intrinsic mismatch and foundation priors.
- `scripts/setup_workspace.sh`: Environment bootstrap helper.

> **Note on data:** Raw image sequences and large 3DGS / PLY reconstruction artifacts are excluded from this repository. Supply your own rectilinearized fisheye or cropped pinhole sequences via the dataset builder scripts in `code/`.
