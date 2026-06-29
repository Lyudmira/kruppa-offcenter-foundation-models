#!/usr/bin/env bash
# setup_workspace.sh — one-shot bootstrap for the xoff ablation stack.
#
# Prepares:
#   1. Three GitHub repos (kruppa private + HY-World + ShorterSplatting)
#   2. Two Python stacks in one venv:
#        - hyworld  : WorldMirror inference (torch, gsplat, flash-attn, …)
#        - litegs   : ShorterSplatting CUDA extensions (fused_ssim, litegs_fused, …)
#   3. HuggingFace weights: tencent/HY-World-2.0 → HY-WorldMirror-2.0/
#
# LFS policy: pull non-.ply LFS assets, but keep large .ply files as empty
# placeholders. This matches the space-constrained workflow used on these
# instances; restore specific PLYs later only when needed.
#
# REQUIREMENT: GitHub CLI must be logged in before running (private repo access).
#   gh auth login
#   gh auth status
#
# Usage:
#   bash scripts/setup_workspace.sh
#   WORKSPACE=/data WORKSPACE_VENV=/venv/main bash scripts/setup_workspace.sh
#
set -euo pipefail

# ── config ────────────────────────────────────────────────────────────────────
WORKSPACE="${WORKSPACE:-/workspace}"
VENV="${WORKSPACE_VENV:-/venv/main}"
HF_HOME="${HF_HOME:-${WORKSPACE}/.hf_home}"

KRUPPA_REPO="${KRUPPA_REPO:-Lyudmira/kruppa-offcenter-foundation-models}"
HYWORLD_REPO="${HYWORLD_REPO:-Tencent-Hunyuan/HY-World-2.0}"
SHORTSPLAT_REPO="${SHORTSPLAT_REPO:-MachinePerceptionLab/ShorterSplatting}"

KRUPPA_DIR="${WORKSPACE}/kruppa-offcenter-foundation-models"
HYWORLD_DIR="${WORKSPACE}/HY-World-2.0"
SHORTSPLAT_DIR="${WORKSPACE}/ShorterSplatting"

HF_MODEL_REPO="tencent/HY-World-2.0"
HF_MODEL_SUBFOLDER="HY-WorldMirror-2.0"
MODEL_MARKER="${HYWORLD_DIR}/${HF_MODEL_SUBFOLDER}/model.safetensors"

TURING_PATCH_FILE="${KRUPPA_DIR}/code/hyworld/patches/attention_turing_sdpa_fallback.patch"
STREAM_GS_PLY_PATCH_FILE="${KRUPPA_DIR}/code/hyworld/patches/hyworld_stream_gs_ply.patch"

PLY_MAX_BYTES=$((10 * 1024 * 1024))
FORCE_TURING_PATCH="${FORCE_TURING_PATCH:-auto}"
APPLY_STREAM_GS_PLY_PATCH="${APPLY_STREAM_GS_PLY_PATCH:-1}"

# Blackwell-compatible stack with a prebuilt FlashAttention wheel.
# This avoids compiling flash-attn from source, which is slow and memory-heavy.
TORCH_VERSION="${TORCH_VERSION:-2.9.1+cu130}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.1+cu130}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
FLASH_ATTN_WHEEL_URL="${FLASH_ATTN_WHEEL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
RECOMMENDED_COMPUTE_CAPABILITY="${RECOMMENDED_COMPUTE_CAPABILITY:-12.0}"
RECOMMENDED_CGROUP_MEMORY_GB="${RECOMMENDED_CGROUP_MEMORY_GB:-14}"

# ── helpers ───────────────────────────────────────────────────────────────────
log()  { printf '\n==> %s\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

activate_venv() {
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
}

install_glm_headers() {
  if [[ -f /usr/include/glm/gtc/type_ptr.hpp ]]; then
    return 0
  fi

  if command -v apt-get >/dev/null 2>&1; then
    log "system deps: installing libglm-dev for gsplat"
    apt-get update
    apt-get install -y --no-install-recommends libglm-dev
  else
    die "missing GLM headers (/usr/include/glm/gtc/type_ptr.hpp) and apt-get is unavailable"
  fi
}

pip_install_torch_stack() {
  log "PyTorch stack: torch ${TORCH_VERSION}, torchvision ${TORCHVISION_VERSION}"
  pip install --force-reinstall --no-cache-dir --index-url "${TORCH_INDEX_URL}" \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}"
  python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
PY
}

pip_install_flash_attn_wheel() {
  log "FlashAttention: installing prebuilt wheel for torch 2.9 + CUDA 13"
  pip install --force-reinstall --no-deps "${FLASH_ATTN_WHEEL_URL}"
  python - <<'PY'
import torch
import flash_attn
from flash_attn import flash_attn_func

q = torch.randn(2, 64, 4, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 64, 4, 64, device="cuda", dtype=torch.float16)
v = torch.randn(2, 64, 4, 64, device="cuda", dtype=torch.float16)
y = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
torch.cuda.synchronize()
print("flash_attn", flash_attn.__version__, "OK", tuple(y.shape), y.dtype)
PY
}

pip_install_hyworld_python_deps() {
  log "HY-World Python deps: install compatible pinned stack"

  # panogen/setup.py carries the versions that worked in this environment:
  # numpy==2.2.0, diffusers==0.36.0, transformers==4.57.1, etc.
  pip install --no-build-isolation -e "${HYWORLD_DIR}/hyworld2/panogen"

  # Root requirements.txt pins old torch/torchvision/numpy/scipy/opencv/open3d
  # versions. Install the remaining runtime deps explicitly so the torch stack
  # above remains intact and Blackwell-compatible.
  pip install \
    tensorboard \
    accelerate \
    peft \
    safetensors \
    omegaconf \
    kornia \
    openai \
    easydict \
    timm \
    cupy-cuda13x \
    "imageio[ffmpeg]" \
    decord \
    imagesize \
    matplotlib \
    scikit-image \
    ftfy \
    regex \
    trimesh \
    plyfile \
    "open3d>=0.19" \
    "pycolmap>=3.10" \
    torchmetrics \
    loguru \
    tqdm \
    viser \
    tyro \
    splines \
    pymeshlab \
    scikit-build-core \
    nanobind \
    pybind11 \
    ninja \
    jaxtyping \
    rich

  # Keep panogen's numpy pin after dependency resolution.
  pip install --force-reinstall "numpy==2.2.0"
}

pip_install_hyworld_cuda_extensions() {
  log "HY-World CUDA/C++ extensions"
  install_glm_headers
  export TORCH_CUDA_ARCH_LIST MAX_JOBS
  MAX_JOBS="${MAX_JOBS:-$(nproc)}"

  pip install --no-build-isolation --no-deps -e \
    "${HYWORLD_DIR}/hyworld2/worldgen/third_party/gsplat_maskgaussian"
  pip install --no-build-isolation --no-deps \
    "${HYWORLD_DIR}/hyworld2/worldgen/third_party/navmesh"
}

pip_install_hyworld_git_deps() {
  log "HY-World git deps"
  export TORCH_CUDA_ARCH_LIST MAX_JOBS
  MAX_JOBS="${MAX_JOBS:-$(nproc)}"

  pip install --no-build-isolation "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787"
  pip install --no-build-isolation "git+https://github.com/nianticlabs/spz.git@v3.0.0"
  pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
  pip install --no-build-isolation "git+https://github.com/microsoft/MoGe.git@0286b495230a074aadf1c76cc5c679e943e5d1c6"

  # Some git deps can relax numpy upward; restore panogen's known-good pin.
  pip install --force-reinstall "numpy==2.2.0"
}

repo_ready() {
  [[ -d "${1}/.git" ]]
}

apply_turing_patch() {
  [[ -f "${TURING_PATCH_FILE}" ]] || die "patch not found: ${TURING_PATCH_FILE}"
  cd "${HYWORLD_DIR}"
  if git apply --check "${TURING_PATCH_FILE}" 2>/dev/null; then
    git apply "${TURING_PATCH_FILE}"
    log "applied Turing SDPA fallback patch"
  else
    log "Turing patch already applied (or not needed) — skip"
  fi
}

apply_stream_gs_ply_patch() {
  [[ "${APPLY_STREAM_GS_PLY_PATCH}" == "1" ]] || {
    log "stream GS PLY patch disabled by APPLY_STREAM_GS_PLY_PATCH=0"
    return 0
  }
  [[ -f "${STREAM_GS_PLY_PATCH_FILE}" ]] || die "patch not found: ${STREAM_GS_PLY_PATCH_FILE}"
  cd "${HYWORLD_DIR}"
  if git apply --check "${STREAM_GS_PLY_PATCH_FILE}" 2>/dev/null; then
    git apply "${STREAM_GS_PLY_PATCH_FILE}"
    log "applied stream GS PLY save patch"
  else
    log "stream GS PLY patch already applied (or not applicable) — skip"
  fi
}

is_turing_gpu() {
  if [[ "${FORCE_TURING_PATCH}" == "1" ]]; then
    return 0
  fi
  if [[ "${FORCE_TURING_PATCH}" == "0" ]]; then
    return 1
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    local cc
    while IFS= read -r cc; do
      cc="${cc//[[:space:]]/}"
      [[ "${cc}" == "7.5" ]] && return 0
    done < <(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
    return 1
  fi

  activate_venv
  python - <<'PY'
import sys

try:
    import torch
except Exception:
    sys.exit(1)

if not torch.cuda.is_available():
    sys.exit(1)

for idx in range(torch.cuda.device_count()):
    major, minor = torch.cuda.get_device_capability(idx)
    if (major, minor) == (7, 5):
        sys.exit(0)

sys.exit(1)
PY
}

maybe_apply_turing_patch() {
  if is_turing_gpu; then
    apply_turing_patch
  else
    log "Turing GPU not detected — skip Turing SDPA fallback patch"
  fi
}

clone_or_update() {
  local label="$1" dir="$2" clone_cmd="$3"
  if repo_ready "${dir}"; then
    log "${label}: already cloned at ${dir} — git pull"
    git -C "${dir}" pull --ff-only || log "${label}: pull skipped (diverged or offline)"
  else
    log "${label}: cloning → ${dir}"
    mkdir -p "$(dirname "${dir}")"
    eval "${clone_cmd}"
  fi
}

# Return LFS blob size from a pointer file, or empty string if not a pointer.
lfs_pointer_size() {
  local f="$1"
  [[ -f "${f}" ]] || return 0
  grep -q '^version https://git-lfs.github.com' "${f}" 2>/dev/null || return 0
  awk '/^size / { print $2; exit }' "${f}"
}

materialize_lfs() {
  local repo="$1"
  [[ -d "${repo}/.git" ]] || return 0

  log "LFS ${repo}: pull non-.ply assets"
  git -C "${repo}" lfs pull --exclude="*.ply" \
    || log "WARN: git lfs pull --exclude='*.ply' failed for ${repo}"

  log "LFS ${repo}: .ply policy — download <= $((PLY_MAX_BYTES / 1024 / 1024)) MB, else empty placeholder"
  local ply size rel
  while IFS= read -r -d '' ply; do
    rel="${ply#"${repo}/"}"
    if [[ ! -s "${ply}" ]]; then
      log "  existing empty placeholder ${rel}"
      continue
    fi
    size="$(lfs_pointer_size "${ply}")"
    if [[ -z "${size}" ]]; then
      log "  existing full .ply ${rel} — keep as-is"
      continue
    fi
    if (( size > PLY_MAX_BYTES )); then
      : >"${ply}"
      log "  placeholder ${rel} (would be ${size} bytes)"
    else
      git -C "${repo}" lfs pull --include="${rel}" \
        || log "  WARN: failed to pull ${rel}"
    fi
  done < <(find "${repo}" -name '*.ply' -type f -print0 2>/dev/null)
}

print_recommendations() {
  log "recommended hardware/runtime notes"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || true
  fi
  if [[ -f /sys/fs/cgroup/memory.max ]]; then
    local mem_max
    mem_max="$(cat /sys/fs/cgroup/memory.max)"
    if [[ "${mem_max}" != "max" ]]; then
      python - <<PY
mem = int("${mem_max}") / (1024**3)
rec = float("${RECOMMENDED_CGROUP_MEMORY_GB}")
print(f"cgroup memory.max: {mem:.2f} GiB; observed working instance was about {rec:.1f}+ GiB with stream-save patch")
PY
    else
      echo "cgroup memory.max: max"
    fi
  fi
  echo "recommended compute capability: ${RECOMMENDED_COMPUTE_CAPABILITY}; current script defaults TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
}

install_hyworld_env() {
  log "env [hyworld]: Python deps for WorldMirror inference"
  activate_venv

  [[ -f "${HYWORLD_DIR}/requirements.txt" ]] \
    || die "HY-World requirements.txt missing — clone HY-World-2.0 first"

  pip install --upgrade pip wheel setuptools
  pip_install_torch_stack
  pip_install_flash_attn_wheel
  pip_install_hyworld_python_deps
  pip_install_hyworld_cuda_extensions
  pip_install_hyworld_git_deps

  python - <<'PY'
import torch, gsplat, flash_attn, pytorch3d, recast
print("HY-World imports OK", torch.__version__, torch.version.cuda)
PY
}

install_litegs_env() {
  log "env [litegs]: ShorterSplatting / LiteGS CUDA extensions"
  activate_venv

  [[ -d "${SHORTSPLAT_DIR}/litegs" ]] || die "ShorterSplatting litegs/ missing — reclone with --recursive"

  export TORCH_CUDA_ARCH_LIST MAX_JOBS
  MAX_JOBS="${MAX_JOBS:-$(nproc)}"

  grep -v '^fused-ssim' "${SHORTSPLAT_DIR}/requirement.txt" | xargs -r pip install

  # Install submodules first, then install the package itself with --no-deps.
  # Without --no-deps, pip can replace the torch stack and break flash-attn.
  pip uninstall -y fused-ssim simple-knn litegs-fused FastLanczos lite-gaussian-splatting || true
  pip install --no-build-isolation --no-deps --force-reinstall "${SHORTSPLAT_DIR}/litegs/submodules/fused_ssim"
  pip install --no-build-isolation --no-deps --force-reinstall "${SHORTSPLAT_DIR}/litegs/submodules/simple-knn"
  pip install --no-build-isolation --no-deps --force-reinstall "${SHORTSPLAT_DIR}/litegs/submodules/gaussian_raster"
  pip install --no-build-isolation --no-deps --force-reinstall "${SHORTSPLAT_DIR}/litegs/submodules/lanczos-resampling"

  rm -rf "${SHORTSPLAT_DIR}/build" "${SHORTSPLAT_DIR}"/*.egg-info
  pip install --no-build-isolation --no-deps --force-reinstall "${SHORTSPLAT_DIR}"

  python - <<'PY'
import fused_ssim, simple_knn._C, litegs_fused, FastLanczos
print("LiteGS CUDA extensions OK")
PY
}

download_hyworld_model() {
  if [[ -f "${MODEL_MARKER}" ]]; then
    log "HF model already present: ${MODEL_MARKER} — skip download"
    return 0
  fi

  log "HF model: ${HF_MODEL_REPO}/${HF_MODEL_SUBFOLDER} → ${HYWORLD_DIR}"
  mkdir -p "${HF_HOME}" "${HYWORLD_DIR}"
  export HF_HOME

  hf download "${HF_MODEL_REPO}" \
    --include "${HF_MODEL_SUBFOLDER}/*" \
    --local-dir "${HYWORLD_DIR}"

  [[ -f "${MODEL_MARKER}" ]] || die "download finished but ${MODEL_MARKER} not found"
  log "HF model ready ($(du -sh "${HYWORLD_DIR}/${HF_MODEL_SUBFOLDER}" | cut -f1))"
}

write_workspace_env() {
  local env_file="${WORKSPACE}/.env"
  log "writing ${env_file}"
  cat >"${env_file}" <<EOF
# Auto-generated by scripts/setup_workspace.sh — sourced by login shells & supervisor
WORKSPACE="${WORKSPACE}"
HF_HOME="${HF_HOME}"
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PYTHONPATH="${HYWORLD_DIR}:${SHORTSPLAT_DIR}:\${PYTHONPATH:-}"
EOF
}

verify_stack() {
  log "verification"
  activate_venv
  export HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PYTHONPATH="${HYWORLD_DIR}:${SHORTSPLAT_DIR}:${PYTHONPATH:-}"

  [[ -d "${KRUPPA_DIR}/data/worldgen_ablation" ]] \
    || log "WARN: ablation data not in repo — check clone / LFS"

  python - <<'PY'
import os, sys
from pathlib import Path

workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
checks = {
    "kruppa": workspace / "kruppa-offcenter-foundation-models",
    "hyworld": workspace / "HY-World-2.0",
    "shortsplat": workspace / "ShorterSplatting",
    "model": workspace / "HY-World-2.0" / "HY-WorldMirror-2.0" / "model.safetensors",
}
for name, path in checks.items():
    ok = path.exists()
    print(f"  {'OK' if ok else 'MISSING':7} {name}: {path}")
    if not ok:
        sys.exit(1)

import torch
from flash_attn import flash_attn_func
import gsplat, pytorch3d, fused_ssim, simple_knn._C, litegs_fused, FastLanczos

print(f"  OK      torch {torch.__version__} cuda={torch.cuda.is_available()} torch_cuda={torch.version.cuda}")
if torch.cuda.is_available():
    q = torch.randn(2, 64, 4, 64, device="cuda", dtype=torch.float16)
    y = flash_attn_func(q, q, q, dropout_p=0.0, causal=False)
    torch.cuda.synchronize()
    print(f"  OK      flash_attn {tuple(y.shape)} {y.dtype}")
print("  OK      all imports")
PY
}

# ── gate: gh login required ─────────────────────────────────────────────────
require_cmd gh
require_cmd git
require_cmd git-lfs

log "checking GitHub CLI authentication (required for private kruppa repo)"
if ! gh auth status >/dev/null 2>&1; then
  cat >&2 <<'EOF'

GitHub CLI is not authenticated.

This script clones the private repo Lyudmira/kruppa-offcenter-foundation-models
and must run only after you log in:

  gh auth login

Then verify:

  gh auth status
  gh repo view Lyudmira/kruppa-offcenter-foundation-models

Re-run this script after login.

EOF
  exit 1
fi

GH_USER="$(gh api user -q .login 2>/dev/null || true)"
log "gh authenticated as: ${GH_USER:-unknown}"

if ! gh repo view "${KRUPPA_REPO}" --json name -q .name >/dev/null 2>&1; then
  die "cannot access ${KRUPPA_REPO} — check gh auth and repo permissions"
fi

[[ -d "${VENV}" ]] || die "Python venv not found: ${VENV} (set WORKSPACE_VENV if different)"

# ── 1. clone three GitHub projects ────────────────────────────────────────────
log "step 1/4: GitHub repos"

clone_or_update "kruppa (private)" "${KRUPPA_DIR}" \
  "GIT_LFS_SKIP_SMUDGE=1 gh repo clone '${KRUPPA_REPO}' '${KRUPPA_DIR}'"

clone_or_update "HY-World-2.0" "${HYWORLD_DIR}" \
  "gh repo clone '${HYWORLD_REPO}' '${HYWORLD_DIR}'"

clone_or_update "ShorterSplatting" "${SHORTSPLAT_DIR}" \
  "gh repo clone '${SHORTSPLAT_REPO}' '${SHORTSPLAT_DIR}' -- --recursive"

# LFS: pull non-.ply data/results; large .ply files remain empty placeholders.
if repo_ready "${KRUPPA_DIR}"; then
  materialize_lfs "${KRUPPA_DIR}"
fi

# HY-World recastnavigation submodule (only needed for worldgen; cheap to init)
if repo_ready "${HYWORLD_DIR}"; then
  git -C "${HYWORLD_DIR}" submodule update --init --recursive 2>/dev/null \
    || log "HY-World submodules: skip (worldrecon-only)"
fi

maybe_apply_turing_patch
apply_stream_gs_ply_patch
print_recommendations

# ── 2. two environments (same venv, two stacks) ─────────────────────────────
log "step 2/4: Python env [hyworld] — WorldMirror inference"
install_hyworld_env

log "step 3/4: Python env [litegs] — ShorterSplatting CUDA extensions"
install_litegs_env

# ── 3. HuggingFace HY-WorldMirror model ───────────────────────────────────────
log "step 4/4: HuggingFace model weights"
require_cmd hf
download_hyworld_model

write_workspace_env
verify_stack

cat <<EOF

✓ Workspace ready under ${WORKSPACE}

  kruppa-offcenter-foundation-models/   ablation data + pipeline scripts
  HY-World-2.0/                         WorldMirror code + ${HF_MODEL_SUBFOLDER}/
  ShorterSplatting/                     LiteGS training / eval
  .hf_home/                             HuggingFace cache
  .env                                  HF_HOME, PYTHONPATH (auto-sourced)

LFS policy: non-.ply LFS assets are pulled; .ply files > 10 MB are empty placeholders.

Activate & run pipeline example:

  source ${VENV}/bin/activate
  source ${WORKSPACE}/.env
  cd ${KRUPPA_DIR}
  python code/hyworld/scripts/run_xoff_pipeline.py --xoff -10 --dry-run

EOF
