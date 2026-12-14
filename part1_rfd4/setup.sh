#!/usr/bin/env bash
# Part 1 environment setup: clone RFD4-Proteina and build a uv venv for it.
#
# GPU mode (default) installs torch +cuXXX from the PyTorch index, suited for
# an RTX 4090 (default cu126; use --cuda-version cu128/cu130 for newer drivers,
# or cpu for smoke tests). CPU mode installs the plain CPU wheel.
#
# Usage:
#   bash part1_rfd4/setup.sh --device gpu|cpu [--clone-only] [--force]
set -euo pipefail

DEVICE="gpu"
REPO_URL="https://github.com/RosettaCommons/RFD4-Proteina.git"
REPO_DIR="vendor/RFD4-Proteina"
VENV="envs/part1"
PYTHON_VERSION="3.12"
CUDA_VERSION="cu126"
TORCH_VERSION="2.11.0"
CLONE_ONLY=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2;;
    --repo-url) REPO_URL="$2"; shift 2;;
    --repo-dir) REPO_DIR="$2"; shift 2;;
    --venv) VENV="$2"; shift 2;;
    --python) PYTHON_VERSION="$2"; shift 2;;
    --cuda-version) CUDA_VERSION="$2"; shift 2;;
    --torch-version) TORCH_VERSION="$2"; shift 2;;
    --clone-only) CLONE_ONLY=1; shift;;
    --force) FORCE=1; shift;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

command -v uv >/dev/null 2>&1 || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 1; }

if [[ ! -d "$REPO_DIR/.git" || $FORCE -eq 1 ]]; then
  echo "==> Cloning $REPO_URL -> $REPO_DIR"
  git clone --depth 1 "$REPO_URL" "$REPO_DIR"
else
  echo "==> Repo already present at $REPO_DIR"
fi

if [[ $CLONE_ONLY -eq 1 ]]; then
  echo "==> part1 clone-only done"
  exit 0
fi

if [[ ! -x "$VENV/bin/python" || $FORCE -eq 1 ]]; then
  echo "==> Creating uv venv $VENV (python $PYTHON_VERSION)"
  uv venv "$VENV" --python "$PYTHON_VERSION"
fi
PY="$VENV/bin/python"

if [[ "$DEVICE" == "gpu" ]]; then
  echo "==> Installing torch ${TORCH_VERSION}+${CUDA_VERSION} (GPU, RTX 4090-class)"
  uv pip install --python "$PY" "torch==${TORCH_VERSION}+${CUDA_VERSION}" \
    --index "https://download.pytorch.org/whl/${CUDA_VERSION}"
else
  echo "==> Installing CPU torch ${TORCH_VERSION} (CPU smoke test)"
  uv pip install --python "$PY" "torch==${TORCH_VERSION}"
fi

echo "==> Installing RFD4-Proteina (editable) and its dependencies into $VENV"
uv pip install --python "$PY" -e "$REPO_DIR"

echo "==> part1 (RFD4-Proteina) setup complete: $VENV"
echo "    Entry points: $VENV/bin/rfd4-generate, $VENV/bin/rfd4-evaluate"
echo "    Model checkpoint: pass hf_ckpt_path (settings part1_rfd4.hf_ckpt_path, default"
echo "    nvidia/RFD4-Proteina); it is downloaded from the Hugging Face Hub on first use."
