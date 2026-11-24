#!/usr/bin/env bash
# Download the official C-Fast-FoundationStereo ONNX model from Hugging Face
# (nvidia/c-fast-foundationstereo, NVIDIA Open Model Agreement).
#
# usage: download.sh [--dynhw] [--accept-license]
#   (default)         onnx/c_fast_foundationstereo_bp2_dynbatch_480x736.onnx (fixed 480x736)
#   --dynhw           also download the dynamic H/W variant
#   --accept-license  skip the interactive license confirmation
# Files are saved to <this directory>/onnx/.
set -euo pipefail

REPO="nvidia/c-fast-foundationstereo"
REVISION="c71bfc0e017e140d41453d7da632cd5dd6208171"  # pinned for reproducibility
LICENSE_URL="https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/"
FILES=("onnx/c_fast_foundationstereo_bp2_dynbatch_480x736.onnx")

accept=0
for arg in "$@"; do
  case "$arg" in
    --dynhw) FILES+=("onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx") ;;
    --accept-license) accept=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 1 ;;
  esac
done

echo "Model  : https://huggingface.co/${REPO} (revision ${REVISION:0:8})"
echo "License: NVIDIA Open Model Agreement"
echo "         ${LICENSE_URL}"
if [[ $accept -ne 1 ]]; then
  read -r -p "Do you accept the license terms? [y/N] " answer
  if [[ ! "$answer" =~ ^[Yy]$ ]]; then
    echo "Aborted." >&2
    exit 1
  fi
fi

out_dir="$(cd "$(dirname "$0")" && pwd)/onnx"
mkdir -p "$out_dir"
for f in "${FILES[@]}"; do
  dst="${out_dir}/$(basename "$f")"
  echo "Downloading $(basename "$f") ..."
  curl -fL -C - --retry 3 -o "$dst" \
    "https://huggingface.co/${REPO}/resolve/${REVISION}/${f}"
done
echo "Done: ${out_dir}"
