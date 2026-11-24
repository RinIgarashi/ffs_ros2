#!/usr/bin/env bash
# Build a TensorRT engine (FP16) from a Fast-FoundationStereo ONNX model with trtexec.
#
# usage: build_engine.sh <model.onnx> [--height H --width W] [--output FILE] [-- extra trtexec args]
#   --height/--width  input resolution (multiples of 32). Optional when the ONNX file name
#                     ends with _<H>x<W>.onnx (e.g. ..._480x736.onnx); required for dynhw models.
#   --output          engine file (default: <this directory>/engines/<onnx name>_<H>x<W>_fp16.engine)
# The engine depends on the GPU and the TensorRT version: build it on the machine that runs it.
set -euo pipefail

usage() { sed -n '2,8p' "$0"; }
[[ $# -ge 1 ]] || { usage; exit 1; }
[[ "$1" == "-h" || "$1" == "--help" ]] && { usage; exit 0; }

onnx="$1"; shift
height=""; width=""; output=""; extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --height) height="$2"; shift 2 ;;
    --width) width="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) echo "unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -f "$onnx" ]] || { echo "ONNX not found: $onnx" >&2; exit 1; }
name="$(basename "$onnx" .onnx)"
if [[ -z "$height" || -z "$width" ]]; then
  if [[ "$name" =~ _([0-9]+)x([0-9]+)$ ]]; then
    height="${height:-${BASH_REMATCH[1]}}"
    width="${width:-${BASH_REMATCH[2]}}"
  else
    echo "Cannot infer the resolution from the file name: pass --height and --width" >&2
    exit 1
  fi
fi
if (( height % 32 != 0 || width % 32 != 0 )); then
  echo "height and width must be multiples of 32 (got ${height}x${width})" >&2
  exit 1
fi

out_default_dir="$(cd "$(dirname "$0")" && pwd)/engines"
if [[ -z "$output" ]]; then
  name="${name%_${height}x${width}}"
  output="${out_default_dir}/${name}_${height}x${width}_fp16.engine"
fi
mkdir -p "$(dirname "$output")"

TRTEXEC="${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}"
[[ -x "$TRTEXEC" ]] || { echo "trtexec not found (install libnvinfer-bin or set TRTEXEC=...)" >&2; exit 1; }

# Batch (and H/W for dynhw models) are dynamic in the official ONNX: pin them to one shape.
shape="left_image:1x3x${height}x${width},right_image:1x3x${height}x${width}"
echo "Building ${output}"
echo "  from ${onnx} (${height}x${width}, FP16). This can take several minutes..."
"$TRTEXEC" --onnx="$onnx" --saveEngine="$output" --fp16 \
  --minShapes="$shape" --optShapes="$shape" --maxShapes="$shape" \
  --skipInference "${extra[@]}"
echo "Done: ${output}"
