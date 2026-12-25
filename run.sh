#!/usr/bin/env bash
# Serve ironbcc/Seb-9B-v2 locally (System One / Jev/clef-flash-compatible).
# Weights: https://huggingface.co/ironbcc/Seb-9B-v2
#
# Package management is uvx-only: no virtualenv is created and nothing is
# installed with pip/uv pip. Each run invokes this project through
# `uvx --with-editable .`, which builds an isolated, cached tool environment
# from its pyproject.toml and loads the current src/ tree on every run.
# (--from . caches a built wheel and can keep stale code after edits.)
# Weights are downloaded on first use into models/seb-9b-v2.
#
#   ./run.sh
#   PORT=8000 ./run.sh
#   SEB_DEVICE=cpu ./run.sh
#   SEB_DTYPE=float16 ./run.sh
#   TORCH_BACKEND=cpu ./run.sh    # force a CPU torch wheel (smaller download)
#   ./run.sh --smoke
#   ./run.sh --debug   # log requests, rendered prompts, answers and latency
#   CUDA_VISIBLE_DEVICES=1 ./run.sh   # choose another GPU
#
# Request example:
#   curl -s http://127.0.0.1:8000/v1/decisions \
#     -H 'Content-Type: application/json' \
#     -d '{"model":"seb-9b-v2","state":"Checkout is failing for every customer.","questions":{"urgent":{"type":"noul","instructions":"Is this urgent?"}}}'

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SEB_MODEL_DIR:-$ROOT/models/seb-9b-v2}"
MODEL_ID="${SEB_MODEL_ID:-ironbcc/Seb-9B-v2}"
MODEL_REVISION="${SEB_MODEL_REVISION:-5dfc2c261a8f7ff4c9e8e3998a38214e5d6cf1b6}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SEB_DEVICE="${SEB_DEVICE:-auto}"
SEB_DTYPE="${SEB_DTYPE:-auto}"
SEB_MAX_LENGTH="${SEB_MAX_LENGTH:-32768}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
DEBUG="${DEBUG:-0}"
ARGS=()
NEEDS_MODEL=1

for arg in "$@"; do
  case "$arg" in
    --smoke|--debug) ARGS+=("$arg") ;;
    --download-model) ARGS+=("$arg"); NEEDS_MODEL=0 ;;
    --version) ARGS+=("$arg"); NEEDS_MODEL=0 ;;
    -h|--help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

cd "$ROOT"

if ! command -v uvx >/dev/null 2>&1; then
  echo "uvx not found; installing uv to ~/.local/bin" >&2
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
if ! command -v uvx >/dev/null 2>&1; then
  echo "uvx is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

# On Linux the default PyPI torch wheel is CUDA-enabled. Force the CPU wheel
# only when CPU was requested or no NVIDIA device is visible. Mac/other hosts
# choose their normal default unless TORCH_BACKEND is set explicitly.
HAS_NVIDIA=0
if [[ -e /dev/nvidia0 ]] \
   || { command -v nvidia-smi >/dev/null 2>&1 && [[ -n "$(nvidia-smi -L 2>/dev/null)" ]]; }; then
  HAS_NVIDIA=1
fi

if [[ "$SEB_DEVICE" != "cpu" && "$SEB_DEVICE" != mps* && "$HAS_NVIDIA" == 1 ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

TORCH_BACKEND="${TORCH_BACKEND:-}"
if [[ -z "$TORCH_BACKEND" ]]; then
  if [[ "$SEB_DEVICE" == "cpu" ]] \
     || { [[ "$SEB_DEVICE" == "auto" ]] && [[ "$(uname -s)" == "Linux" ]] && [[ "$HAS_NVIDIA" == 0 ]]; }; then
    TORCH_BACKEND=cpu
  fi
fi

UVX_ARGS=(--python "$PYTHON_VERSION" --with-editable "$ROOT")
if [[ -n "$TORCH_BACKEND" ]]; then
  UVX_ARGS+=(--torch-backend "$TORCH_BACKEND")
fi

export SEB_MODEL_DIR="$MODEL_DIR"
export SEB_MODEL_ID="$MODEL_ID"
export SEB_MODEL_REVISION="$MODEL_REVISION"
export SEB_DEVICE
export SEB_DTYPE
export SEB_HOST="$HOST"
export SEB_PORT="$PORT"
export SEB_MAX_LENGTH
if [[ "$DEBUG" == "1" ]]; then
  export SEB_DEBUG=1
fi

# Explicitly materialise the pinned snapshot before loading the model. The
# server also resolves it lazily when started directly.
if [[ "$NEEDS_MODEL" == 1 && "${SEB_SKIP_MODEL_DOWNLOAD:-0}" != "1" ]]; then
  uvx "${UVX_ARGS[@]}" seb-9b-v2 --download-model
fi

exec uvx "${UVX_ARGS[@]}" seb-9b-v2 "${ARGS[@]}"
