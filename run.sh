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
#   SEB_ROCM_BACKEND=rocm10.1 ./run.sh  # override the ROCm torch backend
#   ./run.sh --smoke
#   ./run.sh --debug   # log requests, rendered prompts, answers and latency
#   CUDA_VISIBLE_DEVICES=1 ./run.sh   # choose another NVIDIA GPU
#   HIP_VISIBLE_DEVICES=1 ./run.sh    # choose another AMD GPU
#
# Request example:
#   curl -s http://192.168.1.191:9000/v1/decisions \
#     -H 'Content-Type: application/json' \
#     -d '{"model":"seb-9b-v2","state":"Checkout is failing for every customer.","questions":{"urgent":{"type":"noul","instructions":"Is this urgent?"}}}'

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MODEL_DIR="${SEB_MODEL_DIR:-$ROOT/models/seb-9b-v2}"
MODEL_ID="${SEB_MODEL_ID:-ironbcc/Seb-9B-v2}"
MODEL_REVISION="${SEB_MODEL_REVISION:-5dfc2c261a8f7ff4c9e8e3998a38214e5d6cf1b6}"
HOST="${HOST:-192.168.1.191}"
PORT="${PORT:-9000}"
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
# only when CPU was requested or no GPU device is visible. AMD GPUs (e.g.
# Strix Halo, gfx1151) need a ROCm wheel; select one when /dev/kfd is present.
# Mac/other hosts choose their normal default unless TORCH_BACKEND is set.
HAS_NVIDIA=0
if [[ -e /dev/nvidia0 ]] \
   || { command -v nvidia-smi >/dev/null 2>&1 && [[ -n "$(nvidia-smi -L 2>/dev/null)" ]]; }; then
  HAS_NVIDIA=1
fi

HAS_AMD=0
if [[ "$(uname -s)" == "Linux" ]] \
   && { [[ -e /dev/kfd ]] || { command -v rocm-smi >/dev/null 2>&1 && [[ -n "$(rocm-smi --showproductname 2>/dev/null)" ]]; }; }; then
  HAS_AMD=1
fi

if [[ "$SEB_DEVICE" != "cpu" && "$SEB_DEVICE" != mps* ]]; then
  if [[ "$HAS_NVIDIA" == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  elif [[ "$HAS_AMD" == 1 ]]; then
    export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
  fi
fi

detect_rocm_version() {
  local f ver
  for f in /opt/rocm/.info/version /opt/rocm/core-*/.info/version; do
    if [[ -r "$f" ]]; then
      ver="$(head -n 1 "$f" 2>/dev/null | tr -d '[:space:]')"
      if [[ -n "$ver" ]]; then
        printf '%s\n' "$ver"
        return 0
      fi
    fi
  done
  return 1
}

rocm_backend_for_version() {
  local ver="${1:-}" maj rest min score candidate cand restcand cand_maj cand_min cand_score
  [[ -n "$ver" ]] || return 1
  maj="${ver%%.*}"
  rest="${ver#*.}"
  min="${rest%%.*}"
  [[ "$maj" =~ ^[0-9]+$ && "$min" =~ ^[0-9]+$ ]] || return 1
  score=$((10#$maj * 100 + 10#$min))
  # Newest known PyTorch ROCm release not newer than the host ROCm stack.
  for candidate in rocm10.1 rocm10.0 rocm7.2 rocm7.1 rocm7.0 rocm6.4; do
    cand="${candidate#rocm}"
    cand_maj="${cand%%.*}"
    cand_min="${cand#*.}"
    cand_score=$((10#$cand_maj * 100 + 10#$cand_min))
    if (( cand_score <= score )); then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

TORCH_BACKEND="${TORCH_BACKEND:-}"
if [[ -z "$TORCH_BACKEND" ]]; then
  if [[ "$SEB_DEVICE" == "cpu" ]]; then
    TORCH_BACKEND=cpu
  elif [[ "$SEB_DEVICE" != mps* ]] && [[ "$(uname -s)" == "Linux" ]]; then
    if [[ "$HAS_NVIDIA" == 1 ]]; then
      :
    elif [[ "$HAS_AMD" == 1 ]]; then
      DETECTED_ROCM_VERSION="$(detect_rocm_version 2>/dev/null || true)"
      DETECTED_ROCM_BACKEND="$(rocm_backend_for_version "$DETECTED_ROCM_VERSION" 2>/dev/null || true)"
      if [[ -n "${SEB_ROCM_BACKEND:-}" ]]; then
        TORCH_BACKEND="$SEB_ROCM_BACKEND"
      elif [[ -n "$DETECTED_ROCM_BACKEND" ]]; then
        TORCH_BACKEND="$DETECTED_ROCM_BACKEND"
      else
        TORCH_BACKEND=rocm7.1
        echo "warning: could not map host ROCm version '${DETECTED_ROCM_VERSION:-unknown}' to a torch backend; defaulting to $TORCH_BACKEND (set SEB_ROCM_BACKEND to override)" >&2
      fi
      echo "AMD GPU detected; using ROCm backend $TORCH_BACKEND (host ROCm ${DETECTED_ROCM_VERSION:-unknown}; override with TORCH_BACKEND or SEB_ROCM_BACKEND)" >&2
    elif [[ "$SEB_DEVICE" == "auto" ]]; then
      TORCH_BACKEND=cpu
    fi
  fi
fi

UVX_ARGS=(--python "$PYTHON_VERSION" --with-editable "$ROOT")

# The torch/torchvision pins in pyproject.toml target the verified CUDA path and
# may be newer than published ROCm wheels. Override just those two packages
# when a ROCm backend is selected.
ROCM_OVERRIDE_FILE=""
if [[ "$TORCH_BACKEND" == rocm* ]]; then
  ROCM_TORCH_DEFAULT=""
  ROCM_TV_DEFAULT=""
  ROCM_UV_SELECTS_BACKEND=1
  case "$TORCH_BACKEND" in
    # uv 0.11 only knows --torch-backend up to rocm7.1; newer indexes are
    # selected with --index plus the torch/torchvision overrides below.
    rocm10.1) ROCM_TORCH_DEFAULT=2.16.0; ROCM_TV_DEFAULT=0.29.2; ROCM_UV_SELECTS_BACKEND=0 ;;
    rocm10.0) ROCM_TORCH_DEFAULT=2.15.0; ROCM_TV_DEFAULT=0.29.2; ROCM_UV_SELECTS_BACKEND=0 ;;
    rocm7.2) ROCM_TORCH_DEFAULT=2.14.1; ROCM_TV_DEFAULT=0.29.1; ROCM_UV_SELECTS_BACKEND=0 ;;
    rocm7.1) ROCM_TORCH_DEFAULT=2.13.0; ROCM_TV_DEFAULT=0.28.0 ;;
    rocm7.0) ROCM_TORCH_DEFAULT=2.10.0; ROCM_TV_DEFAULT=0.25.0 ;;
    rocm6.4) ROCM_TORCH_DEFAULT=2.9.1; ROCM_TV_DEFAULT=0.24.1 ;;
  esac
  if [[ "$ROCM_UV_SELECTS_BACKEND" == 1 ]]; then
    UVX_ARGS+=(--torch-backend "$TORCH_BACKEND")
  fi
  # --torch-backend only routes torch/torchvision/torchaudio to the ROCm index;
  # make that index visible so deps like triton-rocm resolve from it, not PyPI.
  UVX_ARGS+=(--index "https://download.pytorch.org/whl/$TORCH_BACKEND")
  ROCM_TORCH_VERSION="${SEB_ROCM_TORCH_VERSION:-$ROCM_TORCH_DEFAULT}"
  ROCM_TV_VERSION="${SEB_ROCM_TORCHVISION_VERSION:-$ROCM_TV_DEFAULT}"
  if [[ -n "$ROCM_TORCH_VERSION" && -n "$ROCM_TV_VERSION" ]]; then
    ROCM_OVERRIDE_FILE="$(mktemp "${TMPDIR:-/tmp}/seb-9b-v2-rocm-override.XXXXXX")"
    printf 'torch==%s\ntorchvision==%s\n' \
      "$ROCM_TORCH_VERSION" "$ROCM_TV_VERSION" > "$ROCM_OVERRIDE_FILE"
    UVX_ARGS+=(--overrides "$ROCM_OVERRIDE_FILE")
    echo "ROCm torch override: torch==$ROCM_TORCH_VERSION torchvision==$ROCM_TV_VERSION" >&2
  else
    echo "warning: no default torch pin for $TORCH_BACKEND; set SEB_ROCM_TORCH_VERSION and SEB_ROCM_TORCHVISION_VERSION if resolution fails" >&2
  fi
elif [[ -n "$TORCH_BACKEND" ]]; then
  UVX_ARGS+=(--torch-backend "$TORCH_BACKEND")
fi

cleanup() {
  if [[ -n "${ROCM_OVERRIDE_FILE:-}" ]]; then
    rm -f "$ROCM_OVERRIDE_FILE"
  fi
}
trap cleanup EXIT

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

uvx "${UVX_ARGS[@]}" seb-9b-v2 "${ARGS[@]}"
