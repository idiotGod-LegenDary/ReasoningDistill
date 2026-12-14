#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 3 ]]; then
  printf 'Usage: %s {tokenskip|tokenskip_train|tuft} {cpu|gpu} COMMAND [ARG ...]\n' "$0" >&2
  exit 64
fi
rd_env="$1"; rd_mode="$2"; shift 2
case "$rd_env" in tokenskip|tokenskip_train|tuft) ;; *) printf 'Unknown project environment\n' >&2; exit 64;; esac
case "$rd_mode" in cpu|gpu) ;; *) printf 'Unknown device mode\n' >&2; exit 64;; esac
rd_root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
rd_python="$rd_root/envs/$rd_env/bin/python"
if [[ ! -x "$rd_python" ]]; then
  printf 'Missing isolated environment: %s\n' "$rd_python" >&2
  exit 78
fi
umask 077
export VIRTUAL_ENV="$rd_root/envs/$rd_env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT PIP_BUILD_CONSTRAINT UV_CONSTRAINT UV_BUILD_CONSTRAINT
export PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=true PIP_CONFIG_FILE=/dev/null
export HF_HOME="$rd_root/cache/$rd_env/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$rd_root/cache/$rd_env/torch"
export XDG_CACHE_HOME="$rd_root/cache/$rd_env/xdg"
export PIP_CACHE_DIR="$rd_root/cache/$rd_env/pip"
export UV_CACHE_DIR="$rd_root/cache/$rd_env/uv"
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
export TRITON_CACHE_DIR="$rd_root/cache/$rd_env/triton"
export TMPDIR="$rd_root/tmp/$rd_env"
export TUFT_HOME="$rd_root/runtime/tuft" TUFT_VENV="$rd_root/envs/tuft"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false MAX_JOBS=2
export REASONINGDISTILL_ROOT="$rd_root"
export REASONINGDISTILL_OUTPUT_DIR="$rd_root/outputs/$rd_env"
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$XDG_CACHE_HOME" \
  "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR" \
  "$rd_root/outputs/$rd_env" "$rd_root/logs/$rd_env" "$rd_root/runtime"
cd "$rd_root"
if [[ "$rd_mode" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  export CUDA_VISIBLE_DEVICES=0
  exec 9>"$rd_root/runtime/gpu.lock"
  if ! flock -n 9; then
    printf 'Another ReasoningDistill GPU job holds the project lock.\n' >&2
    exit 75
  fi
  "$rd_python" "$rd_root/scripts/gpu_preflight.py"
fi
exec "$@"
