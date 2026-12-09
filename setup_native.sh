#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="${VENV:-$HOME/.global_pyenv}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
LIBDIR="$VENV/lib/python3.12/site-packages/llama_cpp/lib"
FIXED_LIB="$ROOT/models/libggml-cpu-fixed.so"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

set_env() {
  local key="$1" value="$2"
  if grep -q "^${key}=" .env 2>/dev/null; then
    sed -i "s|^${key}=.*|${key}=${value}|" .env
  else
    printf '%s=%s\n' "$key" "$value" >> .env
  fi
}

[[ -x "$PY" ]] || die "Python venv not found at $VENV. Set VENV=/path/to/venv."
command -v nvidia-smi >/dev/null 2>&1 || die "NVIDIA driver/nvidia-smi missing."
nvidia-smi >/dev/null 2>&1 || die "NVIDIA GPU is not accessible. Fix the driver/GPU power state first."

"$PY" - <<'PY' || die "The venv is missing required packages (torch, datasets, sentence-transformers, qdrant-client)."
import importlib, sys
for name in ("torch", "datasets", "sentence_transformers", "qdrant_client", "transformers"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        print(f"{name}: {exc}")
        sys.exit(1)
PY

mkdir -p models data datasets hf_cache qdrant_storage

MODEL="models/Qwen3.5-9B.Q4_K_M.gguf"
if [[ ! -f "$MODEL" ]]; then
  if [[ -n "${MODEL_SRC:-}" && -f "${MODEL_SRC:-}" ]]; then
    say "Moving model from $MODEL_SRC"
    mv "$MODEL_SRC" "$MODEL"
  elif [[ -f "$HOME/Downloads/Qwen3.5-9B.Q4_K_M.gguf" ]]; then
    say "Moving model from ~/Downloads"
    mv "$HOME/Downloads/Qwen3.5-9B.Q4_K_M.gguf" "$MODEL"
  else
    die "Model missing. Place Qwen3.5-9B.Q4_K_M.gguf in $ROOT/models, or run: MODEL_SRC=/path/to/file ./setup_native.sh"
  fi
fi

EXPECTED_SIZE=5780090592
ACTUAL_SIZE="$(stat -c %s "$MODEL")"
[[ "$ACTUAL_SIZE" == "$EXPECTED_SIZE" ]] \
  || die "Model size mismatch ($ACTUAL_SIZE != $EXPECTED_SIZE). The transfer is incomplete or corrupt."

if [[ ! -f .env ]]; then
  say "Creating .env from .env.example"
  cp .env.example .env
fi

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
[[ -n "$VRAM_MB" ]] || VRAM_MB=0
if (( VRAM_MB < 5000 )); then
  GPU_LAYERS=12
elif (( VRAM_MB < 7000 )); then
  GPU_LAYERS=24
elif (( VRAM_MB < 10000 )); then
  GPU_LAYERS=30
else
  GPU_LAYERS=-1
fi
say "GPU has ${VRAM_MB} MiB VRAM; setting LLM_GPU_LAYERS=${GPU_LAYERS}"
set_env LLM_GPU_LAYERS "$GPU_LAYERS"
grep -q '^LLM_CONTEXT_SIZE=' .env || printf 'LLM_CONTEXT_SIZE=8192\n' >> .env
grep -q '^MAX_PENDING_EVALUATIONS=' .env || printf 'MAX_PENDING_EVALUATIONS=3\n' >> .env
grep -q '^ENABLE_DATASET_UPDATES=' .env || printf 'ENABLE_DATASET_UPDATES=false\n' >> .env

export LD_LIBRARY_PATH="$(find "$VENV/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd:):${LD_LIBRARY_PATH:-}"

if [[ ! -f "$LIBDIR/libggml-cuda.so" ]]; then
  say "llama-cpp-python is not GPU-enabled; looking for the prebuilt CUDA wheel"
  WHEEL=""
  for candidate in \
    "$ROOT/models/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl" \
    "/tmp/lcpp/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl"; do
    if [[ -f "$candidate" ]]; then WHEEL="$candidate"; break; fi
  done
  if [[ -z "$WHEEL" ]]; then
    die "CUDA wheel not found. Download it once:
  curl -fL -o models/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl \\
    https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl
then rerun ./setup_native.sh"
  fi
  say "Installing $(basename "$WHEEL")"
  "$PIP" install --force-reinstall --no-deps "$WHEEL"
fi

if command -v objdump >/dev/null 2>&1 && [[ -f "$LIBDIR/libggml-cpu.so" ]]; then
  if (( $(objdump -d "$LIBDIR/libggml-cpu.so" 2>/dev/null | grep -c '%zmm') > 0 )); then
    if [[ -f "$FIXED_LIB" ]]; then
      say "Replacing AVX-512 CPU backend with the compatible build"
      for name in libggml-cpu.so libggml-cpu.so.1 libggml-cpu.so.1.0.0; do
        cp "$FIXED_LIB" "$LIBDIR/$name"
      done
    else
      die "The CUDA wheel requires AVX-512, which this CPU lacks, and models/libggml-cpu-fixed.so is missing."
    fi
  fi
fi

"$PY" -c "import llama_cpp, sys; sys.exit(0 if llama_cpp.llama_supports_gpu_offload() else 1)" >/dev/null 2>&1 \
  || die "llama-cpp-python could not enable GPU offload. Check the CUDA wheel and the CPU backend."

command -v docker >/dev/null 2>&1 || die "Docker is required for Qdrant."
if ! systemctl is-active --quiet docker; then
  say "Starting Docker"
  sudo systemctl enable --now docker
fi
say "Starting Qdrant"
docker compose up -d qdrant

set -a
. ./.env
set +a
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0

say "Preparing the embedding model and datasets (downloads on first run)"
"$PY" -u -m scripts.prepare_assets

say "Setup complete"
printf 'Start the server: ./run_native.sh\n'
