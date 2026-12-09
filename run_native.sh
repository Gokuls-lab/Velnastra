#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="${VENV:-$HOME/.global_pyenv}"
PY="$VENV/bin/python"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

if [[ "${1:-}" == "--stop" ]]; then
  say "Stopping Velnastra"
  pkill -f "python -u -m src.main" 2>/dev/null || true
  sleep 1
  if docker ps --format '{{.Names}}' | grep -qx qdrant; then
    say "Stopping Qdrant"
    docker compose stop qdrant
  fi
  exit 0
fi

[[ -x "$PY" ]] || die "Python venv not found at $VENV. Set VENV=/path/to/venv."
[[ -f .env ]] || die ".env missing. Run ./setup_native.sh first."
[[ -f models/Qwen3.5-9B.Q4_K_M.gguf ]] || die "GGUF model missing in models/."
[[ -f datasets/_ALL_MALICIOUS_PROMPTS_MASTER.csv ]] || die "Datasets missing. Run ./setup_native.sh first."

set -a
. ./.env
set +a

export LD_LIBRARY_PATH="$(find "$VENV/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd:):${LD_LIBRARY_PATH:-}"
export QDRANT_URL="http://127.0.0.1:6333"
export EMBEDDING_DEVICE="cpu"
export INGESTION_DEVICE="cuda"
export FIREWALL_MODE="server"
export HF_HUB_OFFLINE="1"
export HF_DATASETS_OFFLINE="1"

command -v docker >/dev/null 2>&1 || die "Docker is required for Qdrant."
if ! systemctl is-active --quiet docker; then
  say "Starting Docker"
  sudo systemctl start docker
fi
if ! docker ps --format '{{.Names}}' | grep -qx qdrant; then
  say "Starting Qdrant"
  docker compose up -d qdrant
fi

say "Checking GPU and llama.cpp"
"$PY" - <<'PY' || exit 1
import sys
try:
    import torch, llama_cpp
except Exception as exc:
    print("Import failed:", exc)
    sys.exit(1)
if not torch.cuda.is_available():
    print("CUDA is not available to torch.")
    sys.exit(1)
if not llama_cpp.llama_supports_gpu_offload():
    print("llama-cpp-python is not GPU-enabled. Run ./setup_native.sh.")
    sys.exit(1)
print("GPU ready:", torch.cuda.get_device_name(0))
PY

say "Starting Velnastra on http://localhost:8000/"
exec "$PY" -u -m src.main
