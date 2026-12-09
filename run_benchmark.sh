#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="${VENV:-$HOME/.global_pyenv}"
PY="$VENV/bin/python"
[[ -x "$PY" ]] || { echo "Python venv not found at $VENV" >&2; exit 1; }

set -a
. ./.env
set +a

export LD_LIBRARY_PATH="$(find "$VENV/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd:):${LD_LIBRARY_PATH:-}"
export QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
export EMBEDDING_DEVICE="cpu"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if curl -fsS --max-time 1 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "WARNING: the firewall server is running on :8000. It holds VRAM; stop it before the full run." >&2
fi

exec "$PY" -u -m scripts.benchmark_paper "$@"
