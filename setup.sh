#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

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

say "Checking prerequisites"
[[ "$(uname -s)" == "Linux" ]] || die "This project requires Linux with an NVIDIA GPU."
command -v docker >/dev/null 2>&1 || die "Docker is not installed."
docker compose version >/dev/null 2>&1 || die "Docker Compose plugin is not installed."
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found. Install the NVIDIA driver first."
nvidia-smi >/dev/null 2>&1 || die "NVIDIA GPU is not accessible. Fix the driver/GPU power state first."

if ! systemctl is-active --quiet docker; then
  say "Starting Docker"
  sudo systemctl enable --now docker
fi

if ! docker info >/dev/null 2>&1; then
  if sudo docker info >/dev/null 2>&1; then
    die "Your user cannot access Docker. Run: sudo usermod -aG docker \$USER  (then log out and back in)."
  fi
  die "Docker daemon is not running."
fi

if ! command -v nvidia-ctk >/dev/null 2>&1; then
  say "Installing NVIDIA Container Toolkit"
  sudo apt-get update
  sudo apt-get install -y curl gnupg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
fi

if ! grep -q '"nvidia"' /etc/docker/daemon.json 2>/dev/null; then
  say "Configuring the Docker NVIDIA runtime"
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi

say "Creating local directories"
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
    die "Model missing. Place Qwen3.5-9B.Q4_K_M.gguf in $ROOT/models, or run: MODEL_SRC=/path/to/file ./setup.sh"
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
if (( VRAM_MB < 8000 )); then
  GPU_LAYERS=10
else
  GPU_LAYERS=-1
fi
say "GPU has ${VRAM_MB} MiB VRAM; setting LLM_GPU_LAYERS=${GPU_LAYERS}"
set_env LLM_GPU_LAYERS "$GPU_LAYERS"
grep -q '^LLM_CONTEXT_SIZE=' .env || printf 'LLM_CONTEXT_SIZE=8192\n' >> .env
grep -q '^MAX_PENDING_EVALUATIONS=' .env || printf 'MAX_PENDING_EVALUATIONS=3\n' >> .env

say "Building the Docker image (first build can take 10-30+ minutes)"
docker build -t prompt-firewall:gpu -f Dockerfile .

say "Verifying the GPU is visible inside Docker"
docker run --rm --gpus all --entrypoint nvidia-smi prompt-firewall:gpu >/dev/null \
  || die "GPU is not visible inside Docker."

say "Preparing the embedding model and datasets (downloads on first run)"
docker compose run --rm --no-deps firewall python -m scripts.prepare_assets

say "Setup complete"
printf 'Start the server: ./run.sh\n'
