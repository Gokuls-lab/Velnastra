#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

case "${1:-}" in
  --stop)
    say "Stopping services"
    docker compose down
    exit 0
    ;;
  --logs)
    docker compose logs -f firewall
    exit 0
    ;;
  --status)
    docker compose ps
    exit 0
    ;;
  "" ) ;;
  * )
    die "Usage: ./run.sh [--stop|--logs|--status]"
    ;;
esac

[[ "$(uname -s)" == "Linux" ]] || die "This project requires Linux with an NVIDIA GPU."
command -v docker >/dev/null 2>&1 || die "Docker is not installed. Run ./setup.sh first."
command -v curl >/dev/null 2>&1 || die "curl is not installed."

if ! systemctl is-active --quiet docker; then
  say "Starting Docker"
  sudo systemctl start docker
fi

docker info >/dev/null 2>&1 || die "Cannot access Docker. Run ./setup.sh or fix Docker permissions."

docker image inspect prompt-firewall:gpu >/dev/null 2>&1 \
  || die "Docker image missing. Run ./setup.sh first."
[[ -f models/Qwen3.5-9B.Q4_K_M.gguf ]] \
  || die "Model missing. Run ./setup.sh first."
nvidia-smi >/dev/null 2>&1 \
  || die "NVIDIA GPU is not accessible. Fix the driver/GPU power state first."

say "Starting services"
docker compose up -d

say "Waiting for the server (first start ingests vectors and warms models)"
ATTEMPTS=720
for i in $(seq 1 "$ATTEMPTS"); do
  if curl -fsS http://127.0.0.1:8000/health >/tmp/velnastra-health.json 2>/dev/null; then
    printf '\n'
    cat /tmp/velnastra-health.json
    printf '\n\n'
    say "Ready at http://localhost:8000/"
    printf 'Logs: ./run.sh --logs\n'
    printf 'Status: ./run.sh --status\n'
    printf 'Stop: ./run.sh --stop\n'
    rm -f /tmp/velnastra-health.json
    exit 0
  fi
  if (( i % 12 == 0 )); then
    printf '.'
  fi
  sleep 5
done

printf '\n'
docker compose logs --tail=80 firewall || true
rm -f /tmp/velnastra-health.json
die "Timed out waiting for the health endpoint. See logs above."
