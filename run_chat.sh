#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/frontend"
export GUARD_API_URL="${GUARD_API_URL:-http://127.0.0.1:8000}"
if [ ! -x node_modules/.bin/next ]; then
  pnpm install
fi
exec node_modules/.bin/next dev -p "${CHAT_PORT:-3000}"
