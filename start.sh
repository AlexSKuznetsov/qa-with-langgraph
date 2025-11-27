#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/.env}"

if [[ -f "$ENV_FILE" ]]; then
  echo "Loading environment from $ENV_FILE"
  set -a
  # shellcheck source=/dev/null
  source "$ENV_FILE"
  set +a
else
  echo "Env file '$ENV_FILE' not found. Continuing without loading additional env."
fi

# Ensure LangSmith OTEL is on so LangChain/LangGraph emit spans for Logfire
export LANGSMITH_OTEL_ENABLED=${LANGSMITH_OTEL_ENABLED:-true}
export LANGSMITH_TRACING=${LANGSMITH_TRACING:-true}

# Determine app command: prefer provided args, then APP_CMD env, then default CLI invocation.
if [[ $# -gt 0 ]]; then
  CMD=("$@")
elif [[ -n "${APP_CMD:-}" ]]; then
  # shellcheck disable=SC2206
  CMD=(${APP_CMD})
else
  CMD=(uv run assistant --model qwen3:4b --max-tokens 10000)
fi

echo "Starting app: ${CMD[*]}"
exec "${CMD[@]}"
