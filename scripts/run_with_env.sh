#!/usr/bin/env bash
# Run any command with the project's .env auto-loaded into the
# environment.  Replaces:
#
#     export ANTHROPIC_API_KEY=... GEMINI_API_KEY=... SEED_API_KEY=...
#     ./venv-create/bin/python scripts/run_eval.py ...
#
# with the simpler:
#
#     ./scripts/run_with_env.sh ./venv-create/bin/python scripts/run_eval.py ...
#
# Idempotent: re-sourcing the .env on every invocation makes long-running
# nohup / tmux / rjob processes survive a key rotation without code changes.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT_DIR/.env"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "[run_with_env] missing $ENV_FILE — copy from the team-shared key list" >&2
    exit 2
fi

# `set -a` turns every assignment that follows into an export; the
# matching `set +a` reverts so the wrapper's own shell state stays clean.
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# Sanity: refuse to run if a required gateway key is missing/empty, since
# the actual failure mode (HTTP 401 deep inside an LLM call) is much
# harder to diagnose than failing fast here.
for var in ANTHROPIC_API_KEY GEMINI_API_KEY SEED_API_KEY; do
    if [[ -z "${!var:-}" ]]; then
        echo "[run_with_env] $var is empty in $ENV_FILE" >&2
        exit 3
    fi
done

exec "$@"
