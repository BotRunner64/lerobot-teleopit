#!/usr/bin/env bash
set -euo pipefail

exec uv run --extra dataset --extra train --extra groot teleopit-train "$@"
