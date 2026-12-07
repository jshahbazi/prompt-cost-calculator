#!/usr/bin/env bash
# Copy the prompt_cost package into the worker bundle.
#
# The Worker has no filesystem access, so the package is vendored as plain
# Python modules under src/. Re-run this after changing prompt_cost/.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf src/prompt_cost
cp -R ../prompt_cost src/prompt_cost
find src/prompt_cost -name '__pycache__' -type d -prune -exec rm -rf {} +

echo "synced prompt_cost -> webapp/src/prompt_cost"
