#!/usr/bin/env bash
set -euo pipefail

tests_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
log_dir="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p -- "$log_dir"
chmod go-w -- "$log_dir"
if python3 -I -B -m unittest discover -s "$tests_dir" -v; then
    printf '1\n' > "$log_dir/reward.txt"
else
    printf '0\n' > "$log_dir/reward.txt"
fi
