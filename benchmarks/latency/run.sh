#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
LATENCY_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LATENCY_ASSET_ROOT=/share/m2v_intern/huangwenwang03/benchmarks/llava15_latency
test -d /share/m2v_intern
exec "${LATENCY_CONTROLLER_PYTHON:-$HOME/miniconda3/bin/python}" \
    "$LATENCY_SCRIPT_DIR/benchmark.py" \
    --output "$LATENCY_ASSET_ROOT/a800_native_100x3" \
    --asset-root "$LATENCY_ASSET_ROOT" \
    --model /share/m2v_intern/huangwenwang03/models/llava-v1.5-7b \
    --images /share/m2v_intern/huangwenwang03/datasets/val2014/val2014 \
    "$@"
