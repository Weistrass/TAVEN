#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/launch.py" "$@"

# One 8-GPU machine per method:
# bash benchmarks/pope_ci/run_8gpu.sh --method taven --validate
# bash benchmarks/pope_ci/run_8gpu.sh --method greedy
# bash benchmarks/pope_ci/run_8gpu.sh --method vcd
# bash benchmarks/pope_ci/run_8gpu.sh --method agla
# bash benchmarks/pope_ci/run_8gpu.sh --method vaf
# bash benchmarks/pope_ci/run_8gpu.sh --method memvr
# bash benchmarks/pope_ci/run_8gpu.sh --method ott
# Two 8-GPU machines on the same method add --num-nodes 2 and use --node-rank 0/1.
# Absolute SVE (full evaluation; --validate additionally checks the active branch):
# bash benchmarks/pope_ci/run_8gpu.sh --method taven --sve-logit-mode absolute \
#   --output /share/m2v_intern/huangwenwang03/benchmarks/pope_ci_llava15_abs --validate
# After completion: /home/huangwenwang/envs/taven/bin/python benchmarks/pope_ci/compare_sve.py --io-workers 32
