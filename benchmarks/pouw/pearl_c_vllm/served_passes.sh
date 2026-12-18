#!/usr/bin/env bash
# served_passes.py verify on a node, from the run tree's root, in the harness's environment (benchmarks/harness/env.sh):
#   research run --on MACHINE --source . --project verity --mem-gb 64 -- \
#     env CHECK_SLOTS=/workspace/research/locks/gpu/slots python3 tools/check/slot.py --by LANE -- \
#     env VERITY_BENCH_VENV=/workspace/jobs/venv312 PASSES=<the serve run's passes directory> \
#     bash benchmarks/pouw/pearl_c_vllm/served_passes.sh verify [--fast]
# The run's one verdict over every pass it retained, on the CPU: verify.json and the core answer, answer.json, in out/.
set -euo pipefail
. benchmarks/harness/env.sh
OUT=${RESEARCH_RUN_DIR:?run this under research run}/out
mkdir -p "$OUT"
MODE=${1:?verify}; shift
case "$MODE" in
  verify)
    "$VENV/bin/python" benchmarks/pouw/pearl_c_vllm/served_passes.py verify --passes "${PASSES:?set PASSES to the serve run passes directory}" \
      --out "$OUT/verify.json" "$@" ;;
  *) echo "served_passes.sh: verify, not $MODE" >&2; exit 2 ;;
esac
