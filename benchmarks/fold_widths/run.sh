#!/usr/bin/env bash
# The fold of the stand-in's prompt-300 capture (run.py): captured here on one GPU through call-match's runner unless
# CAPTURE=DIR names one; GUARD=DIGEST holds the body digest to the code before a change's.
#   bash benchmarks/fold_widths/run.sh [CAPTURE=DIR] [GUARD=DIGEST]
for kv in "$@"; do case $kv in *=*) export "$kv" ;; esac; done
set -euo pipefail
O=${OUT:-${RESEARCH_RUN_DIR:?}/out}; mkdir -p "$O"
PY=${PY:-python3}
tree=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH=$tree/adapters/vllm:$tree/adapters/torch:$tree/library/datasets:$tree:$tree/tools/config:$tree/benchmarks/harness:${PYTHONPATH:-}
if [ -z "${CAPTURE:-}" ]; then
  CAPTURE=$(mktemp -d)
  VERITY_DSA_TOPK=${VERITY_DSA_TOPK:-canonical-ext} PY=$PY bash "$tree/adapters/vllm/tools/call_match/run.sh" capture "$CAPTURE" 300 2 served \
    > "$O/capture.log" 2>&1
fi
"$PY" "$tree/benchmarks/fold_widths/run.py" --capture "$CAPTURE" --out "$O" ${GUARD:+--guard "$GUARD"}
