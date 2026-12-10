#!/usr/bin/env bash
# The stand-in's Match (`verity-vllm call-match`): capture on one GPU, check in shards on CPU, merge the shards.
#   PY=INTERPRETER run.sh capture CAP PROMPT DECODE [ARM]
#   PY=INTERPRETER run.sh check CAP OUT I/K [JOBS]
#   PY=INTERPRETER run.sh merge OUT SHARD_OUT...
# Under VERITY_DSA_TOPK=canonical-ext without VERITY_DSA_TOPK_EXT, capture builds the canonical selectors into CAP/topk-ext.
set -euo pipefail
PY=${PY:-python3}
tree=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
cli=("$PY" -m verity_vllm.pipeline.cli call-match)
case "${1:-}" in
  capture)
    cap=$2
    mkdir -p "$cap"
    "$PY" "$tree/benchmarks/dsa_topk/dsa_topk.py" site "$cap/site" > /dev/null
    if [ "${VERITY_DSA_TOPK:-}" = canonical-ext ] && [ -z "${VERITY_DSA_TOPK_EXT:-}" ]; then
      export VERITY_DSA_TOPK_EXT=$cap/topk-ext
      "$PY" "$tree/benchmarks/dsa_topk/build_ext.py" --out "$VERITY_DSA_TOPK_EXT"
    fi
    "${cli[@]}" capture --out "$cap" --plugin-site "$cap/site" --prompt "$3" --decode "$4" --arm "${5:-served}" ;;
  check)
    "${cli[@]}" check --capture "$2" --out "$3" --shard "$4" --jobs "${5:-1}" ;;
  merge)
    out=$2
    shift 2
    "${cli[@]}" merge --out "$out" "$@" ;;
  *)
    echo "usage: run.sh capture CAP PROMPT DECODE [ARM] | check CAP OUT I/K [JOBS] | merge OUT SHARD_OUT..." >&2
    exit 2 ;;
esac
