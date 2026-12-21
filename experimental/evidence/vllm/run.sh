#!/usr/bin/env bash
# The simulated engine, circuit package and Lean dependencies come from the same checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:-..}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
export LEAN_PATH="$work"
(cd "$ref/verity/circuits/base"; for m in Base/{Field,Bytes,Hash}; do compile "$m" -Dlinter.deprecated=false; done)
(cd "$ref/verity/commitments/lean"; compile Commitments/Hm96)
for m in verity/Circuit/Basic verity/Circuit/Query verity/Circuit/Codec verity/Message/Basic verity/Semantics/Protocol verity/Semantics/Parties verity/Semantics/SPOT verity/Message/Bytes verity/Exchange/{Schedule,Runtime,Protocols} verity/Message/Words verity/Constructions/Opening verity/Constructions/{Rows,Subset,Flock/Row}; do compile "$m"; done
(cd evidence/vllm; compile Run)
link_run
export PYTHONPATH="$ref:$ref/library/circuits:$ref/adapters/vllm:$ref/tests/adapters/vllm"
python -B evidence/vllm/epoch.py "$work/run"
