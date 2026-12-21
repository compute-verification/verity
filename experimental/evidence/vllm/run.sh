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
(cd "$ref/verity/circuits/base"; for m in Base/{Canon,JsonParse,Sizes}; do compile "$m"; done)
(cd "$ref/verity/circuits/lean"; for m in Circuits/{Steps,Descriptor}; do compile "$m"; done)
(cd "$ref/verity/commitments/lean"; compile Commitments/Hm96)
for m in Circuit Protocol Parties SPOT Bytes Words Opening Constructions/{Rows,Subset,Flock/Row}; do compile "$m"; done
(cd evidence && compile Drive)
(cd evidence/vllm; compile Run)
link_run
export PYTHONPATH="$ref:$ref/library/circuits:$ref/adapters/vllm:$ref/tests/adapters/vllm"
python -B evidence/vllm/epoch.py "$work/run"
