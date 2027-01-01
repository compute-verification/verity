#!/usr/bin/env bash
# Build the serving program, audit its proofs and compare it with the recorded vLLM runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build --wfail Serving serving serving-ops serving-model serving-supplied program-values
LEAN_PATH=$PWD/.lake/build/lib/lean ./audit.sh Serving.{Gates,Decode,Speed,Stops,Ops,Arith,Arrays}
(ulimit -s unlimited; exec .lake/build/bin/serving-ops) & ops=$!
python3 -B evidence/serving/check.py || { wait $ops; exit 1; }
wait $ops
