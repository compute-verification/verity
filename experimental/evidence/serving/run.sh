#!/usr/bin/env bash
# Build the runners, audit their proofs and check the invariants. `run.sh all` replays every recorded run too.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build --wfail Serving serving serving-ops serving-model serving-supplied program-values
LEAN_PATH=$PWD/.lake/build/lib/lean ./audit.sh Serving.{Gates,Decode,Speed,Stops,Ops,Arith,Arrays}
python3 -B evidence/serving/check.py
if [ "${1-}" = all ]; then (ulimit -s unlimited; exec .lake/build/bin/serving-ops) && python3 -B evidence/serving/check.py all; fi
