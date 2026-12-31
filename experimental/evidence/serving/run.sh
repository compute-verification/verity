#!/usr/bin/env bash
# Build the serving program, audit its proofs and compare it with the recorded vLLM runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build --wfail serving serving-ops
LEAN_PATH=$PWD/.lake/build/lib/lean ./audit.sh evidence.serving.{Gates,Decode,Speed,Stops,Close,Ops}
python3 -B evidence/serving/check.py
