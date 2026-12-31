#!/usr/bin/env bash
# Build the serving program, audit its proofs and compare it with the recorded vLLM runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build --wfail serving serving-ops serving-scale
LEAN_PATH=$PWD/.lake/build/lib/lean ./audit.sh evidence.serving.{Close,Decode,Serve,Fast,Stops,Ops}
python3 evidence/serving/check.py
