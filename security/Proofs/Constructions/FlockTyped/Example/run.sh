#!/usr/bin/env bash
# Run the typed prover and both verifiers without loading the security proof tree.
set -euo pipefail
cd "$(dirname "$0")/../../../../../experimental"
exec bash evidence/flock/lincheck.sh --full
