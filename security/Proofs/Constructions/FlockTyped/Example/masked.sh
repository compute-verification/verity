#!/usr/bin/env bash
# The 2^25-bit example uses the same native runner as the smaller regression.
set -euo pipefail
cd "$(dirname "$0")/../../../../../experimental"
exec bash evidence/flock/lincheck.sh --masked-large
