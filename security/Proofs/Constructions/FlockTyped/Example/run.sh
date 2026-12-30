#!/usr/bin/env bash
# Run the seven-gate statement through the library's `session` and `flock` (`Example.run 22 1536`), with the prover's
# modules compiled; exit non-zero unless `flock` accepts.
set -euo pipefail
source "$(dirname "$0")/native.sh"
evaluate <<'LEAN'
import Proofs.Constructions.FlockTyped.Example.Run
#eval do
  let accepted ← Constructions.FlockTyped.Example.run 22 1536
  IO.println s!"flock accepts: {accepted}"
  unless accepted do throw (IO.userError "flock refused the honest session")
LEAN
