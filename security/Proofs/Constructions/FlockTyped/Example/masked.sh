#!/usr/bin/env bash
# Run the seven-gate statement through the library's `maskedSession` and `maskedFlock` (`Example.runMasked 25 1536`),
# with the prover's modules compiled; exit non-zero unless the prover answers and `maskedFlock` accepts. It takes hours.
set -euo pipefail
source "$(dirname "$0")/native.sh"
evaluate <<'LEAN'
import Proofs.Constructions.FlockTyped.Example.Masked
#eval do
  match ← Constructions.FlockTyped.Example.runMasked 25 1536 with
  | none => throw (IO.userError "the masked prover stopped at these coins")
  | some accepted =>
    IO.println s!"maskedFlock accepts: {accepted}"
    unless accepted do throw (IO.userError "maskedFlock refused the honest session")
LEAN
