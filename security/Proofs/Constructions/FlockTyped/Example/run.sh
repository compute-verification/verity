#!/usr/bin/env bash
# Run the seven-gate statement through the library's `session` and `flock` (`Example.run 22 1536`), with the prover's
# modules compiled; exit non-zero unless `flock` accepts.
set -euo pipefail
cd "$(dirname "$0")/../../.."
lake build Proofs.Constructions.FlockTyped.Example.Run constructions.FlockTyped.Example.Toy:dynlib \
  constructions.FlockTyped.Session:dynlib Flock.Piop:dynlib Flock.Merkle:dynlib | tail -1
verity=$(realpath ../../verity) experimental=$(realpath ../../experimental)/.lake/build/lib
native=(-Dinterpreter.prefer_native=true)
load() { native+=("--load-dynlib=$1"); }
load "$verity/circuits/base/.lake/build/lib/libcore__base_Base.so"
load "$verity/commitments/lean/.lake/build/lib/libcore__commitments_Commitments.so"
# Each library after the ones it imports.
for m in Bytes Hash Hm96 Merkle Schedule Transcript Proof Piop; do
  load "$verity/protocols/proof/flock/verifier/.lake/build/lib/lean/flock__verifier_Flock_$m.so"
done
for l in ExperimentalDefinitions ExperimentalClaims Common; do load "$experimental/libverity__experimental_$l.so"; done
for m in Memo Values TableRounds Lincheck Zerocheck Link RingSwitch Front OpeningSchedule \
    OpeningPaths Opening OpeningProver Extractor \
    Session Hidden Statement Example_Toy; do
  load "$experimental/lean/verity__experimental_constructions_FlockTyped_$m.so"
done
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cat > "$work/Run.lean" <<'LEAN'
import Proofs.Constructions.FlockTyped.Example.Run
#eval do
  let accepted ← Constructions.FlockTyped.Example.run 22 1536
  IO.println s!"flock accepts: {accepted}"
  unless accepted do throw (IO.userError "flock refused the honest session")
LEAN
lake env lean "${native[@]}" "$work/Run.lean"
