#!/bin/bash
# Incremental F128 check. --extended also connects the two-round endpoints.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=$(realpath ../verity/circuits/base)
proof=Proofs/Constructions/FlockTyped/LincheckProgram
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
lake build +constructions.FlockTyped.LincheckResult +verity.circuits.Traversal \
  +security.Proofs.Structured +security.Proofs.Rendezvous
(cd "$base" && lake build +Base.Field)
# This proof imports only experimental modules. Compile it without loading Mathlib.
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean"
mkdir -p "$work/$(dirname "$proof")"
(cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
  -o "$work/$proof.olean" "$proof.lean")
./audit.sh constructions.FlockTyped.{Arithmetic,LincheckProgram,LincheckCircuitLaw,LincheckRound,LincheckRounds,LincheckResult} \
  "${proof//\//.}"
lean -j1 -s 262144 -DwarningAsError=true --run evidence/Constructions/FlockTyped/Run.lean "$@"
