#!/bin/bash
# Incremental F128 check. --extended adds two-round endpoints and the entire phase.
set -euo pipefail
case "$*" in
  ""|--proofs-only|--extended) ;;
  *) echo "Usage: $0 [--proofs-only|--extended]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
base=$(realpath ../verity/circuits/base)
proof=Proofs/Constructions/FlockTyped/LincheckProgram
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
lake build +constructions.FlockTyped.LincheckChecked +verity.circuits.Traversal \
  +security.Proofs.Structured +security.Proofs.Rendezvous
# This proof imports only experimental modules. Compile it without loading Mathlib.
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean"
mkdir -p "$work/$(dirname "$proof")"
(cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
  -o "$work/$proof.olean" "$proof.lean")
./audit.sh constructions.FlockTyped.{Arithmetic,LincheckProgram,LincheckCircuitLaw,LincheckRound,LincheckRounds,LincheckResult} \
  constructions.FlockTyped.{LincheckProduct,LincheckSession,LincheckMatrix,LincheckWitness,LincheckSkip,LincheckChecked} \
  "${proof//\//.}"
if [[ "${1:-}" == --proofs-only ]]; then exit 0; fi
(cd "$base" && lake build +Base.Field)
export LEAN_PATH="$LEAN_PATH:$base/.lake/build/lib/lean"
lean -j1 -s 262144 -DwarningAsError=true --run evidence/Constructions/FlockTyped/Run.lean "$@"
