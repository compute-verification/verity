#!/bin/bash
# Incremental F128 check. --front chains all three exchanges through the opening claim.
set -euo pipefail
case "$*" in
  ""|--proofs-only|--extended|--front) ;;
  *) echo "Usage: $0 [--proofs-only|--extended|--front]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
base=$(realpath ../verity/circuits/base)
proof=Proofs/Constructions/FlockTyped/LincheckProgram
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
lake build +constructions.FlockTyped.{ZerocheckResult,RingSwitchChecked} \
  +constructions.FlockTyped.PlainSession +constructions.FlockTyped.LincheckChecked +verity.circuits.Traversal \
  +security.Proofs.Structured +security.Proofs.Rendezvous
# This proof imports only experimental modules. Compile it without loading Mathlib.
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean"
mkdir -p "$work/$(dirname "$proof")"
(cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
  -o "$work/$proof.olean" "$proof.lean")
./audit.sh constructions.FlockTyped.{Arithmetic,LincheckProgram,LincheckCircuitLaw,LincheckRound,LincheckRounds,LincheckResult} \
  constructions.FlockTyped.{LincheckProduct,LincheckSession,LincheckMatrix,LincheckWitness,LincheckSkip,LincheckChecked} \
  constructions.FlockTyped.{ZerocheckProgram,ZerocheckVerifier,PlainVerifier,PlainFront,PlainSession} \
  constructions.FlockTyped.{ZerocheckSession,ZerocheckRounds,ZerocheckRows,ZerocheckChecked,ZerocheckResult,RingSwitchProgram,RingSwitchChecked} \
  "${proof//\//.}"
if [[ "${1:-}" == --proofs-only ]]; then exit 0; fi
(cd "$base" && lake build +Base.Field:dynlib)
ref=$(realpath ..)
native_package=$PWD
. evidence/native.sh
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean"
(cd ../security && compile Proofs/Constructions/FlockTyped/WordPacking -Dbackward.proofsInPublic=true)
compile evidence/Constructions/FlockTyped/Run -s 262144
link_run evidence.Constructions.FlockTyped.Run
"$work/run" "$@"
