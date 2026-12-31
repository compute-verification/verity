#!/bin/bash
# Incremental F128 checks. --plain continues through both openings and verifier replay.
set -euo pipefail
case "$*" in
  ""|--proofs-only|--extended|--front|--plain) ;;
  *) echo "Usage: $0 [--proofs-only|--extended|--front|--plain]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
base=$(realpath ../verity/circuits/base)
proof=Proofs/Constructions/FlockTyped/LincheckProgram
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
lake build +constructions.FlockTyped.{ZerocheckResult,RingSwitchChecked} \
  +constructions.FlockTyped.PlainSession +constructions.FlockTyped.LincheckChecked +verity.circuits.Traversal \
  +constructions.Common.Commit +verity.runtime.Circuit +security.Proofs.Structured +security.Proofs.Rendezvous
# This proof imports only experimental modules. Compile it without loading Mathlib.
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean"
mkdir -p "$work/$(dirname "$proof")"
(cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
  -o "$work/$proof.olean" "$proof.lean")
./audit.sh verity.runtime.Circuit constructions.Common.{Merkle,Commit} constructions.FlockTyped.{Values,OpeningPaths,Opening,OpeningProver,Session} \
  constructions.FlockTyped.{Arithmetic,LincheckProgram,LincheckCircuitLaw,LincheckRound,LincheckRounds,LincheckResult} \
  constructions.FlockTyped.{LincheckProduct,LincheckSession,LincheckMatrix,LincheckWitness,LincheckSkip,LincheckChecked} \
  constructions.FlockTyped.{ZerocheckProgram,ZerocheckVerifier,PlainVerifier,PlainFront,PlainSession} \
  constructions.FlockTyped.{ZerocheckSession,ZerocheckRounds,ZerocheckRows,ZerocheckChecked,ZerocheckResult,RingSwitchProgram,RingSwitchChecked} \
  "${proof//\//.}"
if [[ "${1:-}" == --proofs-only ]]; then exit 0; fi
commitments=$(realpath ../verity/commitments/lean)
flock=$(realpath ../verity/protocols/proof/flock/verifier)
(cd "$flock" && lake build +Flock.Merkle:dynlib | tail -1)
ref=$(realpath ..)
native_package=$PWD
. evidence/native.sh
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean:$commitments/.lake/build/lib/lean:$flock/.lake/build/lib/lean"
(
  cd ../security
  for file in WordPacking RowHash Example/Draws; do
    compile "Proofs/Constructions/FlockTyped/$file" -Dbackward.proofsInPublic=true
  done
)
compile evidence/Constructions/FlockTyped/Run -s 262144
link_run evidence.Constructions.FlockTyped.Run
"$work/run" "$@"
