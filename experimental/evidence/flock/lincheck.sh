#!/bin/bash
# Incremental F128 checks. --plain continues through both openings and verifier replay.
set -euo pipefail
case "$*" in
  ""|--proofs-only|--extended|--front|--opening|--queries|--hash|--plain|--full) ;;
  *) echo "Usage: $0 [--proofs-only|--extended|--front|--opening|--queries|--hash|--plain|--full]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
base=$(realpath ../verity/circuits/base)
proofs=(Proofs/Constructions/MerkleExchange Proofs/Constructions/Sha512 Proofs/Constructions/Hm96 Proofs/Constructions/FlockTyped/{TurnsLaw,HonestRun,Network,LincheckProgram,FrontProjection,ZeroDelivery,SwitchDelivery,FieldDelivery,OpeningDelivery,Replay})
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
lake build +constructions.FlockTyped.{ZerocheckResult,RingSwitchChecked} \
  +constructions.FlockTyped.{Compile,Authentication,Read,Conversation,FieldMessages,OpeningProgram,EncodingProgram,Example.Toy} +constructions.FlockTyped.LincheckChecked +verity.circuits.Traversal \
  +constructions.Common.{Commit,MerkleExchange,Hm96} +verity.runtime.Circuit +security.Proofs.Structured +security.Proofs.Rendezvous
(cd "$base" && lake build +Base.Hash | tail -1)
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean"
for proof in "${proofs[@]}"; do
  mkdir -p "$work/$(dirname "$proof")"
  (cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
    -o "$work/$proof.olean" "$proof.lean")
done
./audit.sh verity.runtime.Circuit constructions.Common.{Merkle,Commit,Oracle,Consistency,MerkleQueries,MerkleLookup,MerkleCorrect,MerkleExchange,MerkleProgram,Word64,Hm96,Sha512} constructions.FlockTyped.{Values,OpeningPaths,Opening,OpeningProver,Session,OpeningVerifier,OpeningProgram,EncodingProgram} \
  constructions.FlockTyped.{Arithmetic,FieldMessages,LincheckProgram,LincheckCircuitLaw,LincheckRound,LincheckRounds,LincheckResult} \
  constructions.FlockTyped.{LincheckProduct,LincheckSession,LincheckMatrix,LincheckWitness,LincheckSkip,LincheckChecked} \
  constructions.FlockTyped.{ZerocheckProgram,ZerocheckVerifier,PlainVerifier,PlainFront,PlainSession,IOP,Compile,Authentication,Read} \
  constructions.FlockTyped.{ZerocheckSession,ZerocheckRounds,ZerocheckRows,ZerocheckChecked,ZerocheckResult,RingSwitchProgram,RingSwitchChecked} \
  "${proofs[@]//\//.}"
if [[ "${1:-}" == --proofs-only ]]; then exit 0; fi
commitments=$(realpath ../verity/commitments/lean)
flock=$(realpath ../verity/protocols/proof/flock/verifier)
(cd "$flock" && lake build +Flock.Merkle:dynlib +Flock.Piop:dynlib | tail -1)
ref=$(realpath ..)
native_package=$PWD
. evidence/native.sh
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean:$commitments/.lake/build/lib/lean:$flock/.lake/build/lib/lean"
(
  cd ../security
  for file in WordPacking RowHash Parameters Example/Draws Example/Run; do
    compile "Proofs/Constructions/FlockTyped/$file" -Dbackward.proofsInPublic=true
  done
)
compile evidence/Constructions/FlockTyped/Hash
compile evidence/Constructions/FlockTyped/Run -s 262144
link_run evidence.Constructions.FlockTyped.Run
"$work/run" "$@"
