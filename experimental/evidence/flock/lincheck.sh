#!/bin/bash
# Incremental F128 checks. --plain continues through both openings and verifier replay.
set -euo pipefail
case "$*" in
  ""|--proofs-only|--extended|--front|--interpolation|--lanes|--opening|--queries|--receivers|--hash|--plain|--full|--channel|--inner|--columns|--pad-paths|--masked|--masked-circuit|--masked-large) ;;
  *) echo "Usage: $0 [--proofs-only|--extended|--front|--interpolation|--lanes|--opening|--queries|--receivers|--hash|--plain|--full|--channel|--inner|--columns|--pad-paths|--masked|--masked-circuit|--masked-large]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
masked=false
if [[ "${1:-}" == --masked* || "${1:-}" == --pad-paths ]]; then masked=true; fi
base=$(realpath ../verity/circuits/base)
proofs=(Proofs/Constructions/MerkleExchange Proofs/Constructions/Sha512 Proofs/Constructions/Hm96 Proofs/Constructions/FlockTyped/{Turns,Network,LincheckProgram,FrontProjection,ZeroDelivery,SwitchDelivery,FieldDelivery,OpeningDelivery,Replay})
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
programs=evidence/Constructions/FlockTyped/Programs
build_program_checks() {
  mkdir -p "$work/$(dirname "$programs")"
  lean -j1 -DwarningAsError=true -o "$work/$programs.olean" "$programs.lean"
}
if [[ "${1:-}" == --receivers ]]; then
  testFile="$PWD/evidence/Constructions/FlockTyped/Receivers.lean"
  cd ../security/Proofs
  # Lake reads the file for its imports. Lean takes the path again after --run.
  lake lean "$testFile" -- -j1 -DwarningAsError=true --run "$testFile"
  # The bit strategies, readers and whole-message verifiers stand on their own.
  for target in SessionChecks ReplyFormats RequestFrames Release BitCompleteness Verifier RawTape WireReplay; do
    lake env bash ../../experimental/audit.sh --forbid-imports "Proofs.Constructions.FlockTyped.$target" \
      constructions.FlockTyped.Phase constructions.FlockTyped.Turns constructions.Common.Chain
  done
  # Verifier replay and honest transmission are independent of extraction.
  lake env bash ../../experimental/audit.sh --forbid-imports Proofs.Constructions.FlockTyped.RawTape \
    Proofs.Constructions.FlockTyped.{BitHonest,BitSound,RecordedKnowledge,TapeSecurity,MaskedTapeSecurity}
  lake env bash ../../experimental/audit.sh --forbid-imports Proofs.Constructions.FlockTyped.BitHonest \
    Proofs.Constructions.FlockTyped.{BitSound,RecordedKnowledge,TapeSecurity,MaskedTapeSecurity}
  exit 0
fi
if [[ "${1:-}" == --channel ]]; then
  lake build +constructions.FlockTyped.{Request,Channel,Framing,OpeningAddress,ReplyChecks,MaskedConversation} \
    +verity.protocols.proof.Challenges +verity.circuits.{Serialization,Traversal}
  export LEAN_PATH="$work:$PWD/.lake/build/lib/lean"
  build_program_checks
  lean -j1 -DwarningAsError=true --run evidence/Constructions/FlockTyped/Channel.lean
  exit 0
fi
if [[ "${1:-}" == --inner ]]; then
  lake build +constructions.FlockTyped.MaskedIOP
  ref=$(realpath ..)
  native_package=$PWD
  . evidence/native.sh
  export LEAN_PATH="$work:$PWD/.lake/build/lib/lean"
  compile evidence/Constructions/FlockTyped/Inner
  link_run evidence.Constructions.FlockTyped.Inner
  "$work/run"
  exit 0
fi
if [[ "${1:-}" == --columns ]]; then
  lake build +constructions.FlockTyped.{MaskedCompile,InnerProgram,MaskedSession} +verity.circuits.Traversal
  (cd "$base" && lake build +Base.Field | tail -1)
  export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean"
  build_program_checks
  draws=Proofs/Constructions/FlockTyped/Example/Draws
  arithmetic=evidence/Constructions/FlockTyped/Arithmetic
  mkdir -p "$work/$(dirname "$draws")" "$work/$(dirname "$arithmetic")"
  (cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true -o "$work/$draws.olean" "$draws.lean")
  lean -j1 -DwarningAsError=true -o "$work/$arithmetic.olean" "$arithmetic.lean"
  lean -j1 -DwarningAsError=true --run evidence/Constructions/FlockTyped/Columns.lean
  exit 0
fi
if $masked; then
  lake build +constructions.Common.{Hm96,MerkleCorrect} +verity.runtime.Circuit +constructions.FlockTyped.{Digests,RingSwitchTables,Frame}
  lake build +constructions.FlockTyped.{MaskedIOP,Polynomial,Example.Toy} +verity.circuits.Traversal
else
  lake build +constructions.FlockTyped.{ZerocheckResult,RingSwitchChecked,LinkProgram,Conversation,FrameSizes} \
    +constructions.FlockTyped.{Compile,MaskedIOP,Polynomial,Authentication,Read,Replies,Digests,FieldMessages,OpeningProgram,EncodingProgram,Example.Toy} +constructions.FlockTyped.LincheckChecked +verity.circuits.Traversal \
    +constructions.Common.{Commit,MerkleExchange,Hm96} +verity.runtime.Circuit +security.Proofs.Structured +security.Proofs.Rendezvous
  (cd "$base" && lake build +Base.Hash | tail -1)
  export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean"
  for proof in "${proofs[@]}"; do
    mkdir -p "$work/$(dirname "$proof")"
    (cd ../security && lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true \
      -o "$work/$proof.olean" "$proof.lean")
  done
  ./audit.sh --forbid-imports Proofs.Constructions.FlockTyped.Network \
    constructions.FlockTyped.{Phase,Conversation,MaskedConversation,Channel} constructions.Common.Chain
  # Recovering entries uses the opening schedule, caps and challenges alone.
  ./audit.sh --forbid-imports constructions.FlockTyped.Extractor \
    constructions.FlockTyped.{Front,Link,Session,Conversation,MaskedConversation,Phase,Request,IOP}
  ./audit.sh verity.runtime.Circuit constructions.Common.{Merkle,Commit,Oracle,Consistency,MerkleQueries,MerkleLookup,MerkleCorrect,MerkleExchange,MerkleProgram,Word64,Hm96,Sha512} constructions.FlockTyped.{Values,OpeningPaths,Opening,OpeningProver,Session,OpeningVerifier,OpeningProgram,EncodingProgram} \
    constructions.FlockTyped.{Arithmetic,FieldMessages,LincheckProgram,LincheckCircuitLaw,LincheckRound,Multilinear,Subspace,LinkProgram,LincheckRounds,LincheckResult} \
    constructions.FlockTyped.{LincheckProduct,LincheckSession,LincheckMatrix,LincheckWitness,LincheckFold,LincheckSkip,LincheckChecked} \
    constructions.FlockTyped.{ZerocheckProgram,ZerocheckVerifier,PlainVerifier,PlainFront,PlainSession,IOP,Compile,MaskedCompile,MaskedIOP,BatchProgram,Inner,InnerProgram,Polynomial,Authentication,Read} \
    constructions.FlockTyped.{ZerocheckSession,ZerocheckRounds,ZerocheckRows,ZerocheckChecked,ZerocheckResult,RingSwitchProgram,RingSwitchChecked} \
    "${proofs[@]//\//.}"
  if [[ "${1:-}" == --proofs-only ]]; then exit 0; fi
fi
commitments=$(realpath ../verity/commitments/lean)
flock=$(realpath ../verity/protocols/proof/flock/verifier)
lake build +security.Proofs.Endpoint.Framing +constructions.FlockTyped.{Request,FrameSizes,PlainSession,MaskedFormats,RingSwitchTables}
(cd "$flock" && lake build +Flock.Merkle:dynlib +Flock.Piop:dynlib +Flock.Zk:dynlib | tail -1)
files=(WordPacking RowHash Parameters MessageCodecs MaskedParameters OpeningFormat PrefixRead Framing SessionChecks
  Verifier Example/Draws Example/Run)
if $masked; then files+=(Example/MaskedRun); fi
ref=$(realpath ..)
native_package=$PWD
. evidence/native.sh
export LEAN_PATH="$work:$PWD/.lake/build/lib/lean:$base/.lake/build/lib/lean:$commitments/.lake/build/lib/lean:$flock/.lake/build/lib/lean"
(
  cd ../security
  compile Proofs/Constructions/Hm96Parameters
  for file in "${files[@]}"; do
    compile "Proofs/Constructions/FlockTyped/$file" -Dbackward.proofsInPublic=true
  done
)
# Keep the runnable examples independent of the reference conversation.
example=Run
if $masked; then example=MaskedRun; fi
./audit.sh --forbid-imports "Proofs.Constructions.FlockTyped.Example.$example" \
  constructions.FlockTyped.{Phase,Turns,Channel,Conversation,MaskedConversation} constructions.Common.Chain
compile "$programs"
if $masked; then
  ./audit.sh constructions.Common.Oracle constructions.FlockTyped.{IOP,Compile,MaskedCompile,MaskedIOP,BatchProgram,Inner,InnerProgram,Polynomial} \
    Proofs.Constructions.FlockTyped.{MaskedParameters,Example.MaskedRun}
  compile evidence/Constructions/FlockTyped/Hash
  if [[ "$1" == --pad-paths ]]; then
    compile evidence/Constructions/FlockTyped/PadPaths
    link_run evidence.Constructions.FlockTyped.PadPaths
    "$work/run"
    exit 0
  fi
  compile evidence/Constructions/FlockTyped/Masked
  link_run evidence.Constructions.FlockTyped.Masked
  "$work/run" "$@"
  exit 0
fi
compile evidence/Constructions/FlockTyped/Arithmetic
compile evidence/Constructions/FlockTyped/Hash
compile evidence/Constructions/FlockTyped/Run -s 262144
link_run evidence.Constructions.FlockTyped.Run
"$work/run" "$@"
