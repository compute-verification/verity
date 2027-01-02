#!/bin/bash
# Refuse duplicates between the construction libraries, second names for a concept and names in prose that point at
# nothing, then build and audit those named, or every one.
#   constructions/check.sh [Name...]
set -euo pipefail
cd "$(dirname "$0")/.."
bash check.sh --quick
shopt -s globstar nullglob
if (( $# == 0 )); then
  roots=(constructions/*.lean)
  roots=("${roots[@]##*/}")
  set -- "${roots[@]%.lean}"
fi

# Only the earlier Flock verifier needs the deployed modules from the proof package.
standalone=()
for name in "$@"; do [[ $name == Flock ]] || standalone+=("$name"); done
(( ${#standalone[@]} == 0 )) || lake build "${standalone[@]}"
for name in "$@"; do
  files=("constructions/$name.lean" "constructions/$name"/**/*.lean)
  modules=("${files[@]%.lean}")
  modules=("${modules[@]//\//.}")
  if [[ $name == Flock ]]; then
    (cd ../security/Proofs && lake build "${modules[@]/#/+}")
    path=$(cd ../security/Proofs && lake env printenv LEAN_PATH)
  else
    path=.lake/build/lib/lean
    grep -qE "^(private )?(theorem|lemma) " "${files[@]}" || { echo "$name: no theorem yet"; continue; }
  fi
  LEAN_PATH="$path" ./audit.sh "${modules[@]}"
done

if [[ " $* " == *" FlockTyped "* ]]; then
  LEAN_PATH=.lake/build/lib/lean ./audit.sh --forbid-imports constructions.FlockTyped \
    constructions.FlockTyped.{Phase,Turns,Conversation,MaskedConversation,OpeningPhase,Channel,BitChannel} \
    constructions.Common.Chain
fi

if [[ " $* " == *" ForcedReads "* && " $* " == *" PearlPlus "* ]]; then
  lake build ConstructionExamples
  examples=(constructions/examples/*.lean)
  modules=("${examples[@]%.lean}")
  export LEAN_PATH=.lake/build/lib/lean
  ./audit.sh "${modules[@]//\//.}"
  ./audit.sh --forbid-imports constructions.examples.ReadAndMultiply \
    verity.protocols.Dataflow constructions.ForcedReads.Protocol constructions.PearlPlus.Protocol \
    security.Definitions.Task security.Definitions.Transfer
  ./audit.sh --forbid-imports constructions.ForcedReads.Complete \
    constructions.ForcedReads.Device constructions.ForcedReads.Synchronous
  ./audit.sh --forbid-imports constructions.examples.Accounting constructions.ForcedReads.Frontier
  for example in "${examples[@]}"; do
    lake env lean -DwarningAsError=true "$example"
  done
fi
