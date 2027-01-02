#!/bin/bash
# Refuse duplicates between the construction libraries, second names for a concept and names in prose that point at
# nothing, then build and audit those named, or every one.
#   constructions/check.sh [Name...]
set -euo pipefail
cd "$(dirname "$0")/.."
bash check.sh --quick
[ $# -gt 0 ] || set -- $(ls constructions/*.lean | xargs -n1 basename | sed 's/\.lean$//')
# Flock calls the deployed verifier, so it builds from the package that requires both. Its prover's evaluated checks
# (`*Check.lean`) are evidence/flock/verifier.sh's, which runs them compiled.
beside=()
for name in "$@"; do [ "$name" = Flock ] || beside+=("$name"); done
[ ${#beside[@]} = 0 ] || lake build "${beside[@]}"
if [ ${#beside[@]} -lt $# ]; then
  modules=$(find constructions/Flock constructions/Flock.lean -name '*.lean' ! -name '*Check.lean' | sort | sed 's|/|.|g; s|\.lean$||')
  (cd ../security/Proofs && lake build $(sed 's/^/+/' <<< "$modules"))
  LEAN_PATH=$(cd ../security/Proofs && lake env sh -c 'echo "$LEAN_PATH"') ./audit.sh $modules
fi
for name in ${beside[@]+"${beside[@]}"}; do
  grep -qE "^(private )?(theorem|lemma) " "constructions/$name"/*.lean || { echo "$name: no theorem yet"; continue; }
  LEAN_PATH=.lake/build/lib/lean ./audit.sh "constructions.$name" \
    $(find "constructions/$name" -name '*.lean' | sort | sed 's|/|.|g; s|\.lean$||')
done

if [[ " $* " == *" FlockTyped "* ]]; then
  LEAN_PATH=.lake/build/lib/lean ./audit.sh --forbid-imports constructions.FlockTyped \
    constructions.FlockTyped.Phase constructions.FlockTyped.Turns constructions.Common.Chain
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
