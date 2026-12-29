#!/bin/bash
# Refuse duplicates between the construction libraries, second names for a concept and names in prose that point at
# nothing, then build and audit those named, or every one.
#   constructions/check.sh [Name...]
set -euo pipefail
cd "$(dirname "$0")/.."
python3 constructions/duplicates.py
python3 constructions/vocabulary.py
python3 constructions/names.py
[ $# -gt 0 ] || set -- $(ls constructions/*.lean | xargs -n1 basename | sed 's/\.lean$//')
lake build "$@"
for name in "$@"; do
  grep -qE "^(private )?(theorem|lemma) " "constructions/$name"/*.lean || { echo "$name: no theorem yet"; continue; }
  LEAN_PATH=.lake/build/lib/lean ./audit.sh "constructions.$name" \
    $(ls "constructions/$name"/*.lean | sed 's|/|.|g; s|\.lean$||')
done

if [[ " $* " == *" ForcedReads "* && " $* " == *" PearlPlus "* ]]; then
  lake build security.Proofs.Protocols.Transfer
  lake env lean -DwarningAsError=true constructions/examples/ReadAndMultiply.lean
  lake env lean -DwarningAsError=true constructions/examples/Recursion.lean
fi
