#!/bin/bash
# Build and audit the construction libraries named, or every one: each library alone, in seconds.
#   constructions/check.sh [Name...]
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- $(ls constructions/*.lean | xargs -n1 basename | sed 's/\.lean$//')
for name in "$@"; do
  lake build "$name"
  grep -qE "^(private )?(theorem|lemma) " "constructions/$name"/*.lean || { echo "$name: no theorem yet"; continue; }
  LEAN_PATH=.lake/build/lib/lean ./audit.sh "constructions.$name" \
    $(ls "constructions/$name"/*.lean | sed 's|/|.|g; s|\.lean$||')
done
