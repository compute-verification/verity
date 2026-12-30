#!/usr/bin/env bash
# Build the proofs about one construction and nothing else: the roots of `security/Proofs/lakefile.toml` under
# `Proofs.Constructions.Name`, for each name given. With no name, list the constructions and how many roots each has.
set -euo pipefail
cd "$(dirname "$0")/../../security/Proofs"
roots=$(grep -o '"Proofs\.Constructions\.[A-Za-z0-9_.]*"' lakefile.toml | tr -d '"' | sort -u)
under() { grep -E "^Proofs\.Constructions\.$1(\.|$)" <<< "$roots" || true; }
if (($# == 0)); then
  for dir in Constructions/*/; do
    name=$(basename "$dir")
    printf '%-14s %4d roots\n' "$name" "$(under "$name" | grep -c . || true)"
  done
  exit 0
fi
for name in "$@"; do
  mine=$(under "$name")
  [[ -n $mine ]] || { echo "no root of lakefile.toml is under Proofs.Constructions.$name" >&2; exit 1; }
  lake build $mine
done
