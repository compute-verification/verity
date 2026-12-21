#!/usr/bin/env bash
# Run from experimental/ with the reference Python dependencies installed.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:?provide a built Verity checkout}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
mkdir -p "$work/Constructions/Accounting" "$work/Exchange"
for m in Exchange/{Protocol,Runtime,Protocols} Protocol Parties Bytes Devices Traffic Laws Period Words Constructions/Link Constructions/Accounting/{Compute,Memory,Network}; do
  lean -j1 -DwarningAsError=true -o "$work/$m.olean" "$m.lean"
done
lean -j1 -DwarningAsError=true -o "$work/Store.olean" evidence/accounting/Store.lean
run() { lean -j1 -DwarningAsError=true --run "evidence/accounting/$1.lean" "${@:2}"; }
run Network
run Compute
PYTHONPATH="$ref${PYTHONPATH:+:$PYTHONPATH}" python3 -B evidence/accounting/store.py "$work/store"
run Memory "$work/store"
