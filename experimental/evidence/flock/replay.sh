#!/usr/bin/env bash
# Run the plain-tree proof against the experimental scheduling code.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:-..}")
proof=verity/protocols/proof
fixture="${2:-$ref/tests/$proof/flock/prover/fixtures/plain-tree}"
rsp="$ref/$proof/spot_flock/verifier/lean/.lake/build/bin/flock-run.rsp"
[[ -f "$rsp" && ( "$fixture" == --fresh || -f "$fixture/session/session.json" ) ]] || {
  echo 'Provide a built verifier checkout and the recorded plain-tree fixture directory.' >&2
  exit 1
}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
compile() {
  lean -j1 -DwarningAsError=true -o "$work/$1.olean" -c "$work/$1.c" "$1.lean"
}
mkdir -p "$work/Examples" "$work/Constructions/Flock"
for m in Protocol Parties SPOT PlainFlock Bytes Frames Circuit Repeat Examples/RoPE Constructions/Subset Words Opening Constructions/Rows Constructions/Flock/Row; do compile "$m"; done
(cd evidence/flock && for m in Connect Rows Fixture Run; do compile "$m"; done)
sed '/FlockRunMain.c.o.export/d' "$rsp" > "$work/link.rsp"
leanc -O1 "$work"/*.c "$work/Examples/RoPE.c" "$work/Constructions/"*.c "$work/Constructions/Flock/Row.c" @"$work/link.rsp" -o "$work/verify"
if [[ "$fixture" == --fresh ]]; then
  bash evidence/flock/fresh.sh "$work/verify" "${@:3}"
else
  "$work/verify" "$fixture" "${@:3}"
fi
