#!/usr/bin/env bash
# Run the plain-tree proof against the experimental scheduling code.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:-..}")
proof=verity/protocols/proof
fixture="${2:-$ref/tests/$proof/flock/prover/fixtures/plain-tree}"
[[ ( "$fixture" == --fresh || -f "$fixture/session/session.json" ) ]] || {
  echo 'Provide a built verifier checkout and the recorded plain-tree fixture directory.' >&2
  exit 1
}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
for m in "${core[@]}" verity/circuits/Repeat evidence/legacy/Constructions/Flock/Protocol evidence/Constructions/Flock/Frames \
    evidence/Examples/RoPE constructions/Flock/Inlined evidence/Constructions/{Subset,Opening,Rows,Flock/{Row,Plain}}; do
  compile "$m"
done
(cd evidence/flock && for m in Connect Rows Fixture Run; do compile "$m"; done)
link_run
if [[ "$fixture" == --fresh ]]; then
  bash evidence/flock/fresh.sh "$work/run" "${@:3}"
else
  "$work/run" "$fixture" "${@:3}"
fi
