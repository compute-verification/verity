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
for m in verity/Message/Basic verity/Message/Bytes verity/Exchange/{Schedule,Runtime,Protocols} evidence/Constructions/Flock/{Protocol,Frames} verity/Circuit/Basic verity/Circuit/Query verity/Circuit/Repeat evidence/Examples/RoPE evidence/Constructions/Subset verity/Message/Words evidence/Constructions/Opening evidence/Constructions/Rows evidence/Constructions/Flock/{Row,Plain}; do compile "$m"; done
(cd evidence/flock && for m in Connect Rows Fixture Run; do compile "$m"; done)
link_run
if [[ "$fixture" == --fresh ]]; then
  bash evidence/flock/fresh.sh "$work/run" "${@:3}"
else
  "$work/run" "$fixture" "${@:3}"
fi
