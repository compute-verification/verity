#!/bin/bash
# Pass a Verity checkout with the plain fixture and its built verifier.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:-..}")
fixture="$ref/tests/verity/protocols/proof/flock/prover/fixtures/plain-tree"
verifier="$ref/verity/protocols/proof/flock/verifier"
test -d "$fixture/session" || { echo 'Missing plain-tree fixture' >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
for m in verity/{Dataflow,circuits/Partition,protocols/{Message,Encoding,Dataflow,Composition,proof/{Normalize,Recursion,Sampling,SPOT}},runtime/Runtime} \
  evidence/Examples/Rounds/{Disclosure,Parties} evidence/Constructions/{Subset,Flock/{Frames,Inlined,Plain,Rounds,Session}}; do compile "$m"; done
(cd evidence/flock && compile Fixture && compile Normalize)
link_run Normalize
"$work/run" "$fixture"
