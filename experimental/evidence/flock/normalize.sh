#!/bin/bash
# Pass a Verity checkout with the plain fixture and its built verifier.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:-..}")
fixture="$ref/tests/verity/protocols/proof/flock/prover/fixtures/plain-tree"
revision=21cdbf427e33f213bd51204155dafa60f1e5f151
test -d "$fixture/session" || { echo 'Missing plain-tree fixture' >&2; exit 1; }
git -C .. cat-file -e "$revision^{commit}" 2>/dev/null ||
  { echo "Fetch the Flock construction revision $revision first" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
# Import only the Flock interaction and decision, without modifying either checkout.
mkdir -p "$work/src"
git -C .. archive "$revision" experimental/{security/Proofs/Interact,evidence/Constructions/Flock/{Rounds,Session}}.lean |
  tar -x -C "$work/src" --strip-components=1
# The pinned comparison lemma uses the numbered reference semantics.
sed -i 's/^import verity.runtime.Runtime$/import security.Properties.Reference.Round/' "$work/src/security/Proofs/Interact.lean"
cp evidence/flock/Normalize.lean "$work/src/Run.lean"
for m in verity/{Dataflow,circuits/Partition,protocols/{Message,Encoding,Dataflow,Composition,proof/{Normalize,Recursion,Sampling,SPOT}},runtime/Runtime} security/Properties/Reference/{Round,Schedule,Recursion,Fixed} \
  evidence/Examples/Rounds/{Disclosure,Parties} evidence/Constructions/{Subset,Flock/{Frames,Plain}}; do compile "$m"; done
(
  cd "$work/src"
  for m in security/Proofs/Interact evidence/Constructions/Flock/{Rounds,Session} Run; do compile "$m"; done
  link_run
)
"$work/run" "$fixture"
