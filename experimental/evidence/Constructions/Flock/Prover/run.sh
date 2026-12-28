#!/usr/bin/env bash
# The whole honest prover in Lean against the real verifier, natively, on one instance of a stage.
#   run.sh STAGE UNIT WITNESS [--zk]
# STAGE is tests/verity/protocols/proof/flock/prover/plain_hidden.py's, WITNESS the table's 2^m witness bits for the
# sample {UNIT}. About 8 minutes at m = 25.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=$(cd "$here/../../../../.." && pwd)
stage=$(realpath "$1") unit=$2 witness=$(realpath "$3")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 "$here/generate.py" "$ref" "$work"
cp "$here/Whole.lean" "$ref/verity/protocols/proof/flock/verifier/lean-toolchain" "$work/"
ln -s "$ref/experimental" "$work/exp"
cat >"$work/lakefile.toml" <<TOML
name = "whole"
[leanOptions]
autoImplicit = false
backward.proofsInPublic = true
[[require]]
name = "flock_verifier"
path = "$ref/verity/protocols/proof/flock/verifier"
[[lean_lib]]
name = "WP"
globs = ["WP.+"]
[[lean_lib]]
name = "Exp"
srcDir = "exp"
globs = ["verity.protocols.+", "verity.runtime.Runtime", "security.Proofs.Interact",
  "evidence.Constructions.Flock.Zk",
  "evidence.Constructions.Flock.Session",
  "evidence.Constructions.Flock.Plain",
  "evidence.Constructions.Flock.Rounds",
  "evidence.Constructions.Flock.Frames",
  "evidence.Constructions.Flock.Inlined"]
[[lean_exe]]
name = "whole"
root = "Whole"
TOML
(cd "$work" && lake build whole >build.log 2>&1) || { grep -A8 "^error" "$work/build.log"; exit 1; }
ulimit -s unlimited
"$work/.lake/build/bin/whole" --stage "$stage" --unit "$unit" --witness "$witness" "${@:4}"
