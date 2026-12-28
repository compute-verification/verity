#!/usr/bin/env bash
# The whole honest prover in Lean, natively, against the real verifier through Core's run, on one instance of a stage:
# plain Flock, or with --zk Flock with masking and VEIL. About 8 minutes at m = 25.
#   run.sh STAGE UNIT WITNESS [--zk]
# Lean does all the proving. The table's 2^m witness bits (WITNESS) are the Rust prover's, written by a CPU build of
# flock-circuit (the README's "Generate a fresh proof locally") from a workspace with `witness.patch` applied to
# crates/flock-live. From the repository's root, with FLOCK that build and WORK an empty directory:
#   python tests/verity/protocols/proof/flock/prover/plain_hidden.py --out WORK/stage
#   cd WORK
#   echo '{"k":1,"law":"subset","population":32,"units":[5]}' >sample.json
#   WITNESS_OUT=WORK/witness bash REPOSITORY/experimental/evidence/flock/session.sh FLOCK WORK/stage --zk
#   bash REPOSITORY/experimental/evidence/Constructions/Flock/Prover/run.sh WORK/stage 5 WORK/witness --zk
# For plain Flock, use another WORK and leave out --zk both times.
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
