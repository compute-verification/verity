#!/usr/bin/env bash
# LEAN_PATH must contain the reference Pearl+ verdict and opening proofs and their imports.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:?use the built security/Proofs Lake environment}"
for mod in verity/{protocols/{Message,Encoding},circuits/{Description,Query}} \
    security/{Definitions,Proofs}/Correspondence \
    evidence/Constructions/Accounting/PearlPlus{Output,,Materialization}; do
  mkdir -p "$work/$(dirname "$mod")"
  lean -j1 -DwarningAsError=true -o "$work/$mod.olean" "$mod.lean"
done
LEAN_NUM_THREADS=1 leanchecker -v Proofs.Properties.Pouw.PearlPlus.{Verdict,Open} \
  evidence.Constructions.Accounting.PearlPlus{Output,,Materialization}
lean -j1 -DwarningAsError=true --run evidence/accounting/PearlPlus.lean
