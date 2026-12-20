#!/usr/bin/env bash
set -euo pipefail
core=$(cd "${1:?Pass the standalone Core learning source directory}" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
export LEAN_PATH="$out"
mkdir -p "$out/Examples" "$out/Training"
lean --version
cd "$core"
for mod in Circuit Policy ReplayCost Conditional Compose Complexity Blocks Dependence Examples/Boolean; do
  lean -DwarningAsError=true -o "$out/$mod.olean" "$mod.lean"
done
cd "$root"
for mod in Bound Cost Reuse Rate; do
  lean -DwarningAsError=true -o "$out/Training/$mod.olean" "Training/$mod.lean"
done
cat > "$out/Audit.lean" <<'LEAN'
import Training.Rate
import Training.Reuse
open Verity.Learning.Training
#print axioms policy_cost
#print axioms visible_cost
#print axioms occupied_cost
#print axioms blocks
#print axioms Reuse.coverage
#print axioms Reuse.price
#print axioms Reuse.occupied
#print axioms Reuse.reuse_needed
#print axioms Reuse.split_layout
#print axioms Reuse.spill_needed
LEAN
lean -DwarningAsError=true "$out/Audit.lean" > "$out/audit"
cat "$out/audit"
if grep -q 'sorryAx' "$out/audit"; then exit 1; fi
