#!/bin/bash
# Audit the theorems of the given modules, which LEAN_PATH must hold built:
# no axiom of their own, and no dependency beyond Lean's three.
#   audit.sh MODULE...   (names as Lean imports them)
#   audit.sh --forbid-imports ROOT MODULE...   (including transitive imports)
set -euo pipefail
if [[ ${1:-} == --forbid-imports ]]; then
  [[ $# -ge 3 ]] || { echo "Expected a root and at least one forbidden import" >&2; exit 2; }
  root=$2
  shift 2
  {
    echo "import $root"
    echo 'import Lean.Elab.BuiltinCommand'
    echo 'open Lean'
    echo 'run_elab do'
    echo '  let modules := (← getEnv).header.modules'
    for name in "$@"; do
      printf '  if modules.any (·.module == `%s) then throwError "%s depends on %s"\n' "$name" "$root" "$name"
    done
  } | lean -j1 -DwarningAsError=true --stdin
  exit 0
fi

{
  printf 'import %s\n' "$@"
  cat <<'END'
import Lean.Util.CollectAxioms
import Lean.Elab.BuiltinCommand
open Lean
run_elab do
  let env ← getEnv
  let modules := (env.header.imports.map (·.module)).filter fun n =>
    n.getRoot != `Init && n.getRoot != `Lean
  let mut proofs := #[]
  for (n,c) in env.constants do
    unless c.isTheorem || c.isAxiom do continue
    let some i := env.getModuleIdxFor? n | continue
    unless modules.contains env.header.modules[i.toNat]!.module do continue
    if c.isAxiom then throwError "Unexpected assumption {n}"
    proofs := proofs.push n
  if proofs.isEmpty then throwError "No proofs found"
  let verbose := (← IO.getEnv "VERITY_AUDIT_VERBOSE").isSome
  for n in proofs.qsort Name.lt do
    let deps ← collectAxioms n
    unless deps.all (#[`propext, `Quot.sound, `Classical.choice].contains ·) do
      throwError "Unexpected dependency in {n} {deps}"
    if verbose then IO.println s!"'{n}' uses {deps.toList}"
  IO.println s!"Audited {proofs.size} theorem declarations from {modules.size} modules"
END
} | lean -j1 -DwarningAsError=true --stdin
