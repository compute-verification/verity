#!/bin/bash
# Audit the theorems of the given modules, which LEAN_PATH must hold built:
# no axiom of their own, and no dependency beyond Lean's three.
#   audit.sh MODULE...   (names as Lean imports them)
set -euo pipefail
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
