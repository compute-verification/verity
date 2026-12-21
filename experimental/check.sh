#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
lean --version
mkdir -p "$work/Semantics" "$work/Exchange" "$work/security/Models" "$work/security/Protocols" "$work/security/Accounting/Compute" "$work/security/Examples" "$work/Examples/Matrix" "$work/Constructions" "$work/security/Training"
shared=(Message Semantics/Protocol Semantics/Laws Circuit Policy Semantics/Parties Semantics/PlainFlock Semantics/SPOT)
claims=(security/{Program,Unroll,Interaction,Complexity,Goals,Finite,Composition,Computation} security/Causality security/Models/Hardware
  security/Protocols/{Registration,Policy,Flock,SPOT,Period,PoUW,PoUB,Memory,Network})
workloads=(security/Models/{Inference,Training})
# The complete executable example builds before the first security import.
executable=("${shared[@]}" Exchange/{Schedule,Runtime,Protocols,Recursion} Growth PoUW Repeat Words Semantics/Scope Opening Semantics/Period Semantics/Devices Traffic Semantics/Recursion Semantics/RecursiveProof Bytes Frames
  Constructions/{Subset,Rows,Link} Examples/Matrix/{Pearl,Circuit,Argument,Memory,Batch,Run} Exchange/Matrix Examples/Integrated)
exchange=(Exchange/{Laws,Examples})
core=("${executable[@]}" "${exchange[@]}" CircuitCodec "${claims[@]}" Examples/Matrix/{Measured,Sampling}
  security/Accounting/Compute security/Accounting/Compute/{Replay,Conditional,Bound,Trace}
  security/Accounting/{Cut,Count,Blocks,Hardware,Pebbling,Local,Coverage,Capacity,Compute/Block,BlockCost,Tradeoff,Residual,Declared,Storage,Space,Bandwidth,Sketch,Window,Release,Traffic,Network,Probes,Consequences,Memory,Fixed,Enforced,Program,Payload,Receiver})
training=(security/Training/{Bound,Cost,Rate,Labels,Prediction,Task,Export,Exclusion,Shared,Fresh,Reconstruction,Weights,Recovery,Frontier,Bounds,Efficiency,Transfer,Receipt,Joint,Separation,Adaptive})
examples=(security/Examples/Security Examples/{RoPE,Projection} security/Examples/{Rotation,Boolean,Salted,Prefix,Product,Memory,SaltedPeriod,Disclosure,Outcome,Sampling,Link,Interactive,Nested,Checks,Continuity,History,Growing,Count,Protection,Audits,Coverage,Influence,Trials,Changing,Fanout,SharedWork,Parity,DeviceBounds,Measurements,Attested,Wiring,WiringChecks,Before,Program}
  security/Examples/{Reuse,Blocks,Local,Pebbling,Tradeoff,Port,Learning,Controls,Separation,Realized,Capacity,Cache,Price,Choice,Exclusion,WeightCircuit,Weights,WorkInputs})
modules=("${core[@]}")
files=(Semantics/*.lean Exchange/*.lean security/*.lean security/Protocols/*.lean security/Models/Hardware.lean *.lean Constructions/*.lean Examples/Matrix/*.lean security/Accounting/*.lean security/Accounting/Compute/*.lean)
if [[ "${1:-}" == --review ]]; then
  modules=("${executable[@]}" "${exchange[@]}" "${claims[@]}" "${workloads[@]}")
  files=(security/*.lean security/Models/*.lean security/Protocols/*.lean Exchange/*.lean)
  for f in "${executable[@]}" "${claims[@]}"; do
    [[ "$f" == security/* || "$f" == Exchange/* ]] || files+=("$f.lean")
  done
elif [[ "${1:-}" == --security ]]; then
  modules=("${shared[@]}" "${claims[@]}" "${workloads[@]}")
  files=(security/*.lean security/Models/*.lean security/Protocols/*.lean)
  for f in "${shared[@]}" "${claims[@]}"; do
    [[ "$f" == security/* ]] || files+=("$f.lean")
  done
elif [[ "${1:-}" != --accounting ]]; then
  modules+=("${workloads[@]}" "${training[@]}" "${examples[@]}")
  files+=(security/Models/{Inference,Training}.lean security/Training/*.lean Examples/*.lean security/Examples/*.lean)
else
  files+=(Examples/Integrated.lean)
fi
diff -u <(printf '%s\n' "${files[@]}" | sort) <(printf '%s.lean\n' "${modules[@]}" | sort)
sources=()
declare -A native=()
if [[ $# == 0 ]]; then
  for f in "${executable[@]}"; do native[$f]=1; done
fi
for f in "${modules[@]}"; do
  emit=()
  if [[ -n "${native[$f]:-}" ]]; then
    emit=(-c "$work/$f.c")
    sources+=("$work/$f.c")
  fi
  lean -j1 -DwarningAsError=true -o "$work/$f.olean" "${emit[@]}" "$f.lean"
  if [[ "${1:-}" != --review ]]; then echo "Checked $f.lean"; fi
done

# Ask Lean for the theorem dependencies in every module we just built.
{
  printf 'import %s\n' "${modules[@]//\//.}"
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
    unless modules.contains env.header.moduleNames[i.toNat]! do continue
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

if [[ "${1:-}" == --review || "${1:-}" == --accounting || "${1:-}" == --security ]]; then exit 0; fi
lean -j1 -DwarningAsError=true --stdin < evidence/adaptive.lean
if [[ "${TRAINING_PAGE:-0}" == 1 ]]; then
  node evidence/check-training.cjs
  lean -j1 -DwarningAsError=true --stdin < evidence/weights.lean > "$work/weights.json"
  cmp evidence/weights.json "$work/weights.json"
  python3 evidence/check-weights.py < "$work/weights.json"
fi
if [[ "${1:-}" == --proofs ]]; then exit 0; fi

# Check the fixed memory challenges through the same party loop.
lean -j1 -DwarningAsError=true --stdin < evidence/memory.lean

# Play both periods with all input and sample combinations.
cat security/Examples/Parity.lean evidence/unroll.lean | lean -j1 -DwarningAsError=true --stdin


# Exercise full periods with Lean's compiled runtime.
leanc -O1 -o "$work/period" "${sources[@]}"
"$work/period"
