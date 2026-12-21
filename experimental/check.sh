#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
lean --version
# The only shared inputs to the mathematical statements are data types
# and circuit evaluation. No scheduler, executable verifier or proof file.
basis=(verity/Message/Basic verity/Circuit/Basic)
definitions=(security/Definitions/{Goals,Finite,Composition,Computation,Complexity}
  security/Definitions/Models/Hardware
  security/Definitions/Protocols/{Registration,Policy,SPOT,Flock,PoUW,PoUS,PoUB,Network})
models=(security/Definitions/Models/{Inference,Training})
properties=(security/Properties/{Policy,Flock,SPOT})
shared=("${basis[@]}" verity/Semantics/Protocol verity/Semantics/Laws verity/Circuit/Query verity/Constructions/Policy verity/Semantics/Parties verity/Semantics/PlainFlock verity/Semantics/SPOT)
claims=("${definitions[@]}" "${properties[@]}" security/Proofs/{Program,Unroll,Interaction,Complexity,Finite,Composition,Computation,Causality,Models/Hardware}
  security/Proofs/Protocols/{Registration,Policy,Flock,SPOT,Period,PoUW,PoUB,Memory,Network})
workloads=("${models[@]}" security/Proofs/Models/Training)
# The complete executable example builds before the first security import.
executable=("${shared[@]}" verity/Exchange/{Schedule,Runtime,Protocols,Recursion} verity/Circuit/Growth verity/Constructions/PoUW verity/Circuit/Repeat verity/Message/Words verity/Semantics/Scope verity/Constructions/Opening verity/Semantics/Period verity/Semantics/Devices verity/Constructions/Traffic verity/Semantics/Recursion verity/Semantics/RecursiveProof verity/Message/Bytes verity/Constructions/Flock/Frames
  verity/Constructions/{Subset,Rows,Link} evidence/Examples/Matrix/{Pearl,Circuit,Argument,Memory,Batch,Run} evidence/Examples/Matrix/Period evidence/Examples/Integrated)
exchange=(verity/Exchange/Laws evidence/Examples/Exchange)
core=("${executable[@]}" "${exchange[@]}" verity/Circuit/Codec "${claims[@]}" evidence/Examples/Matrix/{Measured,Sampling}
  security/Proofs/Accounting/Compute security/Proofs/Accounting/Compute/{Replay,Conditional,Bound,Trace}
  security/Proofs/Accounting/{Cut,Count,Blocks,Hardware,Pebbling,Local,Coverage,Capacity,Compute/Block,BlockCost,Tradeoff,Residual,Declared,Storage,Space,Bandwidth,Sketch,Window,Release,Traffic,Network,Probes,Consequences,Memory,Fixed,Enforced,Program,Payload,Receiver})
training=(security/Proofs/Training/{Bound,Cost,Rate,Labels,Prediction,Task,Export,Exclusion,Shared,Fresh,Reconstruction,Weights,Recovery,Frontier,Bounds,Efficiency,Transfer,Receipt,Joint,Separation,Adaptive})
examples=(security/Proofs/Examples/Security evidence/Examples/{RoPE,Projection} security/Proofs/Examples/{Rotation,Boolean,Salted,Prefix,Product,Memory,SaltedPeriod,Disclosure,Outcome,Sampling,Link,Interactive,Nested,Checks,Continuity,History,Growing,Count,Protection,Audits,Coverage,Influence,Trials,Changing,Fanout,SharedWork,Parity,DeviceBounds,Measurements,Attested,Wiring,WiringChecks,Before,Program}
  security/Proofs/Examples/{Reuse,Blocks,Local,Pebbling,Tradeoff,Port,Learning,Controls,Separation,Realized,Capacity,Cache,Price,Choice,Exclusion,WeightCircuit,Weights,WorkInputs})
case "${1:-}" in
  --definitions)
    modules=("${basis[@]}" "${definitions[@]}" "${models[@]}")
    files=(verity/Message/Basic.lean verity/Circuit/Basic.lean security/Definitions/*.lean security/Definitions/*/*.lean)
    ;;
  --security|--review)
    if [[ "$1" == --review ]]; then
      modules=("${executable[@]}" "${exchange[@]}")
    else
      modules=("${shared[@]}")
    fi
    modules+=("${claims[@]}" "${workloads[@]}")
    files=(security/Definitions/*.lean security/Definitions/*/*.lean security/Properties/*.lean
      security/Proofs/*.lean security/Proofs/{Models,Protocols}/*.lean)
    for f in "${modules[@]}"; do
      [[ "$f" == security/* ]] || files+=("$f.lean")
    done
    ;;
  --accounting|--proofs|"")
    modules=("${core[@]}")
    files=(verity/{Semantics,Exchange,Circuit,Message,Constructions}/*.lean verity/Constructions/Flock/Frames.lean
      evidence/Examples/Matrix/*.lean security/Definitions/*.lean security/Definitions/Protocols/*.lean
      security/Definitions/Models/Hardware.lean security/Properties/*.lean security/Proofs/*.lean
      security/Proofs/Models/Hardware.lean security/Proofs/Protocols/*.lean
      security/Proofs/Accounting/{,Compute/}*.lean)
    if [[ "${1:-}" == --accounting ]]; then
      files+=(evidence/Examples/{Integrated,Exchange}.lean)
    else
      modules+=("${workloads[@]}" "${training[@]}" "${examples[@]}")
      files+=(security/Definitions/Models/{Inference,Training}.lean security/Proofs/Models/Training.lean
        security/Proofs/{Training,Examples}/*.lean evidence/Examples/*.lean)
    fi
    ;;
  *) echo "Unknown check: $1" >&2; exit 2 ;;
esac
diff -u <(printf '%s\n' "${files[@]}" | sort) <(printf '%s.lean\n' "${modules[@]}" | sort)
sources=()
declare -A native=()
if [[ $# == 0 ]]; then
  for f in "${executable[@]}"; do native[$f]=1; done
fi
for f in "${modules[@]}"; do
  mkdir -p "$work/$(dirname "$f")"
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

if [[ "${1:-}" == --definitions || "${1:-}" == --review || "${1:-}" == --accounting || "${1:-}" == --security ]]; then exit 0; fi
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
cat security/Proofs/Examples/Parity.lean evidence/unroll.lean | lean -j1 -DwarningAsError=true --stdin


# Exercise full periods with Lean's compiled runtime.
leanc -O1 -o "$work/period" "${sources[@]}"
"$work/period"
