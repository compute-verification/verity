#!/bin/bash
set -euo pipefail
shopt -s globstar
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
lean --version
# The only shared inputs to the mathematical statements are data types
# and circuit evaluation. No scheduler, executable verifier or proof file.
basis=(verity/protocols/Message verity/circuits/Description)
definitions=(security/Definitions/{Goals,Finite,Composition,Computation,Causality,Correspondence,Complexity}
  security/Definitions/Models/Hardware
  security/Definitions/Protocols/{Registration,Policy,SPOT,Commitment,PoUW,PoUB,PoUS,Network})
models=(security/Definitions/Models/{Inference,Training,Enwik8})
properties=(security/Properties/{Computation,Period,Policy,SPOT,Compute})
claims=("${definitions[@]}" "${properties[@]}" security/Proofs/{Program,Unroll,Correspondence,Complexity,Finite,Composition,Computation,Conjunction,Period,Causality,Models/Hardware}
  security/Proofs/Protocols/{Commitment,Registration,Policy,SPOT,Period,PoUW,PoUB,Memory,Network})
workloads=("${models[@]}" security/Proofs/Models/Training)
# Core builds on its own. Exchange survives only for its existing callers.
rounds=(verity/protocols/{Round,Composition,Verity,proof/SPOT,proof/Recursion}
  verity/protocols/accounting/{Attestation,memory/PoUS,memory/PoUB} verity/runtime/Runtime)
implementation=("${basis[@]}" verity/circuits/{Evaluation,Query,Growth,Composition,Repeat,Codec}
  verity/protocols/{Encoding,policy/Inference} "${rounds[@]}"
  verity/protocols/accounting/compute/{PoUW,Compute})
legacy=(legacy/{Spec,Composition,Verity,Sharing,SPOT,Local,Runtime,Laws,SharingProofs,SPOTProofs,Recursion,Attestation,PoUS,PoUB})
matrix=(evidence/Constructions/{Opening,Traffic,Flock/Frames,Rows,Link}
  evidence/Examples/Matrix/{Pearl,Circuit,Memory,Batch,Run})
roundExamples=(evidence/Examples/Rounds/{Composition,Matrix,Period})
executable=("${implementation[@]}" "${legacy[@]}" "${matrix[@]}" evidence/Constructions/{Recursion,Subset}
  evidence/Examples/Matrix/Period evidence/Examples/Integrated)
core=("${executable[@]}" "${roundExamples[@]}" evidence/Examples/{Exchange,SPOT}
  "${claims[@]}" evidence/Examples/Agreement evidence/Constructions/Flock/{Protocol,Properties,Proofs} evidence/Examples/Matrix/{Measured,Sampling}
  security/Proofs/Accounting/Compute/{Replay,Conditional,Bound,Trace,Sampling}
  security/Proofs/Accounting/{Cut,Count,Blocks,Hardware,Pebbling,Local,Coverage,Capacity,Compute/Block,BlockCost,Residual,Declared,Storage,Space,Bandwidth,Sketch,Window,Release,Traffic,Network,Probes,Tradeoff,Consequences,Memory,Fixed,Enforced,Payload,Receiver} evidence/Examples/Accounting)
training=(security/Proofs/Training/{Bound,Cost,Rate,Labels,Prediction,Task,Export,Exclusion,Shared,Fresh,Reconstruction,Recovery,Frontier,Enwik8,Bounds,Efficiency,Transfer,Receipt,Joint,Separation,Adaptive})
examples=(evidence/Examples/{RoPE,Projection,Rotation,Shared,Composition}
  security/Proofs/Examples/{Boolean,SPOT,Salted,Prefix,Audits,Changing,SharedWork,Program}
  security/Proofs/Examples/{Reuse,Blocks,Local,Pebbling,Tradeoff,Port,Controls,Separation,Realized}
  security/Proofs/Examples/{Cache,Price,Choice,Exclusion,WeightCircuit,Recovery,WorkInputs})
case "${1:-}" in
  --core|--rounds)
    modules=("${implementation[@]}")
    files=(verity/**/*.lean)
    if [[ "$1" == --rounds ]]; then
      modules+=("${matrix[@]}" "${roundExamples[@]}")
      files+=("${matrix[@]/%/.lean}" evidence/Examples/Rounds/*.lean)
    fi
    ;;
  --definitions)
    modules=("${basis[@]}" "${definitions[@]}" "${models[@]}")
    files=("${basis[@]/%/.lean}" security/Definitions/*.lean security/Definitions/*/*.lean)
    ;;
  --security|--review)
    modules=("${implementation[@]}" "${claims[@]}" "${workloads[@]}")
    files=(verity/**/*.lean security/Definitions/*.lean security/Definitions/*/*.lean
      security/Properties/*.lean security/Proofs/*.lean security/Proofs/{Models,Protocols}/*.lean)
    ;;
  --accounting|--proofs|"")
    modules=("${core[@]}")
    files=(verity/**/*.lean legacy/*.lean evidence/Examples/Rounds/*.lean evidence/Constructions/*.lean
      evidence/Constructions/Flock/{Frames,Protocol,Properties,Proofs}.lean
      evidence/Examples/Matrix/*.lean security/Definitions/*.lean security/Definitions/Protocols/*.lean
      security/Definitions/Models/Hardware.lean security/Properties/*.lean security/Proofs/*.lean
      security/Proofs/Models/Hardware.lean security/Proofs/Protocols/*.lean
      security/Proofs/Accounting/{,Compute/}*.lean)
    if [[ "${1:-}" == --accounting ]]; then
      files+=(evidence/Examples/{Integrated,Exchange,SPOT,Agreement,Accounting}.lean)
    else
      modules+=("${workloads[@]}" "${training[@]}" "${examples[@]}")
      files+=(security/Definitions/Models/{Inference,Training,Enwik8}.lean security/Proofs/Models/Training.lean
        security/Proofs/{Training,Examples}/*.lean evidence/Examples/*.lean)
    fi
    ;;
  *) echo "Unknown check: $1" >&2; exit 2 ;;
esac
# The argument lane sits on top of Core: the generic argument properties,
# the relation for one circuit against commitments, and SPOT over it.
argument=(security/Definitions/Argument security/Definitions/Protocols/Circuit)
relation=(security/Proofs/Interact security/Proofs/Protocols/{Circuit,Embedding,Binding})
sampled=(evidence/Examples/Circuit security/Proofs/Accounting/Compute/{Argument,Binding} evidence/Examples/Binding)
# Flock's turns as Core rounds and the two-stage layout need no verifier package.
standalone=(evidence/Constructions/Flock/{Interaction,Layout})
case "${1:-}" in
  --definitions) modules+=("${argument[@]}") ;;
  --security|--review) modules+=("${argument[@]}" "${relation[@]}") ;;
  --accounting) modules+=("${argument[@]}" "${relation[@]}" "${sampled[@]}" "${standalone[@]}")
    files+=(evidence/Examples/{Circuit,Binding}.lean "${standalone[@]/%/.lean}") ;;
  --proofs|"") modules+=("${argument[@]}" "${relation[@]}" "${sampled[@]}" "${standalone[@]}")
    files+=("${standalone[@]/%/.lean}") ;;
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

if [[ "${1:-}" == --core || "${1:-}" == --rounds ]]; then
  LEAN_NUM_THREADS=1 leanchecker -v verity
  if [[ "$1" == --rounds ]]; then LEAN_NUM_THREADS=1 leanchecker -v evidence.Examples.Rounds; fi
  exit 0
fi
if [[ "${1:-}" == --definitions || "${1:-}" == --review || "${1:-}" == --accounting || "${1:-}" == --security ]]; then exit 0; fi
for f in evidence/{adaptive,scaling}.lean; do
  lean -j1 -DwarningAsError=true --stdin < "$f"
done
if [[ "${TRAINING_PAGE:-0}" == 1 ]]; then
  node evidence/check-training.cjs
  lean -j1 -DwarningAsError=true --stdin < evidence/weights.lean > "$work/weights.json"
  cmp evidence/weights.json "$work/weights.json"
  python3 evidence/check-weights.py < "$work/weights.json"
fi
if [[ "${1:-}" == --proofs ]]; then exit 0; fi

# Check the fixed memory challenges through the same party loop.
lean -j1 -DwarningAsError=true --stdin < evidence/memory.lean

# Exercise full periods with Lean's compiled runtime.
leanc -O1 -o "$work/period" "${sources[@]}"
"$work/period"
