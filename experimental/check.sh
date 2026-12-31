#!/bin/bash
set -euo pipefail
shopt -s globstar
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
lean --version
# The only shared inputs to the mathematical statements are data types, sampling designs
# and circuit evaluation. No scheduler, executable verifier or proof file.
basis=(verity/Family verity/Wires verity/Program verity/Instruction verity/circuits/Partition verity/protocols/Message verity/protocols/proof/Sampling verity/circuits/{Description,Program,ProgramCode})
definitions=(security/Definitions/{Goals,Finite,Composition,Causality,Correspondence,Complexity,LocalComplexity,InputComplexity,Task,Communication,Declared,Transfer,Cost}
  security/Definitions/Models/Hardware
  security/Definitions/Protocols/{Registration,Policy,SPOT,Recursion,Hashing,Leakage,Commitment,PoUW,PoUB,PoUS,Network})
models=(security/Definitions/Models/{Inference,Training,Enwik8})
reference=(evidence/Reference/{Round,Schedule,Recursion,Fixed})
comparisons=(evidence/Proofs/Reference/{Interact,Schedule,Fixed,Challenges,Padding,Conceal,Matrix})
properties=(security/Properties/{Execution,Computation,Period,Policy,SPOT,Compute,Recursion,Schedule,Slots})
claims=("${definitions[@]}" "${properties[@]}" security/Proofs/{Foundations,Index,Dataflow,Projection,Rendezvous,Program,Unroll,Correspondence,Complexity,LocalComplexity,Finite,Task,Communication,InputComplexity,InputComplexity/Search,InputComplexity/Delivery,Composition,Computation,Protocols/Dataflow,Protocols/Execution,Protocols/Composition,Period,Causality,Models/Hardware}
  security/Proofs/Complexity/{Layer,Trace,Subtract,Prepared,Cone}
  security/Proofs/Protocols/{Commitment,Registration,Policy,SPOT,Recursion,Normalize,SPOTExecution,SPOTSoundness,Subset,Replacement,Padding,Conceal,Privacy,Sampling,PoUW,PoUB,Memory,Network})
transfer=(security/Proofs/Transfer/{Cut,Declared,Finite,Density,LocalTests,External,Imports,Whole,TwoBits}
  security/Proofs/Transfer/{Profile,DistributionalComm,Bound,Cover,Choices}
  security/Proofs/Transfer/{ShortMasks,Robust,Sampling,Offsets,Batch,Rates,Survivors,Inspections}
  security/Proofs/Transfer/{Splice,LimitedReuse,Reuse,Sources,Stages,Completion,Marginal,Cost}
  security/Proofs/Transfer/{Subsets,FixedOutputs,FixedGates,FixedInputs,Replay}
  security/Proofs/Transfer/{Parents,Reproduce,Links,MaskedReplay,Products,Projection}
  security/Proofs/Transfer/{Cone,Sensitivity,LeafTests,Layer,Groups,AllInputs}
  security/Proofs/Transfer/{ParentInputs,ProductInputs,Literals,Blocked,Constants,Tradeoff}
  security/Proofs/Transfer/{Structural,Varying,DenseProducts,SmallFunctions}
  security/Proofs/Transfer/{ProbedGroups,Overlap,Joint,Columns,Checkpoints,MaskedProjection})
claims+=("${transfer[@]}")
workloads=("${models[@]}" security/Proofs/Models/Training)
# Core builds on its own. Exchange survives only for its existing callers.
rounds=(verity/protocols/{Dataflow,Composition,Verity,proof/SPOT,proof/Normalize,proof/Recursion}
  verity/protocols/accounting/{Attestation,memory/PoUS,memory/PoUB} verity/runtime/Runtime)
implementation=("${basis[@]}" verity/{Layout,Named,circuits/Index,circuits/Wiring} verity/Projection verity/runtime/Endpoint verity/circuits/{Evaluation,Query,Growth,Composition,Repeat,Codec}
  verity/protocols/{Encoding,policy/Inference} "${rounds[@]}"
  verity/protocols/accounting/compute/{PoUW,Compute})
matrix=(evidence/Constructions/{Opening,Traffic,Flock/Frames,Rows,Link}
  evidence/Examples/Matrix/{Pearl,Circuit,Memory,Batch,Run})
roundExamples=("${matrix[@]}" evidence/Examples/Rounds/{Parties,Dataflow,Composition,Disclosure,Batch,Matrix,Period,Declaration,Private,Run,Main})
accounting=(security/Proofs/Accounting/Compute/{Replay,Conditional,Bound,Sampling}
  security/Proofs/Accounting/{Cut,Blocks,Hardware,Pebbling,Local,Coverage,Capacity,Compute/Block,BlockCost,Residual,Declared,Storage,Space,Probes,Tradeoff,Memory}
  security/Proofs/Transfer/{Dataflow,All})
training=(security/Proofs/Training/{Bound,Cost,Rate,Labels,Prediction,Task,Export,Exclusion,Reconstruction,Recovery,Frontier,Enwik8,Joint})
examples=(security/Proofs/Examples/{Boolean,Wiring,LocalComplexity,InputComplexity,Lookup,Forced,Scan,SPOT,Salted,Prefix,Audits,Changing,SharedWork,Program,Reuse,Blocks,Local,Pebbling,Tradeoff,WeightCircuit,Recovery,Moving}
  security/Proofs/Examples/Transfer/{And,Product,Matrix,TwoMul,TwoMulTransfer,Reads,TwoReads,Stacking,Chosen,SharedSeed,ReadParity,Choice,DotTests,DotCheckpoints}
  security/Proofs/Examples/Transfer/{Guess,Builder,Counting,Outer,Hash,Interactive,Parity,Masks}
  security/Proofs/Examples/Transfer/{Honest,Wires,Correspondence,Support,OneBlock}
  security/Proofs/Examples/Transfer/{PairTask,ApproximatePairs,ConditionalPairs,XorBlocks,ParityCircuit,Populated}
  security/Proofs/Examples/Transfer/{OneCold,Implication,ImplicationLoss,Completions,PlainProducts,InputScaling}
  security/Proofs/Examples/Transfer/{PairedMarks,HiddenProduct,ProductCoverage,SampledNand,Skip}
  security/Proofs/Examples/Transfer/{Tiles,Salted,DotDensity,Five,FiveExample,DotCircuit}
  security/Proofs/Examples/Transfer/{OuterExample,Positive,EdgeProducts,EdgeInputs,RobustProducts,Negative}
  security/Proofs/Examples/Transfer/{SampledProducts,EdgeExample,SameInputs,GroupSizes}
  security/Proofs/Examples/Transfer/{SharedGates,FixedProducts,SampledXor,SampledExample}
  security/Proofs/Examples/Transfer/{LongDot,LongPair,LongTests,LongCircuit,LongCorrect,LongLaws,LongHardness}
  security/Proofs/Examples/Transfer/{RowMasks,RowLocality,Steer,RowTests,RowCorrect,RowCircuit,RowCost,RowScale,LogicalReads,Declared}
  security/Proofs/Examples/Transfer/{VaryingInputs,LongTransfer,LongOutputs,LongExample,RowExample}
  security/Proofs/Examples/Transfer/{RawProducts,RowJoint,MatmulCost,ReadCost,RowInspections,RowBatch}
  security/Proofs/Examples/Transfer/{LongErrors,RowErrors,SkipProducts,OnDemand,AfterSampling,RowChoices}
  security/Proofs/Examples/Transfer/{NandChain,OneBit,UniformChain,ChainExample,PackedChain}
  security/Proofs/Examples/Transfer/{SaltedExample,DynamicHash,PopulatedCases})
measurements=(evidence/Examples/{Agreement,Matrix/Measured,Matrix/Sampling}
  evidence/Proofs/Accounting/{Bandwidth,Sketch,Window,Release,Traffic,Network,Consequences,Memory,Fixed,Enforced,Payload,Receiver}
  evidence/Examples/Accounting)
studies=(evidence/Foundations evidence/Constructions/Flows/{Flow,Carry,Talk,Runs,Loops,Frame}
  evidence/Examples/{RoPE,Projection,Rotation}
  evidence/Proofs/Training/{Shared,Fresh,Bounds,Efficiency,Transfer,Receipt,Joint,Separation,Adaptive}
  evidence/Proofs/Examples/{Placement,Declaration,Private,Recursion,Privacy,Hashing,Port,Controls,Separation,Realized,Cache,Price,Choice,Exclusion,WorkInputs})
# Adaptive recursion extends the protocol proofs and supplies two worked examples.
claims+=(security/Proofs/Protocols/{Leakage,Scripts,Adaptive,Routing,Scope,Replies,Slots,Stopping,Transfer,Hashing,Completeness,Preservation,Online})
examples+=(security/Proofs/Examples/{Leakage,Preservation})
flockMath=(constructions/FlockTyped/{Memo,Values,TableRounds,Lincheck,Zerocheck,RingSwitch,Front,Link}
  constructions/FlockTyped/{OpeningSchedule,OpeningPaths,Opening,OpeningProver}
  constructions/Flock/Plain/{Program,Session,Rounds,Lincheck,Endpoints})
flockProofs=(evidence/Proofs/Flock/Plain/{Wiring,Session,Rounds,Lincheck,Delivery})
executable=()
case "${1:-}" in
  --flock-plain|--flock-plain-run|--flock-plain-e2e)
    modules=(verity/{Wires,Program,Layout,Named,Projection,runtime/Endpoint,protocols/Message}
      security/Definitions/Causality security/Proofs/{Foundations,Projection,Rendezvous}
      "${flockMath[@]}" "${flockProofs[@]}")
    if [[ "$1" != --flock-plain ]]; then
      modules+=(constructions/Flock/Field constructions/Flock/Plain/{Parameters,Reduce,Level,Opening,Protocol,Projection}
        evidence/Constructions/Flock/Plain/{SessionTest,Full,Test})
      executable=("${modules[@]}")
    fi
    files=("${modules[@]/%/.lean}")
    ;;
  --definitions)
    modules=("${basis[@]}" "${definitions[@]}" "${models[@]}")
    files=("${basis[@]/%/.lean}" security/Definitions/**/*.lean)
    ;;
  --core|--rounds)
    modules=("${implementation[@]}")
    files=(verity/**/*.lean)
    if [[ "$1" == --rounds ]]; then
      modules+=("${reference[@]}" "${roundExamples[@]}")
      files+=("${reference[@]/%/.lean}" "${matrix[@]/%/.lean}" evidence/Examples/Rounds/*.lean)
      executable=("${modules[@]}")
    fi
    ;;
  --review|--security)
    modules=("${implementation[@]}" "${claims[@]}" "${workloads[@]}")
    files=(verity/**/*.lean security/Definitions/**/*.lean security/Properties/**/*.lean
      security/Proofs/*.lean security/Proofs/{Models,Protocols,Complexity,InputComplexity}/*.lean "${transfer[@]/%/.lean}")
    if [[ "$1" == --security ]]; then
      modules+=("${accounting[@]}" "${training[@]}" "${examples[@]}")
      files=(verity/**/*.lean security/**/*.lean)
    fi
    ;;
  --accounting|--proofs|"")
    modules=("${implementation[@]}" "${claims[@]}" "${accounting[@]}" "${reference[@]}" "${comparisons[@]}" "${roundExamples[@]}"
      evidence/Constructions/Subset "${measurements[@]}")
    files=(verity/**/*.lean security/Definitions/*.lean security/Definitions/Protocols/*.lean
      security/Definitions/Models/Hardware.lean security/Properties/**/*.lean security/Proofs/*.lean
      security/Proofs/Models/Hardware.lean security/Proofs/{Protocols,Complexity,InputComplexity}/*.lean security/Proofs/Accounting/**/*.lean security/Proofs/Transfer/*.lean
      evidence/Constructions/*.lean evidence/Constructions/Flock/Frames.lean
      evidence/Reference/*.lean evidence/Proofs/Reference/*.lean evidence/Examples/{Agreement,Accounting}.lean evidence/Examples/{Matrix,Rounds}/*.lean evidence/Proofs/Accounting/*.lean)
    if [[ "${1:-}" != --accounting ]]; then
      modules+=("${workloads[@]}" "${training[@]}" "${examples[@]}" "${studies[@]}" "${flockMath[@]}" "${flockProofs[@]}")
      files=(verity/**/*.lean security/**/*.lean evidence/Constructions/*.lean evidence/Constructions/Flock/Frames.lean
        evidence/Foundations.lean evidence/Constructions/Flows/*.lean evidence/Reference/*.lean evidence/Examples/**/*.lean evidence/Proofs/**/*.lean "${flockMath[@]/%/.lean}")
    fi
    if [[ $# == 0 ]]; then executable=("${implementation[@]}" "${reference[@]}" "${roundExamples[@]}"); fi
    ;;
  --legacy)
    executable=("${implementation[@]}" "${matrix[@]}"
      evidence/legacy/{Spec,Composition,Verity,Sharing,SPOT,Local,Runtime,Laws,SharingProofs,SPOTProofs,Recursion,Attestation,PoUS,PoUB}
      evidence/legacy/Constructions/Recursion evidence/legacy/Examples/{Matrix/Period,Integrated})
    modules=("${executable[@]}" "${claims[@]}" evidence/legacy/Constructions/Flock/{Protocol,Properties,Proofs}
      evidence/legacy/Examples/{Exchange,SPOT,Shared,Composition})
    files=(verity/**/*.lean "${matrix[@]/%/.lean}" "${claims[@]/%/.lean}" evidence/legacy/**/*.lean)
    ;;
  *) echo "Unknown check: $1" >&2; exit 2 ;;
esac
# The argument lane sits on top of Core: the generic argument properties,
# the relation for one circuit against commitments, and SPOT over it.
argument=(security/Definitions/Argument security/Definitions/Protocols/{Circuit,Sampled,Layout})
relation=(security/Proofs/{Argument,Counting} security/Proofs/Protocols/{Circuit,Reference,Sampled})
# An argument's run is its graph executed against any handler.
execution=(security/Properties/Argument security/Proofs/Protocols/{Indexed,Strategy})
# The numbered loop is private to the proofs. The bridge reads a graph's
# execution through it, and Flock's turns are its first instance.
bridge=(evidence/Proofs/Reference/{Bridge,Handler,Helpers})
turns=(constructions/Flock/Rounds evidence/Reference/Flock/Rounds evidence/Reference/Flock/Play)
sampled=(security/Proofs/Protocols/SPOT/{Extracted,Sound,Layout})
instances=(evidence/Examples/{Circuit,SpotArgument,SpotHiding})
case "${1:-}" in
  --definitions) modules+=("${argument[@]}") ;;
  --review) modules+=("${argument[@]}" "${execution[@]}" "${relation[@]}") ;;
  --security) modules+=("${argument[@]}" "${execution[@]}" "${relation[@]}" "${sampled[@]}") ;;
  --accounting) modules+=("${argument[@]}" "${execution[@]}" "${relation[@]}" "${sampled[@]}" "${instances[@]}"
      "${bridge[@]}" "${turns[@]}")
    files+=("${sampled[@]/%/.lean}" "${instances[@]/%/.lean}" "${turns[@]/%/.lean}") ;;
  --proofs|"") modules+=("${argument[@]}" "${execution[@]}" "${relation[@]}" "${sampled[@]}" "${instances[@]}"
      "${bridge[@]}" "${turns[@]}")
    files+=("${turns[@]/%/.lean}") ;;
esac
diff -u <(printf '%s\n' "${files[@]}" | sort) <(printf '%s.lean\n' "${modules[@]}" | sort)
sources=()
if [[ "${1:-}" == --flock-plain-run || "${1:-}" == --flock-plain-e2e ]]; then
  # The field, interpolation and Merkle operations come from the deployed libraries.
  flockDependency() {
    local root=$1 module
    shift
    for module in "$@"; do
      mkdir -p "$work/$(dirname "$module")"
      (cd "$root" && lean -j1 -o "$work/$module.olean" -c "$work/$module.c" "$module.lean")
      sources+=("$work/$module.c")
    done
  }
  flockDependency ../verity/circuits/base Base/{Field,Hash,Bytes}
  flockDependency ../verity/commitments/lean Commitments/Hm96
  flockDependency ../verity/protocols/proof/flock/verifier Flock/{Bytes,Hash,Hm96,Merkle,Schedule,Transcript,Proof,Piop}
fi
declare -A native=()
for f in "${executable[@]}"; do native[$f]=1; done
for f in "${modules[@]}"; do
  mkdir -p "$work/$(dirname "$f")"
  emit=()
  if [[ -n "${native[$f]:-}" ]]; then
    emit=(-c "$work/$f.c")
    sources+=("$work/$f.c")
  fi
  lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true -o "$work/$f.olean" "${emit[@]}" "$f.lean"
  if [[ "${1:-}" != --review ]]; then echo "Checked $f.lean"; fi
done

# Check the transitive imports, including modules used only in proofs.
if [[ -f "$work/security/Proofs/Examples/Transfer/Declared.olean" ]]; then
  lean -j1 -DwarningAsError=true --stdin <<'LEAN'
import security.Proofs.Examples.Transfer.Declared
import Lean.Elab.BuiltinCommand
open Lean
run_elab do
  let modules := (← getEnv).header.modules
  for name in [`security.Definitions.Task, `security.Definitions.Transfer, `security.Definitions.Cost,
      `security.Proofs.Examples.Transfer.ReadParity, `security.Proofs.Examples.Transfer.TwoMulTransfer] do
    if modules.any (·.module == name) then
      throwError "Declared-function proofs depend on {name}"
LEAN
fi

# Ask Lean for the theorem dependencies in every module we just built.
./audit.sh "${modules[@]//\//.}"

if [[ "${1:-}" == --core || "${1:-}" == --rounds ]]; then
  LEAN_NUM_THREADS=1 leanchecker -v verity
  if [[ "$1" == --rounds ]]; then LEAN_NUM_THREADS=1 leanchecker -v evidence.Examples.Rounds; fi
fi
if [[ "${1:-}" == --definitions || "${1:-}" == --review || "${1:-}" == --accounting || "${1:-}" == --security ]]; then exit 0; fi
if [[ $# == 0 || "$1" == --proofs ]]; then
  for f in evidence/{adaptive,scaling}.lean; do
    lean -j1 -DwarningAsError=true --stdin < "$f"
  done
  if [[ "${TRAINING_PAGE:-0}" == 1 ]]; then
    node evidence/check-training.cjs
    lean -j1 -DwarningAsError=true --stdin < evidence/weights.lean > "$work/weights.json"
    cmp evidence/weights.json "$work/weights.json"
    python3 evidence/check-weights.py < "$work/weights.json"
  fi
fi
if [[ "${#sources[@]}" == 0 ]]; then exit 0; fi

# Check the fixed memory challenges through the same party loop.
if [[ $# == 0 ]]; then lean -j1 -DwarningAsError=true --stdin < evidence/memory.lean; fi

# Exercise full periods with Lean's compiled runtime.
leanc -O1 -o "$work/period" "${sources[@]}"
if [[ "${1:-}" == --flock-plain-e2e ]]; then
  "$work/period" --full
else
  "$work/period"
fi
