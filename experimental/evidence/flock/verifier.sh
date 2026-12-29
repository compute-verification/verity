#!/usr/bin/env bash
# Check Flock's verifier as a Core dataflow: build the deployed verifier's modules, compile the
# graph and its equality with the deployed decision, and audit the theorems' dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath ..)
verifier="$ref/verity/protocols/proof/flock/verifier"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$verifier" && lake build Flock.RecVStar Flock.Refusals Flock.ZkServer.Coins Flock.WitnessZk Flock.With.Verify \
  Flock.PortRoots Flock.ZkServer.SessionPlan Flock.Piop:dynlib | tail -1)
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
# The checks that run a prover do the field's arithmetic compiled: interpreted, it takes minutes.
native="-Dinterpreter.prefer_native=true --load-dynlib=$ref/verity/circuits/base/.lake/build/lib/libcore__base_Base.so"
for m in Bytes Schedule Hash Transcript Proof Piop; do
  native+=" --load-dynlib=$verifier/.lake/build/lib/lean/flock__verifier_Flock_$m.so"
done
# One make rule per module, from its imports, so independent modules compile together. The proof package's
# modules (`Proofs.*`) are followed only where they are Mathlib-free: the prover model's pure functions.
rule() {
  local m deps= flags= root=. file=${1//.//}.lean
  [[ -z "${seen[$1]:-}" ]] || return 0
  seen[$1]=1
  if [[ $1 == Proofs.* ]]; then
    root=$ref/security file=$root/$file
    ! grep -qE '^(public )?(meta )?import (all )?Mathlib' "$file" || { echo "$1 imports Mathlib, which this check builds without" >&2; exit 1; }
  fi
  for m in $(sed -nE 's/^(public )?import ((verity|security|evidence|Proofs)\.[^ ]*).*/\2/p' "$file"); do
    deps+=" $work/${m//.//}.olean"
    rule "$m"
  done
  [[ $1 != *.Prover.*Check ]] || flags=$native
  mkdir -p "$work/$(dirname "${1//.//}")"
  printf '%s:%s\n\tlean -R %s -DwarningAsError=true %s -o $@ %s\n' "$work/${1//.//}.olean" "$deps" "$root" "$flags" "$file" >> "$work/rules"
}
declare -A seen
modules=(evidence.Constructions.Flows.{Talk,Loops,Frame} \
evidence.Constructions.Flock.Verifier.{Flow,Carry,Held,Sumchecks,PlainSumchecks,MaskedSumchecks,Variant,Steps,\
SumcheckGraph,Decision,Equal,PlainEqual,MaskedEqual,MerklePath,\
Layout,ProofLayout,OneEncoding,UpTo,LayoutGraph,RecordSteps,RecordGraph,MerkleCheck,Opening,Levels,PlainOpening,MaskedOpening,Positions,QueriesGraph,Settle,Recorded,SettleGraph,LevelEnds,OpeningGraph,Inner,LanePhase,InnerGraph,\
LinkClaims,RingSwitchGraph,FramesGraph,Runs,Work,Totals,Surplus} \
evidence.Constructions.Flock.Prover.{Phases,Reduce,Kinds,ReduceGraph,ReduceCheck,RingSwitch,RingSwitchGraph,RingSwitchCheck,Commit,CommitCheck,CommitAccepts,Open,OpenCheck,OpenSteps,OpenEval,OpenAccepts,Sized,OpenMasked,OpenMaskedGraph,OpenMaskedCheck,Inner,InnerGraph,InnerCheck,Repetition,RepetitionGraph,Session,SessionGraph,SessionCheck})
for m in "${modules[@]}"; do rule "$m"; done
oleans=("${modules[@]//.//}")
oleans=("${oleans[@]/%/.olean}")
make -s -j"$(nproc)" -f "$work/rules" "${oleans[@]/#/$work/}"
bash audit.sh "${modules[@]}"
