#!/usr/bin/env bash
# Build and run Flock's interaction as Core rounds. This needs the verifier
# package, so it is separate from check.sh.
#   argument.sh [FIXTURE]                   the recorded session and its refusals, and the
#     two-stage protocol without a proof of a child: its layout and its refusals
#   argument.sh [FIXTURE] --two-stage FLOCK   also two-stage SPOT on fresh openings, with four
#     proofs of children from FLOCK, the CPU build of flock-circuit
#   argument.sh [FIXTURE] --witness STAGE   also the pinned relation on known openings
#   argument.sh [FIXTURE] --fresh STAGE SESSION OTHER   also the relation on STAGE's openings,
#     and two sessions over STAGE's public files: SESSION, honest and against
#     substitutions, and OTHER, a proof of other blocks offered in its place
#   argument.sh --zk STAGE FLOCK   the masked profile, with no fixture: fresh sessions over STAGE,
#     a private stage of plain_hidden.py, from FLOCK, the CPU build of flock-circuit. The honest
#     run, every kind of masked message changed, other coins, samples and statements, and a plain
#     proof of the same sample for the masked verifier and the reverse.
#     Then two-stage SPOT with four masked proofs of children
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath ..)
verifier="$ref/verity/protocols/proof/flock/verifier"
fixture="$ref/tests/verity/protocols/proof/flock/prover/fixtures/plain-tree"
if [[ $# -gt 0 && "$1" != --* ]]; then fixture=$(realpath "$1"); shift; fi
usage() { sed -n '2,/^set /p' "$0" | sed '$d' >&2; exit 2; }
case "${1:-}" in
  "") [[ $# == 0 ]] || usage ;;
  --two-stage|--witness) [[ $# == 2 ]] || usage ;;
  --zk) [[ $# == 3 ]] || usage ;;
  --fresh) [[ $# == 4 ]] || usage ;;
  *) echo "Unknown option: $1" >&2; usage ;;
esac
[[ "${1:-}" == --zk || -f "$fixture/session/session.json" ]] || {
  echo "No session at $fixture. Fetch it with: research data fetch-fixtures ${fixture#"$ref/"}" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$verifier" && lake build Flock.RecVStar:c.o.export Flock.Refusals:c.o.export Flock.ZkServer.Coins:c.o.export \
  Flock.WitnessZk:c.o.export Flock.With.Verify:c.o.export Flock.PortRoots:c.o.export Flock.ZkServer.SessionPlan:c.o.export | tail -1)
. evidence/native.sh
# What the executable links, in import order: Core's modules, then the lane's.
lane=(constructions/Flock/{Rounds,Session,Statement,Spot,Masked})
for m in verity/protocols/{Message,Encoding} verity/{Wires,Program,Instruction} verity/protocols/Dataflow verity/circuits/{Description,Partition} \
    verity/runtime/Runtime security/Properties/Argument security/Definitions/Protocols/{Circuit,Layout} \
    verity/protocols/proof/{Sampling,SPOT} \
    evidence/Constructions/{Subset,Flock/Frames} constructions/Flock/Inlined evidence/Constructions/Flock/Plain "${lane[@]}"; do
  compile "$m"
done
(cd evidence/flock && compile Reference && compile Fixture && compile Argument)
# The link to the sampling theorem and what it imports. Lean checks them, and the executable links none.
check() {
  local m
  for m in $(sed -nE 's/^(public )?import ((verity|security|evidence|constructions)\.[^ ]*).*/\2/p' "${1//.//}.lean"); do
    [[ -f "$work/${m//.//}.olean" ]] || check "$m"
  done
  mkdir -p "$work/$(dirname "${1//.//}")"
  lean -j1 -DwarningAsError=true -Dbackward.proofsInPublic=true -o "$work/${1//.//}.olean" "${1//.//}.lean"
}
check constructions.Flock.Binding
check constructions.Flock.Reading
check constructions.Flock.Challenge
# The numbered run the proofs read, and the graphs' execution through it.
check evidence.Reference.Flock.Spot
bash audit.sh "${lane[@]//\//.}" constructions.Flock.{Binding,Reading,Challenge} \
  evidence.Proofs.Reference.Bridge evidence.Reference.Flock.{Rounds,Session,Spot} Reference Argument
link_run Argument
# Four proofs of children for two-stage SPOT over a stage, and its job. A
# third argument --zk makes them masked.
children() {
  local stage=$1 flock=$2 session chain="$work/chain"
  local -a zk=("${@:3}")
  session=$(realpath evidence/flock/session.sh)
  mkdir "$chain"
  "$work/run" stage "$stage" "$chain"
  # One proof of a child: the prover's files from Lean, then one CPU session.
  prove() {
    "$work/run" "$2" "$stage" "$chain" "$3" "$4" "$chain/$1"
    ln -s "$stage/circuit.txt" "$chain/$1/stage/circuit.txt"
    (cd "$chain/$1" && bash "$session" "$flock" stage "${zk[@]}")
  }
  prove a child 5 0
  prove b child 5 1
  prove c child 11 0
  prove d again 5 0
  jobs+=("${zk[*]} two-stage $stage $chain 5 11")
}
# Independent parts in separate processes, at most four at a time.
parts=(honest replies frames coins unbound commitments circuits spot)
jobs=()
if [[ "${1:-}" != --zk ]]; then for p in "${parts[@]}"; do jobs+=("$fixture/stage $fixture/session $p"); done; fi
case "${1:-}" in
  --witness) jobs+=("witness $2") ;;
  --fresh) jobs+=("witness $2" "$2 $3 honest" "$2 $3 substitution:$4:$fixture/stage") ;;
  --zk)
    stage=$(realpath "$2")
    flock=$(realpath "$3")
    session=$(realpath evidence/flock/session.sh)
    units=$(shuf -i 0-31 -n 16 | sort -n | paste -sd,)
    for s in masked again plain; do
      mkdir "$work/$s"
      ln -s "$stage" "$work/$s/stage"
      echo "{\"k\":16,\"law\":\"subset\",\"population\":32,\"units\":[$units]}" >"$work/$s/sample.json"
      if [[ "$s" == plain ]]; then mode=(); else mode=(--zk); fi
      (cd "$work/$s" && bash "$session" "$flock" "$stage" "${mode[@]}")
    done
    for p in masked:{0,1,2,3}:4 spot honest "replies frames" coins unbound "commitments circuits" \
        "replayed:$work/again/session crossed:$work/plain/session"; do
      jobs+=("--zk $stage $work/masked/session $p")
    done
    children "$stage" "$flock" --zk ;;
  --two-stage) children "$fixture/stage" "$(realpath "$2")" ;;
esac
part() {
  local start=$SECONDS
  if "$work/run" $2 >"$work/part.$1" 2>&1; then echo "== $2: passed in $((SECONDS - start)) s" >>"$work/part.$1"
  else echo "== $2: FAILED" >>"$work/part.$1"; return 1; fi
}
pids=()
for i in "${!jobs[@]}"; do
  while (( $(jobs -rp | wc -l) >= 4 )); do wait -n || true; done
  part "$i" "${jobs[$i]}" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
for i in "${!jobs[@]}"; do cat "$work/part.$i"; done
exit "$status"
