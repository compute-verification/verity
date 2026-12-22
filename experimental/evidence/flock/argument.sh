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
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath ..)
verifier="$ref/verity/protocols/proof/flock/verifier"
fixture="$ref/tests/verity/protocols/proof/flock/prover/fixtures/plain-tree"
if [[ $# -gt 0 && "$1" != --* ]]; then fixture=$(realpath "$1"); shift; fi
[[ -f "$fixture/session/session.json" ]] || {
  echo "No session at $fixture. Fetch it with: research data fetch-fixtures ${fixture#"$ref/"}" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$verifier" && lake build Flock.RecVStar:c.o.export Flock.Refusals:c.o.export Flock.ZkServer.Coins:c.o.export \
  Flock.WitnessZk:c.o.export | tail -1)
. evidence/native.sh
for m in verity/protocols/{Message,Encoding,Round} verity/circuits/Description \
    verity/runtime/Runtime security/Proofs/Interact security/Definitions/Protocols/Circuit \
    verity/protocols/proof/SPOT evidence/Constructions/Subset \
    evidence/Constructions/Flock/{Frames,Rounds,Plain,Session,Layout,Statement,Spot}; do
  compile "$m"
done
(cd evidence/flock && compile Reference && compile Argument)
# The link to the sampling theorem and what it imports. Lean checks them, and the executable links none.
check() {
  local m
  for m in $(sed -n 's/^import \(\(verity\|security\|evidence\)\.[^ ]*\).*/\1/p' "${1//.//}.lean"); do
    [[ -f "$work/${m//.//}.olean" ]] || check "$m"
  done
  mkdir -p "$work/$(dirname "${1//.//}")"
  lean -j1 -DwarningAsError=true -o "$work/${1//.//}.olean" "${1//.//}.lean"
}
check evidence.Constructions.Flock.Binding
sources=(evidence.Constructions.Flock.{Rounds,Session,Layout,Binding,Statement,Spot} Reference Argument)
{
  printf 'import %s\n' "${sources[@]}"
  cat <<'LEAN'
import Lean.Util.CollectAxioms
import Lean.Elab.BuiltinCommand
open Lean
run_elab do
  let env ← getEnv
  let modules := #[`evidence.Constructions.Flock.Rounds, `evidence.Constructions.Flock.Session,
    `evidence.Constructions.Flock.Layout, `evidence.Constructions.Flock.Binding,
    `evidence.Constructions.Flock.Statement, `evidence.Constructions.Flock.Spot, `Reference, `Argument]
  let mut count := 0
  for (n,c) in env.constants do
    let some i := env.getModuleIdxFor? n | continue
    unless modules.contains env.header.moduleNames[i.toNat]! do continue
    if c.isAxiom then throwError "Unexpected assumption {n}"
    unless c.isTheorem do continue
    let deps ← collectAxioms n
    unless deps.all (#[`propext, `Quot.sound, `Classical.choice].contains ·) do
      throwError "Unexpected dependency in {n} {deps}"
    count := count + 1
  IO.println s!"Audited {count} theorem declarations from {modules.size} modules"
LEAN
} | lean -j1 -DwarningAsError=true --stdin
link_run Argument
# Independent parts in separate processes, at most four at a time.
parts=(honest replies frames coins unbound commitments circuits spot)
jobs=()
for p in "${parts[@]}"; do jobs+=("$fixture/stage $fixture/session $p"); done
case "${1:-}" in
  --witness) jobs+=("witness $2") ;;
  --fresh) jobs+=("witness $2" "$2 $3 honest" "$2 $3 substitution:$4:$fixture/stage") ;;
  --two-stage)
    flock=$(realpath "$2")
    session=$(realpath evidence/flock/session.sh)
    chain="$work/chain"
    mkdir "$chain"
    "$work/run" stage "$fixture/stage" "$chain"
    # One proof of a child: the prover's files from Lean, then one CPU session.
    prove() {
      "$work/run" "$2" "$fixture/stage" "$chain" "$3" "$4" "$chain/$1"
      ln -s "$fixture/stage/circuit.txt" "$chain/$1/stage/circuit.txt"
      (cd "$chain/$1" && bash "$session" "$flock" stage)
    }
    prove a child 5 0
    prove b child 5 1
    prove c child 11 0
    prove d again 5 0
    jobs+=("two-stage $fixture/stage $chain 5 11") ;;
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
