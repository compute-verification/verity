#!/usr/bin/env bash
# Build and run Flock's interaction as Core rounds. This needs the verifier
# package, so it is separate from check.sh.
#   argument.sh [FIXTURE]                   the recorded session and its refusals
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
for m in verity/protocols/{Message,Encoding,Round} verity/circuits/Description verity/commitments/Commitment \
    verity/runtime/Runtime security/Definitions/Protocols/Circuit \
    verity/protocols/proof/SPOT evidence/Constructions/Subset \
    evidence/Constructions/Flock/{Frames,Rounds,Plain,Session,Statement,Spot}; do
  compile "$m"
done
(cd evidence/flock && compile Reference && compile Argument)
sources=(evidence.Constructions.Flock.{Rounds,Session,Statement,Spot} Reference Argument)
{
  printf 'import %s\n' "${sources[@]}"
  cat <<'LEAN'
import Lean.Util.CollectAxioms
import Lean.Elab.BuiltinCommand
open Lean
run_elab do
  let env ← getEnv
  let modules := #[`evidence.Constructions.Flock.Rounds, `evidence.Constructions.Flock.Session,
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
  --fresh) jobs+=("witness $2" "$2 $3 honest" "$2 $3 substitution:$4:$fixture/stage" "$2 $3 spot:$4") ;;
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
