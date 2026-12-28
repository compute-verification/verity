#!/usr/bin/env bash
# Check the honest prover's stages as Core dataflows: build the deployed verifier's modules, compile the stages with
# the verifier's modules they read, and audit the theorems' dependencies.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
ref=$(realpath ..)
verifier="$ref/verity/protocols/proof/flock/verifier"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(cd "$verifier" && lake build Flock.RecVStar Flock.Refusals Flock.ZkServer.Coins Flock.WitnessZk Flock.With.Verify \
  Flock.PortRoots Flock.ZkServer.SessionPlan | tail -1)
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
rule() {
  local m deps=
  [[ -z "${seen[$1]:-}" ]] || return 0
  seen[$1]=1
  for m in $(sed -n 's/^import \(\(verity\|security\|evidence\)\.[^ ]*\).*/\1/p' "${1//.//}.lean"); do
    deps+=" $work/${m//.//}.olean"
    rule "$m"
  done
  mkdir -p "$work/$(dirname "${1//.//}")"
  printf '%s:%s\n\tlean -DwarningAsError=true -o $@ %s\n' "$work/${1//.//}.olean" "$deps" "${1//.//}.lean" >> "$work/rules"
}
declare -A seen
modules=()
for m in ${PROVER_MODULES:-Stages Reduce ReduceGraph ReduceCheck}; do modules+=("evidence.Constructions.Flock.Prover.$m"); done
for m in "${modules[@]}"; do rule "$m"; done
oleans=("${modules[@]//.//}")
oleans=("${oleans[@]/%/.olean}")
make -s -j"$(nproc)" -f "$work/rules" "${oleans[@]/#/$work/}"
bash audit.sh "${modules[@]}"
