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
  Flock.PortRoots Flock.ZkServer.SessionPlan | tail -1)
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
check() {
  local m
  for m in $(sed -n 's/^import \(\(verity\|security\|evidence\)\.[^ ]*\).*/\1/p' "${1//.//}.lean"); do
    [[ -f "$work/${m//.//}.olean" ]] || check "$m"
  done
  mkdir -p "$work/$(dirname "${1//.//}")"
  lean -DwarningAsError=true -o "$work/${1//.//}.olean" "${1//.//}.lean"
}
modules=(evidence.Constructions.Flock.Verifier.{Flow,Variant,Steps,Decision,Equal,PlainEqual,MaskedEqual,MerklePath})
for m in "${modules[@]}"; do check "$m"; done
bash audit.sh "${modules[@]}"
