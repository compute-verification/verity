#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
modules=(rounds/{Round,Composition,Protocols,Recursion,Examples/Composition})
case "${1:-}" in
  --core) ;;
  "")
    modules+=(
      verity/protocols/Message evidence/Examples/Matrix/Pearl
      verity/circuits/{Description,Query} verity/protocols/{policy/Inference,accounting/compute/PoUW}
      verity/circuits/Repeat evidence/Examples/Matrix/Circuit verity/protocols/Encoding
      evidence/Constructions/{Opening,Rows} evidence/Examples/Matrix/{Batch,Memory}
      evidence/Constructions/{Traffic,Link} evidence/Examples/Matrix/Run
      evidence/Constructions/Flock/Frames rounds/Examples/{Matrix,Period})
    diff -u <(printf '%s\n' rounds/*.lean rounds/Examples/*.lean | sort) \
      <(printf '%s.lean\n' "${modules[@]}" | grep '^rounds/' | sort)
    ;;
  *) echo "Usage: bash rounds/check.sh [--core]" >&2; exit 2 ;;
esac
lean --version
for m in "${modules[@]}"; do
  mkdir -p "$work/$(dirname "$m")"
  lean -j1 -DwarningAsError=true -o "$work/$m.olean" "$m.lean"
done
LEAN_NUM_THREADS=1 leanchecker -v rounds
