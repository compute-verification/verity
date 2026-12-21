#!/usr/bin/env bash
# From experimental/ with the reference P2 encoder dependencies installed.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:?built reference checkout}")
flock=$(realpath "${2:?CPU flock-circuit}")
stage=$(realpath "${3:?plain_hidden 32-head stage}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
here=$PWD
# Policy applies to this exact RoPE operator, ordering and partition.
(cd "$stage"; sha512sum -c "$here/evidence/joint/layout.sha512")
. evidence/native.sh
for m in Protocol Parties SPOT PlainFlock Bytes Frames Circuit Growth Repeat Examples/RoPE Constructions/Subset \
    Words Opening Constructions/Rows Constructions/Flock/{Row,Plain} Devices Traffic Laws Period Policy Examples/Projection \
    Constructions/Link Constructions/Accounting/{Compute,Memory,Network}; do compile "$m"; done
(cd evidence/accounting && compile Store)
(cd evidence/flock && for m in Rows Fixture; do compile "$m"; done)
(cd evidence && compile Drive)
(cd evidence/joint && for m in Products Audit Trivial Run; do compile "$m"; done)
link_run
if grep -Eq '/(Runtime/Host|Spot/RunSpec|VStarRecursive/)' "$work/modules"; then
  echo "The joint example imported the previous scheduler" >&2
  exit 1
fi

"$work/run" --rows | python3 -B evidence/joint/open.py "$stage/inst-32.bin" "$work"
PYTHONPATH="$ref${PYTHONPATH:+:$PYTHONPATH}" python3 -B evidence/accounting/store.py "$work/store" "$work/operand"
head -c64 /dev/zero >"$work/prior"
for period in 0 1; do
  dir="$work/$period"
  mkdir -p "$dir/stage"
  for file in circuit.txt program.json partition.json pub-32.bin; do cp "$stage/$file" "$dir/stage/"; done
  cp "$work"/{prior,store,openings} "$dir/"
  "$work/run" --start "$dir" "$period"
  (cd "$dir"; bash "$here/evidence/flock/session.sh" "$flock" "$stage")
  python3 -B evidence/joint/open.py "$stage/inst-32.bin" "$dir" "$dir/sample.json"
  "$work/run" --finish "$dir" "$period"
  cp "$dir/next" "$work/prior"
done
