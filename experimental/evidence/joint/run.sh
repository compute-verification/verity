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
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
compile() {
  mkdir -p "$work/$(dirname "$1")"
  lean -j1 -DwarningAsError=true -o "$work/$1.olean" -c "$work/$1.c" "$1.lean"
  leanc -O1 -c "$work/$1.c" -o "$work/$1.o"
}
for m in Protocol Parties SPOT PlainFlock Bytes Frames Circuit Repeat Examples/RoPE Constructions/Subset \
    Words Opening Constructions/Rows Constructions/Flock/Row Devices Traffic Laws Period Policy Examples/Projection \
    Constructions/Link Constructions/Accounting/{Compute,Memory,Network}; do compile "$m"; done
(cd evidence/flock && for m in Connect Rows Fixture; do compile "$m"; done)
(cd evidence/joint && for m in Products Audit Trivial Run; do compile "$m"; done)
d=$ref/verity/protocols
p=$d/accounting/compute/pouw/verifier/lean/pearlplus
m=$d/accounting/memory
{
 awk '/\.c.o.export/ && !/Main.c.o.export/' "$d/proof/spot_flock/verifier/lean/.lake/build/bin/flock-run.rsp" "$d/accounting/network/verifier/lean/.lake/build/bin/network-verifier.rsp" "$m/poub/verifier/lean/.lake/build/bin/poub-difftest.rsp" "$m/pous/verifier/check/.lake/build/bin/"{pous-audit-difftest,pous-setup}.rsp "$p/.lake/build/bin/pouw-pearlplus-cut-difftest.rsp"
 printf '"%s"\n' "$p"/.lake/build/ir/PouwPearlPlus/{Run,Tile}.c.o.export
 printf '"%s"\n' "$ref"/verity/circuits/evaluate/.lake/build/ir/Evaluate/{Act,Fp32,Scalar,GeluErfTable}.c.o.export
} |sort -u >"$work/link.rsp"
mapfile -d "" objects < <(find "$work" -name "*.o" -print0)
leanc "${objects[@]}" @"$work/link.rsp" -o "$work/run"

python3 -B evidence/joint/open.py "$stage/inst-32.bin" "$work"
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
