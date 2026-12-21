#!/usr/bin/env bash
# A single CPU session. Lean chooses the sample before the Rust session starts.
set -euo pipefail
umask 077
verify=$(realpath "${1:?Lean verifier}")
flock=$(realpath "${2:?CPU flock-circuit}")
stage=$(realpath "${3:?plain_hidden stage}")
work=$(mktemp -d)
session=$(realpath "$(dirname "$0")/session.sh")
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir stage
# Only the prover reads the private openings.
for f in program.json partition.json pub-32.bin circuit.txt; do cp "$stage/$f" stage/; done
"$verify" --start "$work"
bash "$session" "$flock" "$stage"
"$verify" --finish "$work"
