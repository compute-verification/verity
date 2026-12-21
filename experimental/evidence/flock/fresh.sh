#!/usr/bin/env bash
# A single CPU session. Lean chooses the sample before the Rust session starts.
set -euo pipefail
umask 077
verify=$(realpath "${1:?Lean verifier}")
flock=$(realpath "${2:?CPU flock-circuit}")
stage=$(realpath "${3:?plain_hidden stage}")
work=$(mktemp -d)
server=
cleanup() {
  if [[ -n "$server" ]]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT
cd "$work"
mkdir stage
# Only the prover reads the private openings.
for f in program.json partition.json pub-32.bin circuit.txt; do cp "$stage/$f" stage/; done
"$verify" --start "$work"
export FC_COINS=tree RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
pin=$(sha512sum stage/circuit.txt | cut -d' ' -f1)
common=(--circuit stage/circuit.txt --tables "$stage/tables")
: >serve.log
"$flock" serve "${common[@]}" --listen 127.0.0.1:0 --out sessions --instances stage/pub-32.bin \
  --pin "$pin" --operator plain-hidden --draw-file sample.json --sessions 1 >serve.log 2>&1 &
server=$!
for _ in {1..120}; do
  address=$(awk '/^SERVING /{print $2; exit}' serve.log)
  [[ -n "$address" ]] && break
  kill -0 "$server" 2>/dev/null || break
  sleep 1
done
[[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]] || { echo "Local verifier failed to start" >&2; exit 1; }
"$flock" prove "${common[@]}" --verifier "$address" --instances "$stage/inst-32.bin" \
  --runs 1 --warm 0 >prove.log 2>&1 || { echo "CPU prover failed" >&2; exit 1; }
wait "$server"
server=
records=(sessions/*/session.json)
[[ ${#records[@]} == 1 && -f "${records[0]}" ]] || { echo "Expected one session" >&2; exit 1; }
ln -s "$(dirname "${records[0]}")" session
"$verify" --finish "$work"
