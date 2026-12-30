#!/usr/bin/env bash
# One locally generated proof pair for the supplied sample. The caller
# owns the directory and the verifier keeps its original challenges. A third
# argument --zk makes the pair masked.
set -euo pipefail
flock=$1
stage=$2
zk=("${@:3}")
server=
trap 'if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi' EXIT
export FC_COINS=tree RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
pin=$(sha512sum stage/circuit.txt | cut -d' ' -f1)
common=(--circuit stage/circuit.txt --tables "$stage/tables")
: >serve.log
"$flock" serve "${zk[@]}" "${common[@]}" --listen 127.0.0.1:0 --out sessions --instances stage/pub-32.bin \
  --pin "$pin" --operator plain-hidden --draw-file sample.json --sessions 1 >serve.log 2>&1 &
server=$!
for _ in {1..120}; do
  address=$(awk '/^SERVING /{print $2; exit}' serve.log)
  [[ -n "$address" ]] && break
  kill -0 "$server" 2>/dev/null || break
  sleep 1
done
[[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]] || { echo "Local verifier failed to start" >&2; exit 1; }
"$flock" prove "${zk[@]}" "${common[@]}" --verifier "$address" --instances "$stage/inst-32.bin" \
  --runs 1 --warm 0 >prove.log 2>&1 || { echo "CPU prover failed" >&2; exit 1; }
wait "$server"
server=
records=(sessions/*/session.json)
[[ ${#records[@]} == 1 && -f "${records[0]}" ]] || { echo "Expected one session" >&2; exit 1; }
ln -s "$(dirname "${records[0]}")" session
