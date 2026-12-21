#!/usr/bin/env bash
# Run from experimental/ with the reference Python dependencies installed.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:?provide a built Verity checkout}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
for m in verity/Message/Basic verity/Exchange/{Schedule,Runtime,Protocols} verity/Semantics/{Protocol,Parties} verity/Message/Bytes \
    verity/Semantics/{Devices,Laws,Period} verity/Constructions/Traffic verity/Message/Words verity/Constructions/Link verity/Constructions/Accounting/{Compute,Memory,Network}; do
  compile "$m"
done
(cd evidence/accounting && compile Store && compile Run)
link_run
PYTHONPATH="$ref${PYTHONPATH:+:$PYTHONPATH}" python3 -B evidence/accounting/store.py "$work/store"
"$work/run" "$work/store"
