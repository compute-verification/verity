#!/usr/bin/env bash
# Run from experimental/ with the reference Python dependencies installed.
set -euo pipefail
cd "$(dirname "$0")/../.."
ref=$(realpath "${1:?provide a built Verity checkout}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
. evidence/native.sh
for m in Message Exchange/{Schedule,Runtime,Protocols} Semantics/{Protocol,Parties} Bytes \
    Semantics/{Devices,Laws,Period} Traffic Words Constructions/Link Constructions/Accounting/{Compute,Memory,Network}; do
  compile "$m"
done
(cd evidence/accounting && compile Store && compile Run)
link_run
PYTHONPATH="$ref${PYTHONPATH:+:$PYTHONPATH}" python3 -B evidence/accounting/store.py "$work/store"
"$work/run" "$work/store"
