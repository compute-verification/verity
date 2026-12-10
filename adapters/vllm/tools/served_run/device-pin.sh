#!/usr/bin/env bash
# This node's cuBLAS device pin, probed on its card under its lease (`run.sh device-pin`): out/device_pin.json. On a node
# with no gpu-lease (a Slurm node) it probes card CARD of the job's own.
set -euo pipefail
for v in CARD CORES VENV; do
  [ -n "${!v:-}" ] || { echo "device-pin.sh: no $v: start it with \`adapters/vllm/tools/served_run/run.sh device-pin\`"; exit 2; }
done
OUT=${RESEARCH_RUN_DIR:?run under research run}/out
mkdir -p "$OUT"
TREE=$PWD
cd adapters/vllm
lease=(gpu-lease 1 --on "$CARD" --cores "$CORES" --max-min 30 --mem-gb 32 --)
command -v gpu-lease > /dev/null || { lease=(env CUDA_VISIBLE_DEVICES="$CARD"); [ -z "${CUDA_VISIBLE_DEVICES:-}" ] \
  || lease=(env CUDA_VISIBLE_DEVICES="$(cut -d, -f$((CARD + 1)) <<< "$CUDA_VISIBLE_DEVICES")"); }
PYTHONPATH=$TREE:$TREE/adapters/vllm:$TREE/adapters/torch:$TREE/tools/config:$TREE/tools/research/src \
  "${lease[@]}" \
  "$VENV/bin/python" -m verity_vllm.pipeline.cli device-pin probe ${LIKE:+--like "$LIKE"} --out "$OUT/device_pin.json" \
  --evidence "${RESEARCH_RUN_ID:?}"
