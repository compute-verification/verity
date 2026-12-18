#!/usr/bin/env bash
# The encoded stack on one GPU of node 1 (cwd = the source tree): builds paged.cu (kv.cu's paged attention, append and
# gather) at the stack's codec (KV_FIELD, default 1024, masked, FOLD6 on, 32 query heads) outside the lease, then under
# one gpu-lease 1 --wait --max-min MAXMIN (default 20) MODE's job. Results go to $RESEARCH_RUN_DIR/out.
#
#   research run --queue --on vy-nebius-1 --gpus 1 --max-min 30 --project verity --source . --cwd source \
#     --campaign resource-accounting --declared-output 'out/*' --env GPU_LEASE_WHO=ra-vllm-encoded-stack \
#     --env QUEUED=1 --env MODE=paged -- bash benchmarks/vllm_encoded/stack.sh
#
# Under the queue (QUEUED=1) the GPU is leased around the whole job and gpu-lease is skipped.
# MODE=paged runs paged_gate.py (ARGS passes through), MODE=splits paged_splits.py (paged.cu's kernels timed), MODE=window
# window_gate.py (pg_window's gate and its cost a decode step at the 8B's pool), MODE=rekey rekey_gate.py (pg_rekey's gate
# and its rate alone and beside a GEMM).
set -uxo pipefail
export O=${RESEARCH_RUN_DIR:?}/out; mkdir -p "$O"
WORK=${WORK:-/workspace/pouw/mvp-e2e}; PY=$WORK/venv312/bin/python
[ -x "$PY" ] || { echo "no python at $PY"; exit 3; }
CUDA_HOME=$(python3 benchmarks/kernels/machine.py toolkit 13.0) || { echo "no CUDA 13.0 (machine.py, above)"; exit 3; }
export CUDA_HOME PATH=$CUDA_HOME/bin:$WORK/venv312/bin:$PATH
VE=benchmarks/vllm_encoded
B=$(mktemp -d /tmp/vllm-stack.XXXXXX); trap 'rm -rf "$B"' EXIT
GENCODE=$(python3 benchmarks/kernels/machine.py gencode "$(python3 benchmarks/kernels/machine.py arch)") ||
  { echo "no build target: the run's machine's record names no card with an architecture file (machine.py, above)"; exit 4; }
CU=(-O3 -gencode "$GENCODE" -std=c++17 -Xcompiler -fPIC -shared -Xptxas -v)
F=${KV_FIELD:-1024}
KVDEFS=(-DKV_FIELD="$F" -DKV_MASK="${KV_MASK:-1}" -DKV_FOLD6="${KV_FOLD6:-1}" -DKV_QHEADS=32)
{ nvcc --version; echo "flags: ${CU[*]} paged ${KVDEFS[*]}"; } > "$O/build.txt"
nvcc "${CU[@]}" "${KVDEFS[@]}" -o "$B/paged.so" verity/protocols/accounting/memory/poub/prover/word_codec/paged.cu > "$O/paged.ptxas" 2>&1 || { tail -30 "$O/paged.ptxas"; exit 4; }
wait
for so in "$O"/*.ptxas; do lib=$(basename "$so" .ptxas); [ -e "$B/$lib.so" ] || { tail -40 "$so"; exit 4; }; done
sha256sum verity/protocols/accounting/memory/poub/prover/word_codec/paged.cu verity/protocols/accounting/memory/poub/prover/word_codec/kv.cu "$B"/*.so >> "$O/build.txt"
mkdir "$B/sass" && cuobjdump -sass "$B/paged.so" | awk -v d="$B/sass" '/Function :/{f = d "/" $3} f {print > f}'
(cd "$B/sass" && md5sum -- *) > "$O/paged-sass.txt"
LEASE=(gpu-lease 1 --wait ${GPU:+--on "$GPU"} --max-min "${MAXMIN:-20}" --)
[ "${QUEUED:-0}" = 1 ] && LEASE=()
case ${MODE:-paged} in
  paged)
    # shellcheck disable=SC2086
    "${LEASE[@]}" "$PY" $VE/paged_gate.py --lib "p$F=$B/paged.so" --out "$O" ${ARGS:-} ;;
  splits)
    # shellcheck disable=SC2086
    "${LEASE[@]}" "$PY" $VE/paged_splits.py --lib "p$F=$B/paged.so" --out "$O" ${ARGS:-} ;;
  window)
    # shellcheck disable=SC2086
    "${LEASE[@]}" "$PY" $VE/window_gate.py --lib "p$F=$B/paged.so" --out "$O" ${ARGS:-} ;;
  rekey)
    # shellcheck disable=SC2086
    "${LEASE[@]}" "$PY" $VE/rekey_gate.py --lib "p$F=$B/paged.so" --out "$O" ${ARGS:-} ;;
  *) echo "unknown MODE ${MODE}"; exit 2 ;;
esac
