#!/usr/bin/env bash
# One job of the vLLM adapter on its configuration's node, from the tree's root under `research run --cwd source`: the
# phases PHASES names, in order, each in its own process and time box (session.py), over WORK. Phases: cpu (the
# adapter's CPU suite), build (the canonical selectors and the plain arm's vLLM cooperative top-k, reused by digest),
# ties (the selectors tie-checked), checkpoint (staged or reused, and checked), plain, settings, record, close, replay and figures
# (benchmark.py); PHASES unset: all but cpu. A phase reads what an earlier job left in WORK, so a job can run one phase.
# Each phase's row, and each workload's or epoch's, is in $RESEARCH_RUN_DIR/out/summary.json; the last line names the
# first failure. Later phases are skipped except strict CPU figures on completed local serving arms after close or
# replay failure. Inputs: VERITY_BENCH_VENV (the pinned vLLM's environment), CUDA_HOME and CONFIGURATION (a
# supported.toml entry), required; WORK (a directory on the node's shared filesystem kept between jobs; unset,
# everything is the job's and removed); PHASES; WORKLOADS (benchmark.py's list, DATASET[:SPLIT][@C][/E],...; DATASET a
# name or RxPxO); RECORD and PLAIN (the job whose record close, replay and figures read, and whose plain rows figures
# reads; default this job's, never another's); BLOCKS (replay's, I,J or all); TIMEOUTS (phase=minutes,...); CHECKPOINT (a checkpoint
# directory already there); CHECKPOINT_STAGE (where a job with no WORK stages one, default /dev/shm); CC_SHIM (a
# directory put first on PATH).
set -uo pipefail
OUT=${RESEARCH_RUN_DIR:?run under research run}/out; mkdir -p "$OUT"
: "${VERITY_BENCH_VENV:?pass --env VERITY_BENCH_VENV=the pinned vLLM environment}"
: "${CUDA_HOME:?pass --env CUDA_HOME=the CUDA toolkit}"
SYS_PY=$PWD/.venv/bin/python   # the job's uv sync: pytest, no vLLM
. adapters/vllm/ops/env.sh    # $VENV, CUDA on PATH, the tree on PYTHONPATH
PY=$VENV/bin/python; export PATH=${CC_SHIM:+$CC_SHIM:}$PATH
CACHE=$VENV/cache
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$CACHE/vllm} FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$CACHE} \
  TRTLLM_DG_CACHE_DIR=${TRTLLM_DG_CACHE_DIR:-$CACHE/tensorrt_llm} DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$CACHE/deep_gemm} \
  TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE/triton} PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
{ echo "venv $VENV"; "$PY" -c 'import vllm, torch, importlib.metadata as m; print("vllm", vllm.__version__, "torch",
  torch.__version__, "flashinfer", m.version("flashinfer-python"))'; nvidia-smi -L; nvidia-smi conf-compute -q; } \
  > "$OUT/node.txt" 2>&1
# This comparison profile needs repeated workloads and all three serving arms.
exec "$PY" benchmarks/serving/session.py job --out "$OUT" --job "$(basename "$RESEARCH_RUN_DIR")" \
  --resume-every 4 --require-decode-batch --require-paired --require-recorder-pairs \
  --configuration "${CONFIGURATION:-}" --cpu-python "$SYS_PY" --phases "${PHASES:-}" --blocks "${BLOCKS:-0}" \
  --timeouts "${TIMEOUTS:-close=45}" --checkpoint-stage "${CHECKPOINT_STAGE:-/dev/shm}" ${WORK:+--work "$WORK"} \
  --server-metrics "${SERVING_SERVER_METRICS:-off}" --stock-scheduler "${SERVING_STOCK_SCHEDULER:-default}" \
  --prompt-profile "${SERVING_PROMPT_PROFILE:-original}" \
  --window "${SERVING_WINDOW:-}" --response-mode "${SERVING_RESPONSE_MODE:-stream}" \
  --rates "${SERVING_RATES:-}" --rate "${SERVING_RATE:-0}" --timing-seed "${SERVING_TIMING_SEED:-0}" --prefix-policy "${SERVING_PREFIX_POLICY:-isolated}" \
  ${WORKLOADS:+--workloads "$WORKLOADS"} ${RECORD:+--record "$RECORD"} ${PLAIN:+--plain "$PLAIN"} ${CHECKPOINT:+--checkpoint "$CHECKPOINT"}
