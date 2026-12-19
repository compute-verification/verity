#!/usr/bin/env bash
# One session of the vLLM adapter on its configuration's node, from the tree's root under `research run --cwd source`:
# the adapter's CPU suite, the canonical selectors and the plain arm's vLLM cooperative top-k built for the card, the
# selectors tie-checked, the checkpoint staged (a generated one written from its base's config.json and tokenizer files)
# and checked, then run.py (the adapter, both arms served, the epoch closed, the replay and circuit figures). It stops
# at the first step that fails and keeps $RESEARCH_RUN_DIR/out/summary.json: each step's ran, pass, reason, detail and
# seconds.
# Inputs: VERITY_BENCH_VENV (the pinned vLLM's environment), CUDA_HOME and CONFIGURATION (a supported.toml entry),
# required; CC_SHIM (a directory put first on PATH); CHECKPOINT (a checkpoint directory already there, else
# one is staged under CHECKPOINT_STAGE, default /dev/shm, and removed at the end); REQUESTS, PROMPT_TOKENS,
# OUTPUT_TOKENS, EVERY_STEPS.
set -uo pipefail
OUT=${RESEARCH_RUN_DIR:?run under research run}/out; mkdir -p "$OUT"
: "${VERITY_BENCH_VENV:?pass --env VERITY_BENCH_VENV=the pinned vLLM environment}"
: "${CUDA_HOME:?pass --env CUDA_HOME=the CUDA toolkit}"
SYS_PY=$PWD/.venv/bin/python   # the job's uv sync: pytest, no vLLM
. benchmarks/harness/env.sh    # $VENV, CUDA on PATH, the tree on PYTHONPATH
PY=$VENV/bin/python; export PATH=${CC_SHIM:+$CC_SHIM:}$PATH
CACHE=$VENV/cache
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$CACHE/vllm} FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$CACHE} \
  TRTLLM_DG_CACHE_DIR=${TRTLLM_DG_CACHE_DIR:-$CACHE/tensorrt_llm} DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$CACHE/deep_gemm} \
  TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE/triton} PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
helper() { "$SYS_PY" benchmarks/recording_overhead/session.py "$@"; }
CONF=$(helper configuration "${CONFIGURATION:-}") || exit 2
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/verity-session.XXXXXX"); made=("$SCRATCH")
SEL=$SCRATCH/selectors STOCK=$SCRATCH/stock-topk; STEPS=$OUT/steps.jsonl; : > "$STEPS"; CURRENT='' RC='' stagep='' took=''

summary() { helper summary "$STEPS" "$OUT" "$CONF" --current "$CURRENT" ${RC:+--rc "$RC"} "$@"; }
cleanup() { [ -z "$stagep" ] || kill "$stagep" 2>/dev/null; summary --report; rm -rf "${made[@]}"; }
trap cleanup EXIT; trap 'exit 143' TERM INT
step() {  # NAME CMD...: CMD into $OUT/NAME.log, its row recorded (its seconds CMD's own `took` where it sets one, as
  # a step run in the background does); the job stops where it fails
  local name=$1 t0=$SECONDS rc; shift; CURRENT=$name; took=; echo "session: $name"
  "$@" > "$OUT/$name.log" 2>&1; rc=$?
  helper record "$STEPS" "$name" $rc "$OUT/$name.log" "${took:-$((SECONDS - t0))}"; CURRENT=; summary
  [ $rc = 0 ] || exit 1
}
{ echo "venv $VENV"; "$PY" -c 'import vllm, torch, importlib.metadata as m; print("vllm", vllm.__version__, "torch",
  torch.__version__, "flashinfer", m.version("flashinfer-python"))'; nvidia-smi -L; nvidia-smi conf-compute -q; } \
  > "$OUT/node.txt" 2>&1

if [ -z "${CHECKPOINT:-}" ]; then   # staged while the selectors build
  CHECKPOINT=$(mktemp -d "${CHECKPOINT_STAGE:-/dev/shm}/verity-checkpoint.XXXXXX") || exit 2; made+=("$CHECKPOINT")
  "$PY" benchmarks/recording_overhead/session.py stage --took "$SCRATCH/stage.took" "$CHECKPOINT" "$CONF" \
    > "$SCRATCH/stage.log" 2>&1 & stagep=$!
fi
staged() {  # its step's seconds are the staging's own, which ran beside the steps before it
  if [ -z "$stagep" ]; then "$PY" benchmarks/recording_overhead/session.py stage --present "$CHECKPOINT" "$CONF"; return; fi
  local rc; wait "$stagep"; rc=$?; stagep=; took=$(cat "$SCRATCH/stage.took" 2>/dev/null); cat "$SCRATCH/stage.log"
  return "$rc"
}
build_selectors() {  # from the installed vLLM's own sources where it has them, else build_ext.py fetches them: the
  # canonical selectors, and vLLM's own cooperative top-k for the plain arm
  local src; src=$("$PY" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parents[1])')
  [ -f "$src/csrc/libtorch_stable/topk.cu" ] && set -- --src "$src"
  "$PY" adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out "$SEL" "$@" && helper selectors "$SEL/manifest.json" "$CONF" \
    && "$PY" adapters/vllm/serving_kernels/dsa_topk/build_ext.py --stock --out "$STOCK" "$@"
}

step cpu_suite "$SYS_PY" -m pytest -q -p no:cacheprovider tests/adapters/vllm
step build_selectors build_selectors
step selector_ties "$PY" benchmarks/dsa_topk/stress.py ties --out "$OUT/ties" --ext "$SEL"
step stage_checkpoint staged

export VERITY_VLLM_SELECTORS=$SEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CURRENT=run; echo "session: run.py"
"$PY" benchmarks/recording_overhead/session.py serve "$OUT/stages.jsonl" -- --configuration "$CONF" \
  --checkpoint "$CHECKPOINT" --out "$SCRATCH/overhead" --stock-topk "$STOCK" \
  --requests "${REQUESTS:-4}" --concurrency "${REQUESTS:-4}" \
  --prompt-tokens "${PROMPT_TOKENS:-64}" --output-tokens "${OUTPUT_TOKENS:-16}" --every-steps "${EVERY_STEPS:-256}" \
  > "$OUT/run.log" 2>&1
RC=$?; CURRENT=
cp "$SCRATCH"/overhead/{result.json,plain.log,recording.log} "$OUT/" 2>/dev/null
for d in "$SCRATCH"/overhead/store/*/; do
  [ -f "$d/advice" ] && mkdir -p "$OUT/advice" && cp "$d/advice" "$OUT/advice/$(basename "$d")"
done
exit $((RC != 0))
