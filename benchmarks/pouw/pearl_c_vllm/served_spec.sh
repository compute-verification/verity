#!/usr/bin/env bash
# One honest run of Pearl+'s spec on an epoch the card served (served_spec.py):
#   (a) the run before serving, which this job's own process runs when the engine asks for its salt coin over the two
#       salt pipes (serve-openai --salt-pipes), the verifier's state kept for (c);
#   (b) one epoch served by serve-openai under Pearl+ (--protocols pearl-plus, its sm_90a cubin, the H200 BF16 row's Build
#       of record) on that coin, REQUESTS requests of PROMPT tokens and at most OUTPUTS outputs, under `gpu-lease 1`,
#       retained under pearl/w<k>/, and W written by `served_passes.py retain --window-record`;
#   (c) the run after serving, on the prover's device rebuilt from that epoch and W (Device.of), against (a)'s kept state.
# Before them, off the lease: pouw-pearlplus built, the cubin built (benchmarks/harness/setup/pearl_c_sm90.sh) and the
# row's Build predicted (verity-vllm predict row). Every file but $OUT's goes to a 0700 scratch directory outside the
# run's directory (its passes, salts and state are private), deleted at the end unless KEEP_SCRATCH=1. $OUT gets
# before.json, after.json and report.json: the verdict line and the seconds of (a), (b) and (c).
#   research run --on vy-dc-h200-3 --cwd clone -- bash benchmarks/pouw/pearl_c_vllm/served_spec.sh
set -euo pipefail
TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); cd "$TREE"
SELF=benchmarks/pouw/pearl_c_vllm/served_spec.sh
ROW=llama32-1b__bf16__h200__tp1__b4__i256__o32__mixed__greedy__bi-eager
MODEL=unsloth/Llama-3.2-1B REV=9535bd9b1d1dea6acafbdc4813b728796aeb28da
SCHEME=pearl-plus
PORT=${PORT:-18383} REQUESTS=${REQUESTS:-1} PROMPT=${PROMPT:-16} OUTPUTS=${OUTPUTS:-2} LEASE_MIN=${LEASE_MIN:-20}
export VERITY_BENCH_VENV=${VERITY_BENCH_VENV:-/workspace/cp/venv312} HF_HOME=${HF_HOME:-/workspace/hf} HF_HUB_OFFLINE=1
# shellcheck source=/dev/null
. benchmarks/harness/env.sh
PY=$VENV/bin/python
LEAN=verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus
EXE=$TREE/$LEAN/.lake/build/bin/pouw-pearlplus
say() { echo "SPEC $*"; }
tailof() { tail -n "${2:-5}" "$1" 2> /dev/null | cut -c1-400; }
pearl_setup() {  # in $1, off the lease: pouw-pearlplus built, the card's cubin built and Pearl+'s --protocols-config
  # entry naming it, $1/protocols-config.json
  local S=$1 t KERNEL CUBIN
  t=$(date +%s)
  (cd "$LEAN" && lake build pouw-pearlplus) > "$S/lean-build.log" 2>&1 \
    || { say "SETUP FAILED: lake build pouw-pearlplus: $(tailof "$S/lean-build.log")"; exit 1; }
  say "setup: pouw-pearlplus built in $(( $(date +%s) - t )) s"
  t=$(date +%s)
  ( machine=$RESEARCH_RUN_DIR/inputs/${RESEARCH_MACHINE:-}.toml
    export RESEARCH_RUN_DIR=$S/cubin
    mkdir -p "$RESEARCH_RUN_DIR/inputs" && { [ ! -f "$machine" ] || cp "$machine" "$RESEARCH_RUN_DIR/inputs/"; }
    # shellcheck source=/dev/null
    . benchmarks/harness/setup/pearl_c_sm90.sh && printf '%s\n' "$PEARLC_KERNEL" "$PEARLC_CUBIN" > "$S/cubin.paths" ) \
    > "$S/cubin.log" 2>&1 || { say "SETUP FAILED: pearl_c_sm90.sh: $(tailof "$S/cubin.log")"; exit 1; }
  { read -r KERNEL; read -r CUBIN; } < "$S/cubin.paths"
  "$PY" -c 'import json, sys; print(json.dumps({sys.argv[3]: {"device": "cuda", "kernel": sys.argv[1], "cubin": sys.argv[2]}}))' \
    "$KERNEL" "$CUBIN" "$SCHEME" > "$S/protocols-config.json"
  say "setup: the card's cubin built in $(( $(date +%s) - t )) s (sha256 $(sha256sum "$CUBIN" | cut -c1-16))"
}
if [ "${1:-}" = setup ]; then  # the setup alone, into $2 (benchmarks/lists/served_window.sh, whose serve is Pearl+'s too)
  mkdir -p "$2" && pearl_setup "$2"; exit 0
fi

if [ "${1:-}" = card ]; then  # under the lease: serve-openai under Pearl+ on the job's salt pipes, the load, the stop
  S=$2 D=$2/serve
  (cd adapters/vllm && exec "$PY" -m verity_vllm.pipeline.cli serve-openai --model "$MODEL" --revision "$REV" --out "$D" \
    --port "$PORT" --precision bfloat16 --row-build "$S/predicted" --max-num-seqs "$REQUESTS" \
    --max-model-len $((PROMPT + OUTPUTS)) --window-steps "$OUTPUTS" --window-class "$REQUESTS,$PROMPT,$OUTPUTS" \
    --protocols "$SCHEME" --salt-pipes "$S/private/salt" --protocols-config "$(cat "$S/protocols-config.json")") \
    > "$S/serve.log" 2>&1 &
  server=$!
  up=0
  for _ in $(seq 1 450); do
    grep -q 'SERVE-OPENAI listening' "$S/serve.log" && { up=1; break; }
    kill -0 "$server" 2> /dev/null || break
    sleep 2
  done
  if [ "$up" != 1 ]; then
    kill -INT "$server" 2> /dev/null || true; wait "$server" || true
    say "SERVE FAILED: serve-openai did not listen: $(tailof "$S/serve.log" 8)"; exit 1
  fi
  rc=0
  "$PY" adapters/vllm/tools/served_run/serve_load.py --port "$PORT" --model "$MODEL" --varied "$REQUESTS" --rate 1000 \
    --prompt-range "$PROMPT:$PROMPT" --max-tokens "$OUTPUTS" --seed 1 --out "$S/load.jsonl" > "$S/load.log" 2>&1 || rc=$?
  kill -INT "$server"; s=0; wait "$server" || s=$?
  [ "$rc" = 0 ] || { say "LOAD FAILED (exit $rc): $(tailof "$S/load.log" 3)"; exit 1; }
  [ "$s" = 0 ] || { say "SERVE FAILED: serve-openai's exit $s: $(tailof "$S/serve.log" 8)"; exit 1; }
  exit 0
fi

OUT=${OUT:-${RESEARCH_RUN_DIR:?the run directory}/out}
mkdir -p "$OUT" /workspace/tmp
S=$(mktemp -d -p /workspace/tmp pearlplus-spec.XXXXXX)
chmod 700 "$S"
SALT=
cleanup() {
  [ -z "$SALT" ] || kill "$SALT" 2> /dev/null || true
  if [ "${KEEP_SCRATCH:-0}" = 1 ]; then say "scratch kept at $S"; else rm -rf "$S"; fi
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
export VERITY_PROTOCOLS_CONFIG="{\"private\": \"$S/private\"}" VERITY_RETAIN=host VLLM_BATCH_INVARIANT=1 PEARLC_BF16_ROWS=0
export CARD_SKU=${CARD_SKU:-$("$PY" benchmarks/kernels/machine.py sku)} GPU_LEASE_WHO=${GPU_LEASE_WHO:-pearlplus-spec}
export TORCH_EXTENSIONS_DIR=/workspace/research/cache/torch-extensions TRITON_CACHE_DIR=/workspace/research/cache/triton \
  VLLM_CACHE_ROOT=/workspace/research/cache/vllm NATIVE_COLLECT_BUILD=/workspace/research/cache/jit/nc
mkdir -p "$S/private"

pearl_setup "$S"
t=$(date +%s)
"$PY" -m research data fetch-fixtures --repo "$TREE" --json "$TREE/adapters/vllm/workloads/$ROW.json" > /dev/null
(cd adapters/vllm && "$PY" -m verity_vllm.pipeline.cli predict row --row "$ROW" --out "$S/predicted") > "$S/predict.log" 2>&1 \
  || { say "SETUP FAILED: predict row: $(tailof "$S/predict.log")"; exit 1; }
say "setup: the row's Build of record predicted in $(( $(date +%s) - t )) s"

"$PY" "$TREE/benchmarks/pouw/pearl_c_vllm/served_spec.py" salt --pipes "$S/private/salt" --exe "$EXE" \
  --state "$S/state" --out "$OUT/before.json" > "$S/salt.log" 2>&1 &
SALT=$!
for _ in $(seq 1 300); do [ -p "$S/private/salt/coins" ] && break; kill -0 "$SALT" 2> /dev/null || break; sleep 1; done
[ -p "$S/private/salt/coins" ] || { say "SALT FAILED: the salt pipes were not made: $(tailof "$S/salt.log")"; exit 1; }

t=$(date +%s)
gpu-lease 1 --wait --max-min "$LEASE_MIN" -- bash "$TREE/$SELF" card "$S" || { say "$(tailof "$S/salt.log" 3)"; exit 1; }
served_s=$(( $(date +%s) - t ))
say "$(tailof "$S/salt.log" 1)"
[ -s "$OUT/before.json" ] || { say "SALT FAILED: the engine asked for no salt coin, or the run before serving failed"; exit 1; }
epochs=("$S"/serve/pearl/w*)
[ "${#epochs[@]}" = 1 ] && [ -s "${epochs[0]}/served.json" ] \
  || { say "SERVE FAILED: ${#epochs[@]} retained epochs under serve/pearl/, not one with its served.json"; exit 1; }
E=${epochs[0]} W=$S/serve/pearlplus/${epochs[0]##*/}/registration.json
mkdir -p "${W%/*}"
"$PY" -c 'import json, sys; d = json.load(open(sys.argv[1]))
print("served:", d["passes_with_calls"], "passes with calls of", d["commit_steps"], "steps, ok", d["ok"], d["error"] or "")' \
  "$E/served.json" | sed 's/^/SPEC /'
"$PY" benchmarks/pouw/pearl_c_vllm/served_passes.py retain --passes "$E" --window-record "$W" > "$S/retain.log" 2>&1 \
  || { say "RETAIN FAILED: $(tailof "$S/retain.log" 3)"; exit 1; }
say "$(grep -m1 '^retain ' "$S/retain.log" | cut -c1-300)"

t=$(date +%s)
rc=0
"$PY" benchmarks/pouw/pearl_c_vllm/served_spec.py after --epoch "$E" --w "$W" --exe "$EXE" --state "$S/state" \
  --out "$OUT/after.json" > "$S/after.log" 2>&1 || rc=$?
after_s=$(( $(date +%s) - t ))
verdict=$(grep -m1 '^VERDICT ' "$S/after.log" || echo "VERDICT none: the run after serving ended with exit $rc: $(tailof "$S/after.log" 5)")
say "$verdict"
"$PY" - "$OUT" "$served_s" "$after_s" "$verdict" "$REQUESTS" "$PROMPT" "$OUTPUTS" <<'EOF'
import json, sys
from pathlib import Path
out, served_s, after_s, verdict, requests, prompt, outputs = sys.argv[1:]
before = json.loads((Path(out) / "before.json").read_text())
after = json.loads((Path(out) / "after.json").read_text()) if (Path(out) / "after.json").exists() else {}
doc = {"verdict": verdict, "seconds": {"before": before.get("before_s"), "served": int(served_s), "after": int(after_s),
                                       "after_in_process": after.get("after_s")},
       "load": {"requests": int(requests), "prompt_tokens": int(prompt), "max_output_tokens": int(outputs)},
       "passes": after.get("passes"), "tiles_opened": after.get("tiles_opened"),
       "matmuls_credited": after.get("matmuls_credited"), "after_split": after.get("seconds")}
(Path(out) / "report.json").write_text(json.dumps(doc, indent=1) + "\n")
print("SPEC report:", json.dumps(doc["seconds"]))
EOF
exit "$rc"
