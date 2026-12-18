#!/usr/bin/env bash
# GLM-5.3 served on its node at vLLM's serving settings (`run.sh serve`): the checkpoint staged in CHECKPOINT_STAGE
# where the node holds none, the node's cuBLAS device pin, then prod_repro's serve of arm ARM (prod-record-routes: prod, the
# recipe's line, with the step record, each request's ids, the canonical DSA top-k and the route capture), after the arms
# BESIDE_ARMS names, under LOAD, REPS passes, and ARM's first pass of REPLAY_PASS (by default LOAD's) replayed in each of
# REPLAY_MODES (two compiled), then each window REPLAY_MORE names (serve_tax/run.sh);
# last, the tokens each two consecutive served passes of each ARM=PASS of TWICE gave the same prompts. Everything under out/: nvidia-smi.*.txt (confidential
# computing, topology, NVLink), device_pin.json, prod_repro.{txt,json},
# ARM/ (its server's log, routes/), replay-*/, served_twice.json, routes_summary.json, kernel_inventory.json,
# glm52_low_latency_gemm.txt (whether the MTP layer's low-latency GEMM loads its CuTe kernel and which draft linears take
# it), and with ALLREDUCE_ARGS the TP8 all-reduce capture's allreduce/ and allreduce.log. TOPK_EXT=1 builds the canonical
# selectors for the card first (build_ext.log), so the arms on the canonical pass serve canonical-ext (serve_tax.arm_env;
# where the build fails, the canonical pass), and with TOPK_UNITS=1 times every pass at decode and prefill shapes after
# the serve (units-{decode,prefill}/), and with TOPK_SHARE=1 the canonical selectors' added time over the indexer's
# own at GLM-5.3's shapes (share/, benchmarks/dsa_topk/stress.py share). HISTORY=1 then serves the replayed pass's first request under each engine
# history (benchmarks/serve_tax/history.py) into history/; KEEP_PRIVATE=1 copies what the serve kept on the node into
# private/. KV_WRITES=VARIANT,... runs the KV-writes probe (benchmarks/serve_tax/kv_writes.py) into kv_writes/ before
# the serve, and with ARM=none the job serves nothing else. PARTS="NAME:K=V K=V;NAME:..." serves each part in turn
# in place of one serve, on the job's staged checkpoint and selectors, under the job's environment and the part's
# K=V, into NAME/out/ (BESIDE_ARMS separated by commas there). STOCK_ARM names the arm ARM's serving cost is over, served
# before it in the same job, and AGAIN_ARM that arm's second lifetime, the cost's noise floor (prod_repro's --stock and
# --again); without STOCK_ARM the job serves ARM alone and measures no cost unless its lifetimes were switched.
set -uo pipefail
for v in VENV CUDA_HOME LOAD REPS; do
  [ -n "${!v:-}" ] || { echo "serve.sh: no $v: start it with \`adapters/vllm/tools/served_run/run.sh serve\`"; exit 2; }
done
OUT=${RESEARCH_RUN_DIR:?run under research run}/out
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$OUT/serve-job.log"; }
TREE=$PWD ARM=${ARM:-prod-record-routes} REV=aca966e4e02791568aa6a4ced368624b3d897f42 PASS=${REPLAY_PASS:-${LOAD%%=*}@${LOAD#*=}}
[ -z "${REPLAY_MORE:-}" ] || export REPLAY_MORE
export PATH=${CC_SHIM:+$CC_SHIM:}$VENV/bin:$PATH CUDA_HOME VENV
export PYTHONPATH=$TREE:$TREE/adapters/vllm:$TREE/adapters/torch:$TREE/tools/config:$TREE/tools/research/src${PYTHONPATH:+:$PYTHONPATH}
made=()
trap '[ ${#made[@]} = 0 ] || rm -rf "${made[@]}"' EXIT
log "serve of GLM-5.3 from $(git rev-parse HEAD 2>/dev/null || echo "${RESEARCH_SOURCE_SHA:-?}") on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
for q in "conf-compute -q" "topo -m" "nvlink -s"; do nvidia-smi $q > "$OUT/nvidia-smi.${q%% *}.txt" 2>&1; done
# the MTP layer's linears take vLLM's GLM low-latency GEMM where that module plans one for the card, through its CuTe
# kernel where that loads: the card's capability and the kernel's load here, the draft model's linears after the serve
"$VENV/bin/python" -c 'import torch; from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import shape_dynamic_skinny_gemm as k
print("cc", torch.cuda.get_device_capability(0), "cute_skinny_gemm", k.is_available())' > "$OUT/glm52_low_latency_gemm.txt" 2>&1

# the TP8 all-reduce capture needs no checkpoint, so it holds the GPUs while the checkpoint stages
if [ -n "${ALLREDUCE_ARGS:-}" ]; then
  ars=$(mktemp -d "${TMPDIR:-/tmp}/verity-allreduce.XXXXXX") && made+=("$ars")
  (cd tests/adapters/vllm && PATH=$CUDA_HOME/bin:$PATH PYTHONPATH=$PWD:$PYTHONPATH timeout "${ALLREDUCE_MIN:-25}m" \
     "$VENV/bin/python" tests/properties/glm53_tp8_allreduce_capture_gpu.py --out "$OUT/allreduce" --scratch "$ars" \
     $ALLREDUCE_ARGS) > "$OUT/allreduce.log" 2>&1 &
  arp=$!
fi

# the selectors and the device pin need no checkpoint, so they run while it stages
if [ "${TOPK_EXT:-0}" = 1 ]; then
  VERITY_DSA_TOPK_EXT=$(mktemp -d "${VENV%/*}/verity-dsa-topk-ext.XXXXXX") && made+=("$VERITY_DSA_TOPK_EXT")
  "$VENV/bin/python" adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out "$VERITY_DSA_TOPK_EXT" > "$OUT/build_ext.log" 2>&1 &
  extp=$!
fi
pin() { CARD=0 CORES=${CORES:-0} bash adapters/vllm/tools/served_run/device-pin.sh > "$OUT/device_pin.log" 2>&1; }
[ -n "${arp:-}" ] || { pin & pinp=$!; }

if [ -z "${CHECKPOINT:-}" ] && [ -n "${CHECKPOINT_STAGE:-}" ]; then
  H=$(mktemp -d "$CHECKPOINT_STAGE/verity-glm53.XXXXXX") || exit 2
  made+=("$H")
  t=$(date +%s)
  (cd adapters/vllm && WORK=${VENV%/*} HF_HOME=$H HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
     bash ops/pod_bootstrap.sh --cpu --cases GLM53 --out "$OUT/stage") > "$OUT/stage.log" 2>&1 \
    || { log "checkpoint: NOT staged ($(tail -n 1 "$OUT/stage.log" | cut -c1-300))"; exit 3; }
  CHECKPOINT=$H/hub/models--zai-org--GLM-5.3/snapshots/$REV
  log "checkpoint: staged in $H and every shard's sha256 the pin's, $(du -sh "$H" | cut -f1) in $(( $(date +%s) - t )) s"
fi
[ -z "${CHECKPOINT:-}" ] || export CHECKPOINT
[ -z "${arp:-}" ] || { wait "$arp"; log "all-reduce capture: exit $? $(tail -n 1 "$OUT/allreduce.log" | cut -c1-300)"; }
[ -n "${pinp:-}" ] || { pin & pinp=$!; }
PRIVATE=${PRIVATE:-$(mktemp -d "${CHECKPOINT_STAGE:-${TMPDIR:-/tmp}}/verity-serve-private.XXXXXX")} && made+=("$PRIVATE")
export PRIVATE
if [ -n "${extp:-}" ]; then
  if wait "$extp"; then
    export VERITY_DSA_TOPK_EXT
    log "canonical selectors: built ($(tail -n 1 "$OUT/build_ext.log" | cut -c1-200))"
  else
    log "canonical selectors: NOT built, the canonical pass serves ($(tail -n 1 "$OUT/build_ext.log" | cut -c1-300))"
    unset VERITY_DSA_TOPK_EXT
  fi
fi

wait "$pinp" \
  && log "device pin: $(tail -n 1 "$OUT/device_pin.log" | cut -c1-200)" \
  || log "device pin: refused ($(grep -m1 -E 'Error|refused|Unmodelled' "$OUT/device_pin.log" | cut -c1-300))"
if [ -n "${KV_WRITES:-}" ]; then
  PYTHONHASHSEED=0 "$VENV/bin/python" benchmarks/serve_tax/kv_writes.py --checkpoint "$CHECKPOINT" --tp 8 \
    --variants "$KV_WRITES" --private "$PRIVATE/kv_writes" --out "$OUT/kv_writes" > "$OUT/kv_writes.log" 2>&1
  log "kv writes: exit $? $(tail -n 1 "$OUT/kv_writes.log" | cut -c1-400)"
  [ "$ARM" != none ] || exit 0
fi
if [ -n "${PARTS:-}" ]; then
  IFS=';' read -ra parts <<< "$PARTS"
  rc=0
  for part in "${parts[@]}"; do
    name=${part%%:*} name=${name// /}
    read -ra kv <<< "${part#*:}"
    mkdir -p "$OUT/$name" "$PRIVATE/$name"
    env "${kv[@]}" PARTS= KV_WRITES= ALLREDUCE_ARGS= TOPK_EXT=0 CHECKPOINT="$CHECKPOINT" PRIVATE="$PRIVATE/$name" \
      RESEARCH_RUN_DIR="$OUT/$name" bash "$0"
    r=$?
    log "part $name (${part#*:}): exit $r"
    [ "$r" = 0 ] || rc=$r
  done
  exit $rc
fi

# a cold engine on a card whose kernels it compiles and captures first comes up in tens of minutes
export STARTUP_S=${STARTUP_S:-3600}
# a Slurm job ends at its own time: the arm starts no pass the replay would then have no time for
[ -z "${SLURM_JOB_END_TIME:-}" ] || STOP_AT=${STOP_AT:-$(date -u -d "@$((SLURM_JOB_END_TIME - ${REPLAY_MIN:-40} * 60))" +%FT%TZ)}
REPLAY_MODES=${REPLAY_MODES:-compiled compiled} setsid bash benchmarks/prod_repro/run.sh --client vllm-bench --model glm53 \
  --stock "${STOCK_ARM:-none}" ${STOCK_ARM:+--again "${AGAIN_ARM:-none}"} \
  --arms "${BESIDE_ARMS:+${BESIDE_ARMS//,/ } }${STOCK_ARM:+$STOCK_ARM }${AGAIN_ARM:+$AGAIN_ARM }$ARM" --ours "$ARM" --load "$LOAD" --pass-prompts "${LOAD%%=*}=${PASS_PROMPTS:-4}" \
  --reps "$REPS" --replay "$PASS" ${STOP_AT:+--stop-at "$STOP_AT"} > "$OUT/prod_repro.log" 2>&1 &
pr=$!
# research run gives a command 10 min less than its Slurm job and 20 s from SIGTERM to SIGKILL: prod_repro's group (its
# server or replay) is stopped first, with the time its report, the served-twice reading and the summary take
if [ -n "${SLURM_JOB_END_TIME:-}" ]; then
  ( sleep $((SLURM_JOB_END_TIME - ${END_MARGIN_MIN:-15} * 60 - $(date +%s))); kill -TERM -- "-$pr" ) 2>/dev/null &
  watch=$!
fi
trap 'kill -TERM -- "-$pr"' TERM
wait $pr; rc=$?
while kill -0 "$pr" 2>/dev/null; do wait $pr; rc=$?; done
[ -z "${watch:-}" ] || kill "$watch" 2>/dev/null
log "prod_repro exit $rc: $(tail -n 1 "$OUT/prod_repro.log" | cut -c1-300)"
if [ "${HISTORY:-0}" = 1 ]; then
  left=$(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 7200 ))} - ${END_MARGIN_MIN:-15} * 60 - $(date +%s) ))
  if [ "$left" -gt $(( ${HISTORY_MIN:-25} * 60 )) ]; then
    PYTHONHASHSEED=0 timeout "$left" "$VENV/bin/python" benchmarks/serve_tax/history.py --arm-dir "$OUT/$ARM" --load "$PASS" \
      --checkpoint "$CHECKPOINT" --tp 8 --private "$PRIVATE/history" --out "$OUT/history" > "$OUT/history.log" 2>&1
    log "history: exit $? $(tail -n 1 "$OUT/history.log" | cut -c1-400)"
  else
    log "history: not run, $left s left"
  fi
fi
[ "${KEEP_PRIVATE:-0}" != 1 ] || { cp -a "$PRIVATE" "$OUT/private" && log "private: kept in out/private, $(du -sh "$OUT/private" | cut -f1)"; }
# each rep against the next: rep 1 runs on a cold prefix cache and the later ones on the cache it filled
# TWICE: each ARM=PASS so compared, ours's replayed pass unless given
for item in ${TWICE:-$ARM=$PASS}; do
  a=${item%%=*} p=${item#*=}
  for ((r = 1; r < REPS; r++)); do
    t=served_twice$([ "$a=$p" = "$ARM=$PASS" ] || echo ".$a.${p//@/-}")$([ "$r" = 1 ] || echo ".rep$r-$((r + 1))")
    "$VENV/bin/python" benchmarks/prod_repro/prod_repro.py twice "$OUT/$a" --load "$p" --reps "$r" "$((r + 1))" > "$OUT/$t.json" 2> "$OUT/$t.err"
    log "served twice, $a $p reps $r and $((r + 1)): exit $? $(python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); print({k: r[k] for k in ("shared_prompts", "tokens", "requests_differing", "tokens_differing", "prompt_at_most_2048", "prompt_over_2048")})' "$OUT/$t.json" 2>/dev/null || tail -n 1 "$OUT/$t.err")"
  done
done
"$VENV/bin/python" benchmarks/route_capture/routes.py summary "$OUT/$ARM/server/routes" > "$OUT/routes_summary.json" 2> "$OUT/routes_summary.err" \
  || log "routes: no summary ($(tail -n 1 "$OUT/routes_summary.err" | cut -c1-200))"
"$VENV/bin/python" benchmarks/route_capture/routes.py inventory "$OUT/$ARM/server" > "$OUT/kernel_inventory.json" 2> "$OUT/kernel_inventory.err" \
  || log "kernel inventory: none ($(tail -n 1 "$OUT/kernel_inventory.err" | cut -c1-200))"
"$VENV/bin/python" -c 'import json, sys
for rank, r in json.load(open(sys.argv[1]))["ranks"].items():
    draft = {g.get("pattern"): (g.get("kernels") or {}).get("quant_method", {}).get("type")
             for g in (r.get("drafter") or {}).get("kernels", []) if g.get("pattern", "").endswith(("qkv_a_proj", "q_b_proj"))}
    print("rank", rank, "cute_skinny_gemm", (r.get("selections") or {}).get("cute_skinny_gemm"), "draft linears", draft)' \
  "$OUT/kernel_inventory.json" >> "$OUT/glm52_low_latency_gemm.txt" 2>&1
log "MTP low-latency GEMM: $(tr '\n' ' ' < "$OUT/glm52_low_latency_gemm.txt" | cut -c1-400)"
if [ -n "${VERITY_DSA_TOPK_EXT:-}" ] && [ "${TOPK_UNITS:-0}" = 1 ]; then
  for shapes in decode prefill; do
    left=$(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 3600 ))} - 12 * 60 - $(date +%s) ))
    [ "$left" -gt 60 ] || { log "top-k units $shapes: no time left"; break; }
    CUDA_VISIBLE_DEVICES=0 timeout "$left" "$VENV/bin/python" benchmarks/dsa_topk/stress.py units --shapes "$shapes" \
      --ext "$VERITY_DSA_TOPK_EXT" --out "$OUT/units-$shapes" > "$OUT/units-$shapes.log" 2>&1
    log "top-k units $shapes: exit $? $(tail -n 1 "$OUT/units-$shapes.log" | cut -c1-300)"
  done
fi
if [ -n "${VERITY_DSA_TOPK_EXT:-}" ] && [ "${TOPK_SHARE:-0}" = 1 ]; then
  left=$(( ${SLURM_JOB_END_TIME:-$(( $(date +%s) + 3600 ))} - 12 * 60 - $(date +%s) ))
  CUDA_VISIBLE_DEVICES=0 timeout "$left" "$VENV/bin/python" benchmarks/dsa_topk/stress.py share --variants ext \
    --ext "$VERITY_DSA_TOPK_EXT" --out "$OUT/share" > "$OUT/share.log" 2>&1
  log "top-k share: exit $? $(tail -n 1 "$OUT/share.log" | cut -c1-300)"
fi
[ -z "${FLASHINFER_WORKSPACE_BASE:-}" ] || log "kernel caches: $(du -sh "$FLASHINFER_WORKSPACE_BASE" 2>/dev/null | cut -f1) in $FLASHINFER_WORKSPACE_BASE"
exit $rc
