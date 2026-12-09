#!/usr/bin/env bash
# One window an H200 served, made into what `run.py remote --apart --served D --out L` reads, on this one machine:
#   serve   Pearl+'s setup off the lease (served_spec.sh setup) and its run before serving, whose salt coin the serve
#           asks for (served_spec.py salt, the verifier's state in L/verifier); then ONE serve-openai under one
#           gpu-lease that is both Pearl+'s epoch and the sealed window (h100_smoke.sh at ROW, with Pearl+'s arm and its
#           --protocols-config entry beside admission's); W retained over the epoch (served_passes.py retain
#           --window-record, chained after nothing) and the window committed into D/v3c-wK/window, its record R
#           chained right after W (CHAIN_CMD, window-commit --previous-record). The window's circuit reads nothing of W.
#   audit   the window's records audit as served_verdicts.sh's v3c_audit runs it, on a local challenger's coins under the
#           deployed key, chained to W alone (records_audit.py --chain W), no negatives, into D/v3c-wK/audit.
#   policy  the inference-only policy's α and Γ read off the window's own division (served_cases.py --from-division).
#   list    benchmarks/lists/run.py remote --apart --served D --out L --config CONFIG.
# `served_window.sh` runs them in order; `served_window.sh STEP BASE` runs one on the BASE an earlier run made.
# BASE (default /workspace/research/served-window/RUN) holds the serve root (D=BASE/serve, its keys and salts in
# BASE/private) and L=BASE/list, outside the run's directory: the audit's cases name its blobs by absolute path, so
# BASE stays where it is and every step runs on the machine that served. AUDIT_MEM_GB, LEAN_WORKERS and STAGE_WORKERS
# bound the audit (default: the machine's memory less 16 GB, one Lean worker, a staging worker per STAGE_WORKER_GB of it
# up to the cores but one), and CONFIG
# the list's configuration (default benchmarks/runs/remote_list.toml).
#   research run --on vy-dc-h200-3 --project verity --source . --cwd source -- bash benchmarks/lists/served_window.sh
set -euo pipefail
TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd "$TREE"
ROW=${ROW:-llama32-1b__bf16__h200__tp1__b4__i256__o32__mixed__greedy__bi-eager}
STEP=${1:-all} BASE=${2:-${BASE:-/workspace/research/served-window/${RESEARCH_RUN_ID:-local}}}
D=$BASE/serve L=$BASE/list
CONFIG=${CONFIG:-benchmarks/runs/remote_list.toml}
LEAN=verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus
FLOCK=verity/protocols/proof/flock/verifier
DESIGN=rate:1/3481648  # h100_smoke.sh's default, which the window is committed under: one proof block sampled
export VERITY_BENCH_VENV=${VERITY_BENCH_VENV:-/workspace/cp/venv312} HF_HOME=${HF_HOME:-/workspace/hf} HF_HUB_OFFLINE=1
# shellcheck source=/dev/null
. benchmarks/harness/env.sh
PY=$VENV/bin/python UV=$TREE/.venv/bin/python
OUT=${OUT:-${RESEARCH_RUN_DIR:?the run directory}/out}
mkdir -p "$OUT"
say() { echo "WINDOW $*"; }
tailof() { tail -n "${2:-5}" "$1" 2> /dev/null | cut -c1-600; }
lap() { say "$1 in $(( $(date +%s) - t0 )) s"; }
SALT=
trap '[ -z "$SALT" ] || kill "$SALT" 2> /dev/null || true' EXIT

the_window() {  # K, VW: the one committed window under D; W: the file of Pearl+'s record of its one epoch
  local found=("$D"/v3c-w*/window) w=("$D"/pearlplus/w*/registration.json)
  [ "${#found[@]}" = 1 ] && [ -s "${found[0]}/registration.json" ] && [ "${#w[@]}" = 1 ] && [ -s "${w[0]}" ] \
    || { say "not one committed window under $D/v3c-w*/window and one W under $D/pearlplus"; exit 1; }
  VW=${found[0]%/window} K=${VW##*/v3c-w} W=${w[0]}
}

serve() {
  mkdir -p "$BASE" "$L" && chmod 700 "$BASE"
  local rc=0
  t0=$(date +%s)
  bash benchmarks/pouw/pearl_c_vllm/served_spec.sh setup "$BASE/pearl"
  lap "setup: Pearl+'s"
  (umask 077; mkdir -p "$BASE/private")
  "$PY" benchmarks/pouw/pearl_c_vllm/served_spec.py salt --pipes "$BASE/private/salt" --exe "$TREE/$LEAN/.lake/build/bin/pouw-pearlplus" \
    --state "$L/verifier" --out "$L/before.json" > "$BASE/salt.log" 2>&1 &
  SALT=$!
  for _ in $(seq 1 300); do [ -p "$BASE/private/salt/coins" ] && break; kill -0 "$SALT" 2> /dev/null || break; sleep 1; done
  [ -p "$BASE/private/salt/coins" ] || { say "SALT FAILED: the salt pipes were not made: $(tailof "$BASE/salt.log")"; exit 1; }
  t0=$(date +%s)
  # W over the serve's one Pearl+ epoch, chained after nothing; its file is what R is chained after
  # shellcheck disable=SC2016
  local chain='set -e; e=("$1"/pearl/w*); [ "${#e[@]}" = 1 ]; w=$1/pearlplus/${e##*/}/registration.json; mkdir -p "${w%/*}"
"$PY" benchmarks/pouw/pearl_c_vllm/served_passes.py retain --passes "$e" --window-record "$w" >&2; echo "$w"'
  SR=$BASE PY=$PY TOOLKIT=${TOOLKIT:-13.0} ROW=$ROW RECORD=0 OUT=$OUT VLLM_BATCH_INVARIANT=1 VERITY_RETAIN=host \
    PEARLC_BF16_ROWS=0 GPU_LEASE_WHO=${GPU_LEASE_WHO:-served-window} SERVE_ARGS="--protocols pearl-plus --salt-pipes $BASE/private/salt" \
    PROTOCOLS_CONFIG="$(cat "$BASE/pearl/protocols-config.json")" CHAIN_CMD=$chain WINDOW_OUT="$D/v3c-w%K/window" \
    bash adapters/vllm/tools/served_run/h100_smoke.sh || rc=$?
  lap "serve, W and the window commit (h100_smoke.sh exit $rc)"
  say "SALT $(tailof "$BASE/salt.log" 1)"
  [ "$rc" = 0 ] || exit "$rc"
  [ -s "$L/before.json" ] && [ -s "$L/verifier/verifier/kept.json" ] \
    || { say "SALT FAILED: the run before serving kept no salt commitment in $L/verifier"; exit 1; }
  the_window
  "$UV" - "$VW/window/registration.json" "$W" <<'EOF'
import json, sys
from verity.commitments import docket_digest as DD
r, w = (json.load(open(f)) for f in sys.argv[1:])
print(f"WINDOW CHAIN window record R names W as its previous: {r.get('previous') == DD.digest(w)}; W names "
      f"{w.get('previous')!r} as its own")
EOF
}

binaries() {  # the audit's prover, Lean verifier, outer prover and flock-tmpl-unit, built as served_verdicts.sh's SPOT step builds them
  local fw=$BASE/flock-work leanb=$TREE/$FLOCK/.lake/build/bin
  TREE=$TREE FLOCK_WORK=$fw bash benchmarks/one_stage/build_sampled_step.sh > "$BASE/build-sampled-step.log" 2>&1 \
    || { say "AUDIT FAILED: build_sampled_step.sh: $(tailof "$BASE/build-sampled-step.log")"; exit 1; }
  BINS=(--bin "$fw/flock-gpu-link/flock/target/release/flock-circuit" --lean "$leanb/verity-verify-proof"
    --zk-server "$leanb/flock-zk-server" --lower "$leanb/flock-lower-check" --tmpl-unit-bin "$fw/lean-bin/flock-tmpl-unit")
}

audit() {
  the_window
  local run mem=${AUDIT_MEM_GB:-$(( $(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo) - 16 ))} rc=0 stages
  stages=${STAGE_WORKERS:-$(( mem / ${STAGE_WORKER_GB:-20} < $(nproc) - 1 ? mem / ${STAGE_WORKER_GB:-20} : $(nproc) - 1 ))}
  # an earlier audit of this window that did not finish is kept beside D, not read as this one's
  [ ! -e "$VW/audit" ] || { mkdir -p "$BASE/stopped" && mv "$VW/audit" "$BASE/stopped/audit.$(date +%s)"; }
  t0=$(date +%s)
  binaries
  lap "audit's binaries built"
  run=$("$UV" -c 'import json, sys; print(next(json.loads(l)["run_root"] for l in open(sys.argv[1]) if l.strip() and json.loads(l)["window"] == int(sys.argv[2])))' \
    "$D/windows.jsonl" "$K")
  git rev-list --first-parent HEAD > "$BASE/main.txt" 2> /dev/null || printf '%s\n' "${RESEARCH_SOURCE_SHA:?no git history and no source sha}" > "$BASE/main.txt"
  t0=$(date +%s)
  env -u PYTHONPATH RAYON_NUM_THREADS="$(nproc)" RUST_MIN_STACK=$((64 << 20)) "$UV" benchmarks/prove_path/records_audit.py audit \
    --window "$VW/window" --sampling-design "$DESIGN" --circuit "$(sha512sum "$VW/window/circuit.json" | cut -c1-128)" --run "$run" \
    --registered "$D/weights_registration.json" --chain "$W" --skip-negatives \
    --lean-workers "${LEAN_WORKERS:-1}" --audit-mem-gb "$mem" --challenger local --deployed-key --main "$BASE/main.txt" \
    --m0-pythonpath "$TREE:$TREE/benchmarks/numerical/python:$TREE/verity/protocols/proof/flock/prover/python:$TREE/adapters/vllm" \
    --stage-workers "$stages" --stage-worker-gb "${STAGE_WORKER_GB:-20}" "${BINS[@]}" --ports "${PORTS:-16}" --out "$VW/audit" > "$BASE/audit.log" 2> "$BASE/audit.err" || rc=$?
  lap "audit (records_audit.py exit $rc, $(nproc) cores, AUDIT_MEM_GB $mem, $stages stage workers)"
  say "$(grep -m1 '^TIE ' "$BASE/audit.log" | cut -c1-600)"
  say "$(grep -m1 '^RECORDS ' "$BASE/audit.log" | cut -c1-3000 || echo "no RECORDS line: $(tailof "$BASE/audit.err" 8)")"
  return "$rc"
}

policy() {  # the policy's α and Γ off the window's division, into L/policy.json
  local rc=0
  t0=$(date +%s)
  "$UV" benchmarks/one_stage/served_cases.py --serve-dir "$D" --private "$BASE/private/division" --from-division \
    > "$BASE/division.log" 2>&1 || rc=$?
  lap "served_cases.py --from-division (exit $rc)"
  grep '^CASE \|^NOT_' "$BASE/division.log" | "$UV" -c 'import json, sys
for x in sys.stdin:
    k, _, v = x.partition(" "); v = json.loads(v); print("WINDOW", k, v["protocol"], v.get("verdict", v.get("reason", ""))[:600])'
  [ "$rc" = 0 ] || exit "$rc"
  cp "$BASE/private/division/inference-only/policy.json" "$L/policy.json"
  say "POLICY $(cat "$L/policy.json")"
}

list() {
  local rc=0
  t0=$(date +%s)
  "$UV" benchmarks/lists/run.py remote --apart --served "$D" --out "$L" --config "$CONFIG" > "$BASE/list.log" 2> "$BASE/list.err" || rc=$?
  lap "the list's run (run.py exit $rc)"
  say "VERDICT $(tail -n 1 "$BASE/list.log" | cut -c1-2000)"
  [ "$rc" = 0 ] || say "$(tailof "$BASE/list.err" 20)"
  cp "$BASE/list.log" "$OUT/" 2> /dev/null || true
  return "$rc"
}

say "machine $(hostname -s): $(nproc) cores, $(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo) GB; BASE $BASE"
[ -x "$UV" ] || uv sync -q --all-packages --extra torch-cpu
case $STEP in
  all) serve; audit; policy; list ;;
  serve|audit|policy|list) "$STEP" ;;
  *) say "no step $STEP: serve, audit, policy, list or all"; exit 64 ;;
esac
