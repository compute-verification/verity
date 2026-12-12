#!/usr/bin/env bash
# One served epoch of remote's list on a GPU node: two serves, one serve directory in the served layout, one run of the list.
#   (a) Pearl+'s epoch (benchmarks/pouw/pearl_c_vllm/served_spec.sh): its run before serving, the epoch served under
#       Pearl+ and retained, its window record W, and its run after serving;
#   (b) the adapter's own window, served by the engine with no scheme (adapters/vllm/tools/served_run/h100_smoke.sh on
#       ROW, this card's row), its commit written into (a)'s serve directory, its docket chained right after W;
#   (c) the window's records audit on a local challenger's coins, then remote's list on that directory, the policy's α
#       and Γ read off the window's division (run.py remote --served --audit --from-division); where the verifier
#       accepts, the same epoch again with each party in a process of its own (--apart).
# Pearl+'s kernel computes each linear in the engine's place, so (a)'s serve is no window of the circuit (b) commits:
# nothing here ties the passes (a) credits to the linears (b) proves.
# Needs: what the two scripts need (their venvs, gpu-lease, HF_HOME holding the model, the card's toolkit), uv, lake.
# Writes: every file but $OUT's under a 0700 scratch directory outside the run's directory, named private in the run's
#   private-paths.json and deleted at the end unless KEEP_SCRATCH=1. $OUT gets pearlplus/ (served_spec.sh's), window/
#   (h100_smoke.sh's), list.json and list-apart.json (run.py's line each).
#   research run --on NODE --cwd clone -- bash benchmarks/lists/served_remote.sh
set -euo pipefail
TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); cd "$TREE"
ROW=${ROW:-llama32-1b__bf16__h200__tp1__b4__i256__o32__mixed__greedy__bi-eager} TOOLKIT=${TOOLKIT:-13.0}
# one interpreter for both serves: the venv served_spec.sh takes
PY=${PY:-${VERITY_BENCH_VENV:-/workspace/cp/venv312}/bin/python}
# the window's sampling design, the auditor's: its record registers it and its audit names it; no printed line holds it
SAMPLING_DESIGN=${SAMPLING_DESIGN:-rate:1/3481648}
DESIGN="(the registered sampling design)"
OUT=${OUT:-${RESEARCH_RUN_DIR:?the run directory}/out}
mkdir -p "$OUT" /workspace/tmp
S=$(mktemp -d -p /workspace/tmp served-remote.XXXXXX)
chmod 700 "$S"
say() { echo "LIST $*"; }
cleanup() { if [ "${KEEP_SCRATCH:-0}" = 1 ]; then say "scratch kept at $S"; else rm -rf "$S"; fi; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
tailof() { tail -n "${2:-5}" "$1" 2> /dev/null | sed "s|$SAMPLING_DESIGN|$DESIGN|g" | cut -c1-600; }
[ ! -d "${RESEARCH_RUN_DIR:-}" ] || python3 - "$RESEARCH_RUN_DIR/private-paths.json" "$S" <<'EOF'
import json, os, pathlib, sys
f, s = pathlib.Path(sys.argv[1]), os.path.realpath(sys.argv[2])
doc = json.loads(f.read_text()) if f.is_file() else {}
f.write_text(json.dumps({"schema": "private-paths/v1", "private": sorted({*doc.get("private", []), s}),
                         "names": sorted(doc.get("names", []))}, indent=1) + "\n")
EOF

SCRATCH=$S/pearlplus OUT=$OUT/pearlplus bash benchmarks/pouw/pearl_c_vllm/served_spec.sh \
  || { say "FAILED (a): Pearl+'s epoch (served_spec.sh, above)"; exit 1; }
D=$S/pearlplus/serve
records=("$D"/pearlplus/w*/registration.json)
[ "${#records[@]}" = 1 ] && [ -s "${records[0]}" ] \
  || { say "FAILED (a): ${#records[@]} window records of Pearl+'s under its serve directory, not one"; exit 1; }
W=${records[0]}

PY=$PY ROW=$ROW TOOLKIT=$TOOLKIT SAMPLING_DESIGN=$SAMPLING_DESIGN SR=$S/window SERVED=$D PREVIOUS_RECORD=$W OUT=$OUT/window \
  bash adapters/vllm/tools/served_run/h100_smoke.sh \
  || { say "FAILED (b): the window's serve and commit (h100_smoke.sh, above)"; exit 1; }
windows=("$D"/v3c-w*/window)
[ "${#windows[@]}" = 1 ] && [ -s "${windows[0]}/registration.json" ] \
  || { say "FAILED (b): ${#windows[@]} committed windows under Pearl+'s serve directory, not one"; exit 1; }
K=${windows[0]%/window}
K=${K##*/v3c-w}
RUN=$(python3 -c 'import json, sys
print(next(w["run_root"] for w in map(json.loads, filter(str.strip, open(sys.argv[1]))) if w["window"] == int(sys.argv[2])))' \
  "$S/window/serve/windows.jsonl" "$K") || { say "FAILED (b): no run root of window $K in the serve's windows.jsonl"; exit 1; }

uv sync -q --all-packages --extra torch-cpu
(cd verity/protocols/proof/flock/verifier && lake build verity-verify-proof flock-zk-server flock-lower-check) \
  > "$S/lean-build.log" 2>&1 || { say "FAILED (c): lake build of Flock's verifier: $(tailof "$S/lean-build.log")"; exit 1; }
export PYTHONPATH=$TREE:$TREE/adapters/vllm:$TREE/adapters/torch:$TREE/tests/adapters/vllm:$TREE/tools/verity/cli:$TREE/verity/protocols/proof/flock/prover/python
list() {  # one run of remote's list on D, the verifier's state a copy of what Pearl+'s run before serving left: $1 its name
  local name=$1; shift
  mkdir -p "$S/$name" && cp -r "$S/pearlplus/state" "$S/$name/verifier"
  uv run --no-sync python benchmarks/lists/run.py remote --served "$D" --from-division --out "$S/$name" "$@" \
    > "$OUT/$name.json" 2> "$S/$name.err"
}
rc=0
list list --audit "$S/window/serve/weights_registration.json" "$RUN" "$SAMPLING_DESIGN" || rc=$?
say "window $K audited and remote's list run on it, exit $rc: $(tailof "$OUT/list.json" 1)"
[ "$rc" = 0 ] || { say "FAILED (c): $(tailof "$S/list.err")"; exit "$rc"; }
list list-apart --apart || rc=$?
say "the same epoch with each party in a process of its own, exit $rc: $(tailof "$OUT/list-apart.json" 1)"
[ "$rc" = 0 ] || say "FAILED (c) apart: $(tailof "$S/list-apart.err")"
exit "$rc"
