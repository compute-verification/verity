# Cutting the vLLM adapter: brief for a CPU-only session

You are removing code from `adapters/vllm/` and `tests/adapters/vllm/` in `compute-verification/verity`. No GPU, no cluster,
no credentials. Read `AGENTS.md` first (Claude Code does not load it by itself), then this page.

- Branch from `cursor/verity-circuits-6f04` (PR #11410's head), one branch per lane, named `cut/<lane>`. Open your pull
  request against `cursor/verity-circuits-6f04`, not `main`.
- One commit per logical change. Push after every commit.
- Nothing in this brief goes into the tree: no report, no plan file, no lane name in a comment.

## What the adapter is, and what stays

Sizes at `53a6b79dbe0`: the library `adapters/vllm/verity_vllm/` is 783 modules, 205,050 lines; its tests are 1,133 files,
254,511 lines.

The adapter has two roads. The **epoch road** is the one that stays: vLLM's own server with the adapter's plugins, and four
interfaces.

| Interface | Where | What it is |
|---|---|---|
| `Adapter`, `Epoch` | `verity_vllm/adapter.py` | the prover's whole lifecycle: registration, an epoch's advice, circuit, interior, close |
| `Compiler` | `verity_vllm/program/predict/epoch_circuit.py` | the epoch's circuit, emitted before the coin |
| `Recorded` | `verity_vllm/check/match/recorded.py` | what produced a sampled value: its Definition, its source, its class |
| `KERNEL_FACTS` | `verity_vllm/engine/profiles/family_facts.py` | what each engine kernel writes |

The **row road** is older: an in-process engine (`verity-vllm serve-openai`), a row's Build, Match and Commit stages, the
window circuit (`program/predict/steps.py`, `window_*.py`), advice v1 (`pipeline/advice_code/`). Stage 1 below removes the
parts of it nothing outside the adapter's own tests calls. Stage 2, the rest of it, waits for a ruling: do not start it.

## Do not touch

These run against an engine on a GPU node and are being used this week. A change there cannot be checked on your machine.

- `verity_vllm/observe/`, `verity_vllm/engine/`, `verity_vllm/ops/`, `verity_vllm/acquire/*_tap_src/`
- `verity_vllm/adapter.py`, `verity_vllm/pipeline/epoch_plugin.py`, `carried_pool.py`, `cut_plugin.py`, `scheme_plugin.py`,
  `window_rerun.py`, `epoch.py`
- `verity_vllm/program/predict/epoch_circuit.py`, `verity_vllm/check/match/` (the modules `recorded.py` imports)
- `benchmarks/serve_tax/`, `benchmarks/prod_repro/`
- any Definition (`verity_vllm/definitions/registry/`): a changed Definition needs circuit-check, which you cannot run

If the census (below) says one of these is dead, stop and say so in the pull request. Do not delete it.

## How a cut works

The adapter declares its surface in two places, and a tool derives what is dead from them.

- `adapters/vllm/verity_vllm/pipeline/cli.py`: `COMMANDS`, the `verity-vllm` subcommands, each loaded by name.
- `tests/adapters/vllm/tests/census_roots.txt`: the library's entry points, each with who calls it.
- `tests/adapters/vllm/tests/dead_code_keep.json`: modules no entry point reaches that are kept anyway, each with a reason.

A lane retires entries. The loop:

~~~sh
# 1. retire the lane's entries: delete the command's line from COMMANDS, or the line from census_roots.txt,
#    or the entry from dead_code_keep.json
# 2. ask what became dead (6 s)
python3 tests/adapters/vllm/tests/dead_code_census.py --out /tmp/census.json
# 3. ask what happens to the tests of those modules
python3 tests/adapters/vllm/tests/dead_code_census.py --tests-for verity_vllm/pipeline/match.py verity_vllm/check/gates.py
# 4. delete the modules; delete or edit the tests (rule below); repeat 2 until the plan is empty
~~~

Step 2 prints `delete module ...` for each module that became dead and `delete test ...` for every test file that imports
one, directly or through another such test. That second list is an upper bound, not an instruction. Step 3 is the finer
reading: a test file **goes** when every library module it reaches is deleted, and is **edited** when it also reaches
live ones.

Rule for a test file that reaches both:

- Its cases exercise the deleted module: drop those cases. If nothing is left, delete the file.
- It uses the deleted module only to build inputs for a test of a live module (`pipeline/workload.py` is used this way by
  about 60 files): keep the module, leave its `dead_code_keep.json` entry or add one with that reason, and say so in the
  pull request. Do not rewrite 60 tests to remove a generator.
- A lint under `tests/adapters/vllm/tests/lint/` that imports a deleted module: edit the lint, never delete it.

A deletion also has to leave these true. Each fails with the fix in its message:

- `tests/test_vllm_public_api.py`: the modules code outside the adapter may import. Remove a deleted module's entry.
- `tests/import_order.toml`: regenerate with `uv run tools/check/import_order.py`.
- `tests/tree.toml`, `artifacts.json`, READMEs and docstrings naming a deleted path (`tests/test_doc_paths.py`), the
  command table in `adapters/vllm/README.md`.
- A deleted module's circuit-check sidecar (`<module>.circuit-check.py`, `.circuit-check.json`) goes with it.

## Checking a change

All of this fits a 4-CPU, 15 GB machine. Times are from one.

~~~sh
uv sync --all-packages --extra torch-cpu                                   # once
python3 tests/adapters/vllm/tests/dead_code_census.py                      # 6 s: the plan is empty, no broken imports
uv run pytest -q tests/adapters/vllm/tests/test_no_dead_modules.py tests/adapters/vllm/tests/test_imports_resolve.py \
  tests/adapters/vllm/tests/test_dead_code_tests_for.py tests/test_vllm_public_api.py                # 45 s
uv run pytest -q tests/test_boundaries.py tests/test_integration_boundaries.py tests/test_tree.py tests/test_doc_paths.py   # 90 s
python3 adapters/vllm/tools/ratchet_gate.py origin/cursor/verity-circuits-6f04 HEAD    # 2 min: the adapter's lints, both ruff
                                                                           # configurations included, held to no growth on your change
uv run pytest -q <each test file you edited>                               # one process, no -n
~~~

A bare `ruff check` also prints findings the allowlists already cover; the gate is the reading that counts.

Do not run the adapter's whole suite (`tools/check/suites.py verity-vllm`) on a small machine: three workers held 9 GB
after four minutes, and the 15 GB VM restarted soon after. The whole quick tier (15,529 tests) is run on a node after your branch is
pushed; what it finds is fixed afterwards.

## Stage 1 lanes: start now

Each lane's modules are listed in `vllm-cleanup-lanes.json` (`stage1`). The lanes do not share a library module. They do
share test files, so rebase onto the base branch before opening the pull request.

| Lane | Retire | Library that goes | Notes |
|---|---|---|---|
| `match` | commands `match`, `m1-capture`, `resolve-log` | 12 modules, 3,995 lines: `pipeline/match*.py`, `pipeline/report.py`, `check/gates.py`, `gate_rules.py`, `gate_base.py`, `verdict.py`, `result.py`, `codes.py`, `observe/fold/resolve_log.py` | the largest test cut: the census lists 78 test files, 22,061 lines, importing these. `resolve_log.py` is under `observe/`: it is the one exception to the list above |
| `build` | commands `build`, `gemm-correspondence` | 8 modules, 1,908 lines: `pipeline/build.py`, `pipeline/memory_map.py`, `commit/memory_map.py`, `program/frontend/artifact.py`, `inputs_trace.py`, `loader_parity.py`, `relabel.py`, `program/gemm_target_correspondence.py` | |
| `probes` | commands `topp-split-probe`, `device-pin`, `served-pin`, `weights-tie`, `workload` | 4 modules, 1,669 lines | `pipeline/workload.py` very likely stays as a test input generator (rule above); retire the command either way |
| `keep-list` | entries of `dead_code_keep.json` | up to 24 modules, 4,266 lines | first the five whose reason says "cut with its tests in the next deletion" (`check/commit_rules`, `check/cublas_route_pin`, `query/compose`, `records/commit_run`, `definitions/numerics/serve3_reference`). The numpy twins and reference models stay unless the Definition they model is gone |

Stage 1 in total: 48 modules, 11,838 lines of library. Of the tests, 9 files (1,321 lines) go whole by the finer rule and
211 need a decision; the upper bound is 188 files, 50,112 lines.

## Stage 2: not yet

The rest of the row road is 112 modules, 32,516 lines, with 34 test files (5,787 lines) going whole and 245 to edit. It
is one connected mass: each of the first five callers below reaches 20,000 to 25,000 of its lines, so it comes out only
when all five are retired or moved onto `Adapter`. `stage2_held_by` in the lanes file names each module's callers.

| Caller outside the adapter | Lines of stage 2 it keeps |
|---|---|
| `benchmarks/network_e2e` | 24,851 |
| `benchmarks/one_stage` | 22,450 |
| `benchmarks/prove_path` | 21,907 |
| `benchmarks/network_traces` | 21,728 |
| `adapters/vllm/tools/served_run` | 20,732 |
| `benchmarks/spot_proved`, `benchmarks/served_units` | 5,782 each |
| `benchmarks/inference_only` | 5,030 |
| `benchmarks/compile_cost` | 4,614 |
| `benchmarks/route_capture` | 2,137 |
| `benchmarks/verifier_cost`, `benchmarks/pouw` | 1,544 each |
| `benchmarks/fold_widths`, `network_sim`, `mempool`, `ppl` | under 600 each |

## What to put in the pull request

- The entries retired, and the census's totals line before and after.
- Lines removed: library and tests, separately.
- Each module kept as a test input generator, with the tests that use it.
- The commands above that you ran, and any that failed.
- Anything on the do-not-touch list the census called dead.
