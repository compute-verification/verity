# DSA top-k

What the canonical DSA top-k (`adapters/vllm/serving_kernels/dsa_topk`: every row of the indexer's selection a function
of its logits) costs beside vLLM's own selectors, and that it is deterministic where they are not, at GLM-5.3's shapes.
`stress.py` runs the serving kernel's wrappers (`dsa_topk.install`, its modes `MODES`) and its plugin
(`dsa_topk.site`) as vLLM loads it.

## Measuring

On a GPU node with the pin's venv (`adapters/vllm/ops/pod_bootstrap.sh`'s `venv312`):

~~~text
research run --on NODE --project verity --source . --cwd source -- bash benchmarks/dsa_topk/run.sh
~~~

`run.sh` runs `stress.py check` in four processes, two one after the other and two at once. Each runs every case at
GLM-5.3's shapes (prefill calls of up to 8,192 rows over up to 32,768 keys, decode calls of 1 to 512 rows over up to
33,000 keys, through each of the four ops) over six distributions of logits, unpatched and canonical, every other
repetition beside a GEMM on a second stream. `stress.py compare` then writes `summary.json`: per case, the distinct
outputs unpatched and canonical across processes and repetitions, whether the canonical output is the reference
(also from a garbage fast selection), whether the unpatched one selects the reference's set up to keys tied at the
k-th, and whether rows of at most `k` keys are unchanged. `stress.py time` writes `time.json`: the device time a call
(CUDA events, queued behind a sleep) and the host time, unpatched and canonical, per parameter variant (`--variants`;
`present` is the exact pass on every row). `stress.py share` writes `share.json`: per served shape (a prompt prefilled
in chunks of 256 rows, a decode step of 1 to 512 rows at 16,384 or 65,536 keys, random keys in both) the indexer's logits, the unpatched
selector and each variant's canonical one, a call each, and each variant's added time.
`stress.py definition --out DIR [--result RUN_DIR/result.json]` holds each of the plugin's `MODES` to the registry's
own `topk_set` (read from its source, since the venv has no `verity`) on `cooperative_topk` at served decode shapes: 6
distributions, 6 to 24 rows of 20,000 to 131,072 keys in rows as wide as GLM-5.3's longest context, and 45 calls whose
first guess is garbage, a near miss or the pin's overflow. Every row is compared eagerly and replayed from a CUDA
graph. It writes `definition.json` and the run's validation, passed only where every row is the Definition's and every
mode's fallback was reached.
`stress.py units --shapes decode|prefill --out DIR [--result RUN_DIR/result.json]` (`units.py`) times the exact
passes of `MODES` (the bisecting pass as `present`, the refining one as `cut`, `canonical`'s `sort_row` as `sorted`) a call over the pin's kernel, on random values and on a
near miss and the pin's overflow planted on `shift32`: at decode, `cooperative_topk` at `definition`'s shapes; at
prefill, `top_k_per_row_prefill` on causal rows, 2,048 to 8,192 rows over 16,384 to 32,768 keys. It writes
`units.jsonl` in the form `benchmarks/prod_repro/priced.py`'s `units` reads (`--prefill-units` at prefill shapes) and a
result of kind `dsa-topk-units/v1`, its fingerprint naming the shapes, passed only where `priced.units` itself reads a
time of each pass at every shape with no row failed and with every row failed, every pass's output is
`reference_rows`', and every planted row reached its fallback.
`stress.py plugin`, run from a site directory under `VERITY_DSA_TOPK=canonical`, loads the plugin as vLLM does and calls
each case through the indexer's own entry points (`plugin.json`).

`tests/benchmarks/dsa_topk` holds what `stress.py definition` reads of the registered relation, and the units' records.
