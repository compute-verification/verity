# DSA top-k

The DeepSeek sparse attention (DSA) indexer selects, for each query row, the `k` keys (`k = 2048` for GLM-5.3 and
DeepSeek-V3.2) with the largest indexer logits, and the sparse attention then sums over the selected keys in the order
the selection lists them. At the integration's vLLM pin, the four selection kernels (`top_k_per_row_prefill`,
`top_k_per_row_decode`, `persistent_topk`, `cooperative_topk`) write a row of at most `k` keys as `0, 1, ..., n - 1`
and then `-1`, the same every run. A longer row's index positions come from shared-memory atomics, so its order varies
run to run, and keys tied at the k-th logit are admitted in atomic order, so its set can vary too. `dsa_topk.py` makes
every row a function of its logits.

## The canonical row

For a row of `n` keys with float32 logits `v[0..n)`, the canonical row is the registered selection's
(`verity_vllm.definitions.registry.dsa_topk`: `topk_set`, which `DsaTopKLongRow` checks) in ascending order:

- **Key.** `key(v)` is `convert_to_uint32_v2` of the float's 32 bits, the key the pin's kernels rank by: `~b` for a
  negative word, `b | 2^31` otherwise. Keys order as the floats do, with `-0` below `+0`, a positive NaN above `+inf`
  and a negative NaN below `-inf`. `dsa_topk.ordered` is the same key less `2^31`, as a signed integer.
- **Selection.** For `n > k`, the first `k` indices under (key descending, index ascending): keys above the k-th key
  are all selected, and a tie at the k-th key goes to the smaller indices.
- **Output.** The selected indices in ascending order, `k` of them, each relative to the row's first key. For `n <= k`,
  vLLM's row is unchanged: `0..n-1`, then `-1` up to `k`.

Where the pin's kernels are deterministic they select this set, in another order. Upstream vLLM's deterministic
selector (its batch-invariant op library's `top_k_per_row_prefill_index_order`) also writes ascending indices, under
another key and tie rule. `dsa_topk.reference` is the definition in Python, held to `topk_set` by the tests, and
`dsa_topk.reference_rows` the same in torch.

## How it runs

`dsa_topk.register` is a vLLM general plugin. With `VERITY_DSA_TOPK=canonical` it wraps the four ops on
`torch.ops._C` in every process. Each wrapper runs vLLM's kernel, then, when a row of the call can be longer than `k`,
a Triton pass (`dsa_topk_kernels.py`) that rewrites only the rows longer than `k`, on the device, before attention
reads them. For a call of at most two rows a multiprocessor (a decode step's, a 256-row prefill chunk's) the pass is
one launch (`sort_row`). For a row past 16,384 keys it reads the fast kernel's selection `S`, takes its smallest key
`tau` and counts the row's keys at or above `tau`. When `S` is `k` distinct indices of the row and the count is
`k`, `S` is exactly the keys at or above `tau`, so no tie crosses the k-th key and `S` is the canonical set: the pass
sorts it in place. Every other row is flagged (`rows_flagged`): a repeated or out-of-range index, a wrong set, or a tie
across the k-th key whichever way the selector broke it. A flagged row, a shorter row and every row of a larger call
take the exact pass (in the same launch under `sort_row`), which reads the row again, writes the keys at or above `tau` in ascending order and counts them; with a tie across the k-th
key the row is written again from the counts, and a row whose candidate fails the count check is selected again by
bisection over the keys. So the output never depends on what the fast kernel wrote. `VERITY_DSA_TOPK=canonical-refine`
runs the exact pass on every row, a call of few rows split over segments, where a failed candidate is selected again
from the keys within three 13-bit key prefixes of it or by bisection where the k-th key lies outside them;
`canonical-bisect` bisects every such row. GLM-5.3's indexer
runs eagerly between CUDA-graph pieces (vLLM's `eager_break_during_capture`), so the wrappers run on every call; under a
plain CUDA graph the pass is captured with the op, and what the wrappers decide on the host reads only shapes. A `cooperative_topk` call whose
`max_seq_len` is at most `k` launches nothing: vLLM passes the batch's longest sequence there. The pin's wheel holds a
`cooperative_topk` image only for compute capabilities 9.0 and 10.0 (`COOPERATIVE_CCS`), yet vLLM calls it on a B300 (10.3)
too, where it raises "no kernel image"; there the wrapper calls `persistent_topk` instead, as vLLM does past its gate.

## The canonical selectors

`VERITY_DSA_TOPK=canonical-ext` replaces the pass with vLLM's own selectors made canonical, an extension of their own
(`verity_dsa_topk`) beside the pin's: `selectors.patch` on the pin's top-k sources (`build_ext.SOURCES`, each checked by
its sha256), `top_k_per_row_prefill` and `persistent_topk` under the namespace `verity_dsa_topk`. Each selection path
(prefill's insertion and radix sorts; `persistent_topk`'s 2,048- and 256-bin histograms, its multi-CTA radix select and
FilteredTopK) records whether its candidate is exact, ends on a tie at the k-th key (and that key) or overflowed its
tie buffer, and one finish (`canonical_topk.cuh`) writes the row from it: an exact set sorted in shared memory as a
bitmap of the row, a tie by an ordered scan of the row that admits the keys above the k-th and then the tied ones,
smallest index first, and an overflow by a 4-round radix select of the k-th key before that scan. The multi-CTA path
posts each CTA's counts and writes its chunk at its prefix. So every row is the canonical one, and the plugin runs no
pass after them. `cooperative_topk` is not built: `persistent_topk` serves its calls, as `canonical`'s wrapper does where
the pin has no image of it.

~~~text
python benchmarks/dsa_topk/build_ext.py --out DIR [--card SKU]
VERITY_DSA_TOPK=canonical-ext VERITY_DSA_TOPK_EXT=DIR COMMAND
~~~

`build_ext.py` compiles for the card's architecture (its card file's `arch` and that architecture file's virtual
architecture, by default the card GPU 0 reports) into `DIR/cc<major>.<minor>/` and enters the build by compute capability
in `DIR/manifest.json`. On a device whose capability `DIR` holds no build for, `canonical-ext` runs `canonical`'s
pass. The record counts the calls the extension ran (`ext`). `stress.py ties` holds the extension to the reference on
every path over logits full of ties, eagerly and replayed from a CUDA graph, and to the digests of the other `ties`
runs in its directory.

`python dsa_topk.py site DIR` writes the plugin's entry point into `DIR`; a server or replay with `DIR` on its
`PYTHONPATH` loads it. `VERITY_DSA_TOPK_LOG=DIR` keeps each process's counters in `DIR/dsa_topk.PID.json`, from the
plugin's load on: calls and launches per op, and the rows rewritten, those with a tie across the k-th key, those
whose candidate failed, bisected or refined, and those the one-launch pass flagged. vLLM kills its workers, which then run no exit handler, so a process
writes its record over, in place, at the end of every call: one write on the host, nothing synced to the disk. Its calls and launches are there whatever
ends it. A call is a wrapper's run on the host, so a call a CUDA graph replays adds rows and no call. The rows are the
device's own counters, read every 4,096 calls outside a capture and when the process exits in order; `rows_at` is the
calls it had made by then, so a killed process's rows are a lower bound.

`VERITY_DSA_TOPK_STEPS=DIR` keeps each step's counters on each card in `DIR/dsa_topk_steps.PID.jsonl`: a header naming
the counters, then a line a card a step, `{"step", "tokens", "device", "rows_long", ...}`, each count the step's own,
the step numbered as the step trace numbers it (a step that scheduled tokens, outside a capture and a dummy run) by a
wrapper of the model runner's `execute_model`; the drafter's forwards count in their step. At a step's start and end
the counters are copied into pinned host memory on the device's stream and the line is written once the end's copy has
landed, at a later step's end; nothing waits on the device but the process's exit.
`serve_tax` sets it beside each arm's step traces and joins the two by step (`serve_tax.topk_counts`).

## Using it

Any vLLM command at the integration's pin (a server, a replay, an in-process engine), from the pin's venv, with the
variables in the environment its engine processes inherit (`VLLM_PLUGINS` unset or naming `verity_dsa_topk`):

~~~text
python benchmarks/dsa_topk/dsa_topk.py site DIR
PYTHONPATH=DIR${PYTHONPATH:+:$PYTHONPATH} VERITY_DSA_TOPK=canonical [VERITY_DSA_TOPK_LOG=LOGDIR] COMMAND
~~~

`rows_long` above zero in a process's counters shows the plugin rewrote long rows there.

## Measuring

On a GPU node with the pin's venv (`adapters/vllm/verity_vllm/ops/pod_bootstrap.sh`'s `venv312`):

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

The tests (`tests/`) hold the definition, the torch reference, the wrappers' dispatch on stand-in ops, the kept counters
(one write a call, and a killed process's counts in its file), and the kernels in Triton's interpreter where Triton is
importable.
