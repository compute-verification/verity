# run

`run` is no protocol: it holds what a whole run reads beside the protocols, and decides no verdict itself. Its Lean
(`verifier/lean/`, `core_composition`) is the lists' rule, which remote's and onsite's lists read, and the older
composition, which the served period and the deployed guarantees read; beside it stand the served period's order
(`period.py`), the list of schemes (`schemes.py`) and the auditor device's challenger service
(`verifier/live_challenger/`). A list's bit is the last round of `Core.Remote.V1.list` or `Core.Onsite.list`, which
`verity run` of a v1 file runs on the one loop (`verity.build.build`).

The older composition's statement: `Properties.Composition.AcceptMeans` (`security/Properties/Composition.lean`).

A served period runs in the order `run_period` (`period.py`) writes once: the memory wipe, registration, then for each
window the accounting layer, compilation first, and the policy layer on what accounting returned, then the period's result.

Not yet: compilation accepts every circuit, the wipe is the adapter's launcher's, and each step's body is the runner's (`benchmarks/one_stage/served_verdicts.sh`).

## Pieces

| piece | what it is, and what reads it | where |
| --- | --- | --- |
| the lists' rule | `Composition.allOf`: the statement first, one run of each entry, accept where every run accepts; read by `../remote/verifier/lean/CoreRemote.lean` and `../onsite/verifier/lean/CoreOnsite.lean` | `verifier/lean/CoreComposition/List.lean` |
| the older composition | `product`, `same` and `tiedSame` over `Core.Protocol`; read by `CoreRemoteComposition.lean`, `CoreOnsiteComposition.lean` and `security/Properties/Composition.lean` | `verifier/lean/CoreComposition/` |
| the period's order | `run_period`: the stages in their order, the public parameters, the state between windows; read by `tools/verity/cli/verity_cli/served_table.py` (`live`) | `period.py` |
| the schemes | each scheme's name to the module that declares it; read by `served_table.py`, `adapters/vllm/verity_vllm/pipeline/scheme_plugin.py` and `benchmarks/one_stage/served_verdicts.py` | `schemes.py` |
| the auditor's device | the challenger service: each session's coins, its signed record written before the first; its client is `verity/protocols/proof/spot/verifier/challenger/remote.py` | `verifier/live_challenger/` |
| `verity run` | reads a configuration, checks its placement and runs its parties | `tools/verity/cli/verity_cli/run.py` |
| its circuits, its device code | none of its own: each protocol brings its own | |

## What varies

| implementation | SPOT | PoUW (Pearl+) | inference-only | PoUS | PoUB | network attester | memory wipe |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `benchmarks/runs/remote.toml` | exists | exists | exists | never written | never written | never written | never written |
| `benchmarks/runs/onsite_full.toml` | exists | exists | exists | exists | exists | exists | exists |

exists: the configuration lists the protocol and `verity run --dry-run` resolves its parties; never written: it does not list it.

A new implementation supplies: a configuration file, and for a set of protocols no list holds, its list (among
`Core.Composites.lists`, which `product spec` hosts with registration, PoUS's setup and Pearl+'s run) and its older composition (`Core.Composites.ofIds`, `verity.build.COMPOSITES`).
Fixed for every implementation: the formats `verity/config/v0` and `v1`, and the names in `schemes.py`.

## Interfaces

- From the configuration: a v0 file's `format`, `protocols`, `workload` (`name`, `params`), `service` (the sampling
  design), `program` (`commit`), `params` (each protocol's, by its id), `party`, `pin`, `channel`; a v1 file's
  `protocol` (the list's id), `party` and `params` (each entry's, by its id); the hosts come in `--bindings`, which
  change no hash.
- To each protocol: its `params`, its parties on their machines, and the run's state directory.
- It gives: each period's `VERDICT` line (a v0 file's, the older composition's verdict as the served window's record
  holds it; a v1 file's, the list's bit; each protocol's under `components`), printed and appended to
  `STATE/record/verdicts.jsonl`; exit 0 when every period accepts, 1 when one rejects, 2 otherwise; and under a v0
  file, last, the period's `PERIOD` line: each stage's end, the outcome over both, and what compilation, the wipe and
  registration said.

## Try it

~~~sh
uv run verity run benchmarks/runs/remote.toml --dry-run
~~~

It runs nothing and needs no GPU: it prints a `PLAN` line for each of the configuration's four parties (its
machine and each protocol's entry), a `CHANNEL` line for each of the five channels, and a `DRY` line of
the counts, the configuration's hash and no unbound binding.
