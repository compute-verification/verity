# Lists

One run of remote's list or onsite's, built from its id by `verity.build.build`, every party on the
runtime's one loop on a CPU at cheap public parameters, and the verifier's bit. It shows that each list's parties run on
the one loop and the verifier accepts, and reports no overhead. The epoch is made here unless a serve directory is
given (`--served`), which `served_remote.sh` fills on a GPU node.

The guarantee: none of its own; each entry's is its subprotocol's, and the list's is `Core.Remote.V1.list`'s or
`Core.Onsite.list`'s accept (`verity/protocols/remote/verifier/lean/`, `verity/protocols/onsite/verifier/lean/`).

Not yet: the prover's devices are small CPU stand-ins for the served provers, and they load three modules by path, two of them test modules, and the tests' `loop_devices` by name.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the run | the epoch, the list built, the run, one JSON line | `run.py` |
| the epoch | Pearl+'s run before serving (in this process, or with `--apart` by `verity run` of `benchmarks/runs/pearl_plus_before.toml`) and one pass, the two-member window chained after W and its audit, written in the served layout | `run.py`'s `phase` |
| the epoch read | a serve directory in the served layout (Pearl+'s retained epoch `pearl/wk/`, W in `pearlplus/wk/registration.json`, the audit in `v3c-w*/audit`) read into the prover's device and the cases | `run.py`'s `served` |
| the served window's audit | with `--served D --audit`, the records audit of the one window D holds committed (`v3c-w*/window`), chained after W, before the epoch is read | `run.py`'s `audit_served` |
| the served epoch | on a GPU node: Pearl+'s epoch, then the adapter's window served by the engine with no scheme and committed after W into the same serve directory, then the audit and the list on it | `served_remote.sh` |
| Pearl+'s device | one pass at k = 1,024 in 64 x 64 tiles, and the run's rounds | `benchmarks/pouw/pearl_c_vllm/run_spec_device.py` |
| the two-member window | its window, binaries and records audit | `benchmarks/one_stage/two_members.py` |
| the adapter's window | with `--adapter FORM`, the vLLM adapter's own served window in the epoch's place of the two-member one, chained after W alike | `benchmarks/one_stage/served_small.py` |
| the lists | the lists' Lean (`Core.Remote.V1.list`, `Core.Onsite.list`) and `product spec`, which hosts both, PoUS's setup, and Pearl+'s run and registration with their statements said first | `verity/protocols/remote/verifier/lean/CoreRemote.lean`, `verity/protocols/onsite/verifier/lean/` |

## What varies

| list | parties | entries |
| --- | --- | --- |
| remote's | verifier, prover | the inference-only policy, Pearl+, SPOT |
| onsite's | verifier, prover, network attester, memory attester | communication, the inference-only policy, space, Pearl+, bandwidth, SPOT, the wipe |

A new list supplies: its Lean list (`Composition.allOf` of its entries, among `Core.Composites.lists`) and each
entry's case.
Fixed for every list: the public parameters, named once at the top of `run.py` (one pass at the smallest served size,
two members, the smallest accepted monitoring period). The auditor's parameters of each entry are the list's
configuration's (`[params."ENTRY-ID"]` in `benchmarks/runs/*_list.toml`, `run.py`'s `auditor`): the policy's case is
made at its α and Γ, and every other entry's epoch is held to them, a value made otherwise refused (`run.py`'s `bound`).
With `--from-division` (and with `--adapter` and no `--config`), the policy's α and Γ are read off the window's own
division, and the run reads the list's configuration at them (`run.py`'s `at_division`): for a served window, whose
division is not known before it is committed.

## Interfaces

- From the workload: nothing, where the epoch is made here; with `--served D`, the serve directory D in the served
  layout, and the verifier's state the run before serving left in `OUT/verifier`.
- From the configuration: the list's id and each entry's auditor parameters. Each party's capabilities (the
  verifier's `kept`, what its device kept in Pearl+'s run before serving) and the simulated transport are `run.py`'s.
  The statement is in no configuration: the prover says it as the run's first message.
- The prover runs as one subparty for each entry, and onsite's memory attester as one for each of its three
  (`run.py`'s `subparties`, the run's own, passed to `verity.build.build`), so a long move in one entry delays no
  other's.
- With `--apart`, from `verity run` (`verity_cli.run.run_main`): the list's configuration in `benchmarks/runs/`
  (`remote_list.toml`, `onsite_list.toml`) at loopback's port 0, which `verity run` binds for each role and hands its
  process, and the bindings `run.py`'s `deployment` writes
  beside the epoch (`bindings.toml`: the rest of the run's parameters, `params.json`; each party's device, `run.py`'s
  `capabilities` over the party's own `device-PARTY.json`, which rebuilds the party's programs and the prover's device
  from the epoch's files; the verifier's state directory, `VERIFIER_STATE`, where the run before serving left the salt session's
  commitment its device keeps; and the subparties at their addresses). `verity run` starts each party and subparty in a process of its own,
  with a key it makes for the run, the processes meeting over loopback TCP, authenticated, on real clocks; the same
  bindings run the committed file by hand (`verity run benchmarks/runs/remote_list.toml --here --bindings
  OUT/bindings.toml`).
- With `--apart`, remote's run opens with registration: `verity run` of `benchmarks/runs/registration.toml`
  (`run.py`'s `registration_run`, its files in `OUT/registration/`) on the log of one node's site entry, read from the
  node file and its cards (`node_log`), the auditor's figures for it the bindings'. No entry of the list reads the
  view that run publishes, and onsite's log, which needs the attesters' entries, is not written.
- With `--apart`, Pearl+'s run before serving is `verity run` of `benchmarks/runs/pearl_plus_before.toml` (`run.py`'s
  `before_run`, its files in `OUT/before/`): the prover's device is given the fixed operands' root, its transcript in
  the run's state holds the commitment and the salt coin's opening it serves under, and the verifier's device keeps the
  commitment in `VERIFIER_STATE`.
- Onsite's memory entries' store is the adapter's, as a run of PoUS's setup's spec before the list's leaves it:
  in this process (`loop_devices.set_up`), or with `--apart` and `--by-machine` by `verity run` of
  `benchmarks/runs/pous_setup.toml` (`run.py`'s `setup_run`, its files in `OUT/setup/`), the prover's device leaving
  the store and the verifier's keeping what it published in `VERIFIER_STATE`; space's and bandwidth's `setup` is what
  that run's verifier published.
- With `--by-machine`, those bindings split by machine (`run.py`'s `machine_bindings`, in `OUT/machines/MACHINE/`:
  the configuration at free loopback ports, its bindings, `params.json`, its roles' keys and every other role's public
  half), run as one `verity run CONFIG --on MACHINE` for each machine, started together, each with its own state.
- It gives: each party's outcome and the seconds of the phase, the build and the run; exit 0 where the verifier's bit is
  accept.

## Try it

~~~sh
verity bench lists remote [--out DIR]
verity bench lists onsite
verity bench lists remote --apart
verity bench lists onsite --apart
verity bench lists onsite --by-machine
verity bench lists remote --apart --out DIR --served D
research run --on NODE --cwd clone -- bash benchmarks/lists/served_remote.sh
~~~

One JSON line: `list`, `outcomes` (the verifier's `{"bit": true, "reason": null}` where it accepts), with
`--by-machine` `machines` (each machine's exit code), and `seconds`.
