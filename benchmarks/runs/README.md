# Runs

Each `.toml` here is a configuration (`verity.build`) that `verity run PATH` reads, and `run.py` measures one run at one
(`verity bench runs CONFIG`). A configuration holds no code and is never tuned, and
`tools/verity/cli/verity_cli/configurations.toml` holds each file's hash. A `verity/config/v0` file runs from the table
`tools/verity/cli/verity_cli/served_table.py`; a list's, `verity/config/v1`, runs the list's spec on the loop, as does one of a spec that is no list, the
file stating the auditor's parameters of each entry (a spec's own where it is no list) and its bindings each party's device and the rest of the run's
parameters (`verity_cli/run.py`'s docstring). Each file's machines are names the deploy bindings bind (`tools/verity/cli/README.md`): `prover-node`
holds the developer's subparties, `gate-host` the challenger and the network attester, `auditor-host` the memory attester,
the bandwidth verifier and the verifier, and remote's `auditor-remote` the auditor's parties off the site. `--here` runs
every machine's parties on this host, at the running tree's commit.

| file | what it shows | command | how far it runs and is proved |
| --- | --- | --- | --- |
| `remote.toml` | remote (`verity/remote/v1`): SPOT, PoUW's Pearl+ run verdict and the inference-only policy on the served epoch, with no auditor's device at the site | `verity run benchmarks/runs/remote.toml --on MACHINE [--bindings FILE]` | `--dry-run` resolves every party without bindings: unbound, the coins are flipped on the workload's machine, a development run, which the verifier's line says (`coins_on`). Run `moved`, proof `none`: PoUW's verdict there is a development run that credits nothing, and remote has no guarantee in Lean (`verity/protocols/remote/verifier/lean/README.md`, "The open gap") |
| `onsite_full.toml` | onsite (`verity/onsite/v1`): SPOT, PoUW's Pearl+ run verdict, the inference-only policy, the network attester and the memory wipe, PoUS at 320 challenges and PoUB, on the BF16 workload's epoch (Llama 3.2 1B at 1 slot and 1 window step, the input dataset `llama32_1b_fixed_1_1_1` at once); the memory attester's keys for PoUS and the wipe pinned | `verity run benchmarks/runs/onsite_full.toml --on MACHINE --bindings FILE` | run `moved`, proof `none`: `--dry-run` resolves it without a GPU, and it has no run of record. Pearl+'s piece is a development piece that credits nothing |
| `remote_list.toml` | remote's list on the loop (`Core.Remote.V1.list`): its verifier and its prover, the prover as one subparty for each entry where the bindings say so | `verity run benchmarks/runs/remote_list.toml --here --bindings FILE`; `verity bench lists remote --apart` makes an epoch, writes the bindings and runs it | run on a CPU at the lists benchmark's cheap parameters, the auditor's stated here, every party in a process of its own over loopback TCP; proof `none`, as `remote.toml`'s |
| `onsite_list.toml` | onsite's list on the loop (`Core.Onsite.list`): its verifier, prover, network attester and memory attester | `verity run benchmarks/runs/onsite_list.toml --here --bindings FILE`; `verity bench lists onsite --apart` | as remote's list, proof `none`; on a small machine a round's time limit can refuse it on real clocks |
| `pous_setup.toml` | PoUS's setup on the loop (`PousVerifier.SetupSpec`), a spec that is no list, run once before the period: its verifier, whose device keeps the setup it publishes, and its prover, whose device sends `C*` under the verifier's salt and leaves the adapter's store | `verity run benchmarks/runs/pous_setup.toml --here --bindings FILE`; `verity bench lists onsite --apart` runs it before the list | run on a CPU at onsite's list's small point, each party in a process of its own over loopback TCP |
