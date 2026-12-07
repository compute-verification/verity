# Runs

Each `.toml` here is a configuration (`verity/config/v0`, `verity.build`) that `verity run PATH` reads, and `run.py`
measures one run at one (`verity bench runs CONFIG`). A configuration holds no code and is never tuned; the table it
runs from is `tools/verity/cli/verity_cli/served_table.py`, and `tools/verity/cli/verity_cli/configurations.toml` holds
each file's hash. Each file's machines are names the deploy bindings bind (`tools/verity/cli/README.md`): `prover-node`
holds the developer's subparties, `gate-host` the challenger and the network attester, `auditor-host` the memory attester,
the bandwidth verifier and the verifier, and remote's `auditor-remote` the auditor's parties off the site. `--here` runs
every machine's parties on this host, at the running tree's commit.

| file | what it shows | command | how far it runs and is proved |
| --- | --- | --- | --- |
| `remote.toml` | remote (`verity/remote/v1`): SPOT, PoUW's Pearl+ run verdict and the inference-only policy on the served execution phase, with no auditor's device at the site | `verity run benchmarks/runs/remote.toml --on MACHINE [--bindings FILE]` | `--dry-run` resolves every party without bindings: unbound, the coins are flipped on the workload's machine, a development run, which the verifier's line says (`coins_on`). Run `moved`, proof `none`: PoUW's verdict there is a development run that credits nothing, and remote has no guarantee in Lean (`verity/protocols/run/verifier/remote/README.md`, "The open gap") |
| `onsite_full.toml` | onsite (`verity/onsite/v1`): SPOT, PoUW's Pearl+ run verdict, the inference-only policy, the network attester and the memory wipe, PoUS at 320 challenges and PoUB, on the BF16 workload's execution phase (Llama 3.2 1B at 1 slot and 1 window step, the input dataset `llama32_1b_fixed_1_1_1` at once); the memory attester's keys for PoUS and the wipe pinned | `verity run benchmarks/runs/onsite_full.toml --on MACHINE --bindings FILE` | run `moved`, proof `none`: `--dry-run` resolves it without a GPU, and it has no run of record. Pearl+'s piece is a development piece that credits nothing |
