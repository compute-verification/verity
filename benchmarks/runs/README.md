# Runs

Each `.toml` here is a configuration (`verity.build`) that `verity run PATH` reads, and `run.py` measures one run at one
(`verity bench runs CONFIG`). A configuration holds no code and is never tuned, and
`tools/verity/cli/verity_cli/configurations.toml` holds each file's hash. A `verity/config/v0` file has no table to run
from, so `verity run` refuses it (`no-table`); a list's, `verity/config/v1`, runs the list's spec on the loop, the
file stating the auditor's parameters of each entry and its bindings each party's device and the rest of the run's
parameters (`verity_cli/run.py`'s docstring). Each file's machines are names the deploy bindings bind (`tools/verity/cli/README.md`): `prover-node`
holds the developer's subparties, `gate-host` the challenger and the network attester, `auditor-host` the memory attester,
the bandwidth verifier and the verifier, and remote's `auditor-remote` the auditor's parties off the site. `--here` runs
every machine's parties on this host, at the running tree's commit.

| file | what it shows | command | how far it runs and is proved |
| --- | --- | --- | --- |
| `remote.toml` | remote (`verity/remote/v1`): SPOT, PoUW's Pearl+ run verdict and the inference-only policy, with no auditor's device at the site | none: `verity run` refuses it (`no-table`) | not run; its parameters stand for remote's |
| `onsite_full.toml` | onsite (`verity/onsite/v1`): SPOT, PoUW's Pearl+ run verdict, the inference-only policy, the network attester and the memory wipe, PoUS at 320 challenges and PoUB; the memory attester's keys for PoUS and the wipe pinned | none: `verity run` refuses it (`no-table`) | not run; its parameters and pins stand for onsite's |
| `remote_list.toml` | remote's list on the loop (`Core.Remote.V1.list`): its verifier and its prover, the prover as one subparty for each entry where the bindings say so | `verity run benchmarks/runs/remote_list.toml --here --bindings FILE`; `verity bench lists remote --apart` makes an epoch, writes the bindings and runs it | run on a CPU at the lists benchmark's cheap parameters, the auditor's stated here, every party in a process of its own over loopback TCP; proof `none`: remote has no guarantee in Lean (`verity/protocols/remote/verifier/lean/README.md`, "The open gap") |
| `onsite_list.toml` | onsite's list on the loop (`Core.Onsite.list`): its verifier, prover, network attester and memory attester | `verity run benchmarks/runs/onsite_list.toml --here --bindings FILE`; `verity bench lists onsite --apart` | as remote's list, proof `none`; on a small machine a round's time limit can refuse it on real clocks |
