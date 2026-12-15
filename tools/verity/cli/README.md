# `verity`

`verity` is the repository's one command. It does no work of its own: each subcommand hands off to the tool that does
it, such as the check, a benchmark's runner, Flock's Lean verifier or a configuration's parties.

## Try it

~~~sh
uv run verity --help
uv run verity run benchmarks/runs/onsite_full.toml --dry-run
~~~

The first prints every subcommand with a line each. The second resolves onsite's eight parties and the
channels between them and runs nothing: it prints a `PLAN` line for each party, a `CHANNEL` line for each channel, and a
`DRY` line with the counts and the bindings still missing. Neither needs a GPU.

## What it runs

| Command | What it hands off to |
| --- | --- |
| `verity check` | The whole check, or with `tests`, `circuits` or `lean` only those parts of it. |
| `verity ci` | The check's recent runs, and one run's steps. |
| `verity tasks`, `verity graph` | The check as a graph of tasks: listed, or one task run here. |
| `verity bench NAME` | A benchmark's runner. |
| `verity calibrate NAME` | A calibration's runner. |
| `verity run CONFIG` | A configuration's parties on the machines this host stands for (an `--on` for each), and its verdict. Under `--here` this host stands for every machine the configuration places parties on, with the running tree's commit as its program. Remote's and onsite's configurations are in `benchmarks/runs/`; a list's (`verity/config/v1`, `*_list.toml`) runs the list's spec on the loop, each party in a process of its own, and so does the configuration of a spec that is no list (`registration.toml`, `pous_setup.toml`, `pearl_plus_before.toml`). |
| `verity config` | Writes, checks or hashes a configuration. |
| `verity verify proof` | Flock's Lean verifier, with its own arguments. |
| `verity lean try FILE`, `verity lean deployed` | One Lean file elaborated, the edit loop; the deployed guarantees' rows from the locks. |

In a benchmark's or a calibration's NAME, a `-` stands for a `_`. `verity run`'s options, what it prints and its exit codes are in its module's
docstring (`verity_cli/run.py`).

## Running a configuration on machines

A configuration names roles, not hosts. Onsite's places the developer's parties on `prover-node`, and the
auditor's on `gate-host` and `auditor-host`. A bindings file (`--bindings FILE`) gives each party's hosts, addresses and
gate commands, so binding another host changes no hash. On the developer's node, then on the auditor device:

    verity run benchmarks/runs/onsite_full.toml --on prover-node --bindings BINDINGS --state STATE
    verity run benchmarks/runs/onsite_full.toml --on auditor-host --state STATE

The gate's sides start when the developer's pieces open them.

Under `--here`, every party runs on this one host, and the record says coins `simulated`, since the challenger shares the
developer's host. The bindings a party started first writes are bound for the others (`verity_cli/run.py`'s
docstring); the served table starts none yet, so the gate's still come from `--bindings`:

    verity run benchmarks/runs/onsite_full.toml --here --bindings BINDINGS --state STATE

## Running a list on the loop

A list's configuration (`benchmarks/runs/remote_list.toml`, `onsite_list.toml`) places the list's own parties and
states the auditor's parameters of each entry (`[params."ENTRY-ID"]`), and its bindings give each party's device, its
subparties and the rest of the run's parameters, which the lists benchmark writes beside the epoch it makes. Each role
here listens on a socket `verity run` binds at its address and hands its process, so an address may be port 0:

    verity bench lists remote --apart --out OUT
    verity run benchmarks/runs/remote_list.toml --here --bindings OUT/bindings.toml --state STATE

PoUS's setup's configuration (`benchmarks/runs/pous_setup.toml`) names a spec that is no list: its `[params]` are the
spec's own, and the lists benchmark runs it before onsite's list, the verifier's device keeping what it publishes in
the state directory onsite's list's verifier is bound to:

    verity bench lists onsite --apart --out OUT
    verity run benchmarks/runs/pous_setup.toml --here --bindings OUT/setup/bindings.toml --state STATE

Pearl+'s run before an epoch is served is another (`benchmarks/runs/pearl_plus_before.toml`, the spec with its
statement said first, at `[params.before]`): the lists benchmark runs it under `--apart` before it serves the epoch,
the prover's transcript in STATE holding the salt coin it serves under:

    verity run benchmarks/runs/pearl_plus_before.toml --here --bindings OUT/before/bindings.toml --state STATE

Registration is the third (`benchmarks/runs/registration.toml`, the log's check with its statement said first): its
`[params]` name the list whose log it is, and its bindings give the auditor's figures for the site, which hold a
figure TOML has no word for. Run the site example on its own to produce the bindings.

    verity bench lists registration --out OUT
    verity run benchmarks/runs/registration.toml --here --bindings OUT/registration/bindings.toml --state STATE
