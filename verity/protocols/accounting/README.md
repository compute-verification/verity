# accounting

The accounting layer establishes, over a monitoring period, how much of the hardware's compute, memory and network the
declared circuit accounts for. Each of its protocols audits one resource on the one circuit and commitment the proof
layer gives, its attester a part of it, and the layer hands the policy layer verified properties of blocks, and nothing
else.

The guarantee: `Verity.Guarantees.Exhausted` (`security/Definitions/Model/Resources.lean`); what a scheme gets back
from its audit is `Verity.Scheme.GetsBack` (`security/Definitions/Core/Scheme.lean`).

Not yet: compilation, which comes first, has no directory and accepts every circuit (`../run/period.py`).

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| a scheme | what a protocol declares to the layer (its blocks and each one's cost, its conditions on the log, its charges, its settings) and the bound it gets back | `scheme.py` |
| the declarations | each scheme's name, the one a configuration lists, to the module that registers it | `../run/schemes.py` |
| the account | what each protocol's published amounts are about, and the rows an auditor reads (`core_account`, Lean) | `verifier/lean/` |
| PoUW | compute: credits the registered model's matrix products (`pearl-plus`) | `compute/pouw/` |
| PoUS and the memory wipe | memory: the bits of the registered values the memory held through a session (`pous`), and the wipe (`wipe`) | `memory/pous/` |
| PoUB | memory: the bits of a registered store read from memory, epoch by epoch (`bandwidth`, `poub`) | `memory/poub/` |
| network attestation | network: every byte in and out, through the auditor's network attester (`network-attester`) | `network/` |
| the auditor's devices | the memory attester and the network attester, each inside its protocol | `memory/pous/attester/`, `memory/poub/attester/`, `network/attester/` |

## What varies

| implementation | `tools/verity/configurations/remote.toml` | `tools/verity/configurations/onsite_full.toml` |
| --- | --- | --- |
| `pearl-plus` | exists | exists |
| `pous` | never written | exists |
| `wipe` | never written | exists |
| `bandwidth` | never written | exists |
| `poub` | never written | never written |
| `network-attester` | never written | exists |

exists: the configuration lists the scheme; never written: it does not.

A new implementation supplies: one `scheme.py` that registers a `Scheme` under its name, a line of `DECLARATIONS`,
its Lean check under its `verifier/lean/` and, for an auditor's device, its `attester/`.
Fixed for every implementation: the declared circuit with its blocks, the commitments to its values, the
challenger's coins and the one sampling design over all blocks, which the proof layer gives and no scheme owns.

## Interfaces

- From the workload: the one declared circuit and its committed values (`verity/commitments/periods/interface.py`).
- From the configuration: each scheme's settings (its `[params]`). The coins and the order are each protocol's own
  rounds'; a served period's stages still run in `run_period`'s order (`../run/period.py`).
- It gives: each scheme's `Bound` (`bound`) and the first-level blocks it credits (`credited`), which the integrity
  profile takes.

## Try it

~~~sh
python3 -m verity.protocols.run.schemes pearl-plus protocol
~~~

It needs no GPU: it prints the id of the Lean check that decides the scheme, `verity/pouw/pearl-plus/v1`; a name no
module declares exits 2 and lists the declared ones.
