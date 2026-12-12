# onsite

Onsite is the list an auditor with devices at the site accepts: one spec, `Core.Onsite.list` (`verity/onsite/v1`),
whose prover says the statement, which the verifier sends to every party, and then runs each entry's spec on it once,
every party on the one loop. Where it accepts, remote's three entries and communication, space, bandwidth and the
memory wipe each accepted on one statement that ties them together.

The guarantee: `Properties.Onsite.Joined.OnsiteHolds` (`security/Properties/Onsite/Joined.lean`), proved from
`Properties.Remote.CallerCheckSound`; its lock lists it unstated. `Verity.verifier`
(`security/Properties/Verity/Game.lean`) reads the older composition.

Not yet: the served period's verdict is the older composition's, and only `verity bench lists` and `verity run` of a v1 file run the list.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the list | `entries`, its ties (`ties`), what each entry takes from the statement, and `list` | `verifier/lean/CoreOnsite.lean` |
| entry 0 | communication: network attestation over the period by its rounds (`communication`, `verity/certifier/v0`) | `verifier/lean/CoreOnsite.lean` |
| entry 1 | the inference-only policy's check, as remote's (`Core.Remote.V1.policyOf`) | `../remote/verifier/lean/CoreRemote.lean` |
| entry 2 | space: PoUS's run by its rounds (`space`, `verity/pous/p2/v4/run`) | `verifier/lean/CoreOnsite.lean` |
| entry 3 | Pearl+'s run after serving, as remote's (`Core.Remote.V1.workOf`) | `../remote/verifier/lean/CoreRemote.lean` |
| entry 4 | bandwidth: PoUB's P2 run on PoUS's store (`bandwidth`, `verity/remote-bandwidth/p2/v0`) | `verifier/lean/CoreOnsite.lean` |
| entry 5 | SPOT's run, as remote's (`Core.Remote.V1.sampledOf`) | `../remote/verifier/lean/CoreRemote.lean` |
| entry 6 | the memory attester's streamed-label wipe by its rounds (`wiped`, `verity/wipe/v0`) | `verifier/lean/CoreOnsite.lean` |
| memory alone | `memory` (`verity/onsite/memory/v1`): entries 2, 4 and 6 on one statement | `verifier/lean/CoreOnsite.lean` |
| the older composition | `protocol`, a `tiedSameB` over the seven checks, and the development `counted` (`verity/onsite/counted/v1`) | `verifier/lean/CoreOnsiteComposition.lean` |
| its hosts | `onsite spec` hosts `list` and `memory`, `product spec` both lists, registration, PoUS's setup and Pearl+'s run; `onsite`, `onsite-counted` and `product IDS` the older composition | `verifier/lean/OnsiteMain.lean`, `verifier/lean/ProductMain.lean` |
| the auditor's devices | the network attester and the memory attester, each a party | `../accounting/network/attester/`, `../accounting/memory/pous/attester/` |

## What varies

| implementation | checks on cases | runs by their rounds | on the one loop |
| --- | --- | --- | --- |
| `Core.Onsite.list` | exists | exists | exists |
| `Core.Onsite.protocol`, the older composition | exists | never written | never written |

A new implementation supplies: its entries (`Composition.Entry.ofCheck` or `ofRun`), its ties and the keys each entry takes from the statement.
Fixed for every implementation: the seven subprotocols and their ids, and the ties `tied`, `store`, `Core.Remote.V1.run` and `Core.Remote.V1.executionPhase`.

## Interfaces

- From the workload: the statement (`Composition.ListStatement`), the run's first message: `record` and `window`, as
  remote's; `store`, the root of PoUS's store that PoUB's registration names (`store`); each entry's public outputs;
  and what serving made, which communication (`communicationTakes`), the policy and SPOT take; bandwidth's
  registration is derived from PoUS's setup in its auditor's parameters.
- From the configuration: each entry's auditor parameters (`[params."ID"]` in `benchmarks/runs/onsite_list.toml`).
- It gives: the verifier's bit, and each entry's verdict by its id (`verity run`'s `VERDICT` line).

## Try it

~~~sh
uv run verity bench lists onsite
~~~

On a CPU, with Flock's verifier built (`lake build` in `../proof/flock/verifier/`): one run of the list at cheap
public parameters, the two attesters among its parties, then one JSON line, `list`, each party's and subparty's
`outcomes` (the verifier's `{"bit": true, "reason": null}` where it accepts) and `seconds`; exit 0 where the verifier
accepts.
