# remote

Remote is the list an auditor with no devices at the site accepts: one spec, `Core.Remote.V1.list`
(`verity/remote/v1`), whose prover says the statement and then runs each entry's spec on it once, every party on the
one loop. Where it accepts, the policy, Pearl+'s run and SPOT each accepted on one statement that ties them together.

The guarantee: `Properties.Remote.Joined.RemoteHolds` (`security/Properties/Remote/Joined.lean`), proved from
`Properties.Remote.CallerCheckSound`; its lock lists it unstated. The deployed `Verity.remote_soundness_of_subprotocols`
reads the older composition.

Not yet: the served period's verdict is the older composition's, and only `verity bench lists` and `verity run` of a v1 file run the list.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the list | `V1.entries`, its ties (`V1.ties`), what each entry takes from the statement, and `V1.list` | `verifier/lean/CoreRemote.lean` |
| entry 0 | the inference-only policy (`policyOf`, `verity/inference-only/v0`): its check on a case made before the run | `verifier/lean/CoreRemote.lean` |
| entry 1 | Pearl+'s run after serving by its own rounds (`workOf`, `verity/pouw/pearl-plus/v1`) | `verifier/lean/CoreRemote.lean` |
| entry 2 | SPOT's run by its own rounds (`sampledOf`, `VStar.Recursive.SampledRun`, `verity/sampled-proofs/v1`) | `verifier/lean/CoreRemote.lean` |
| the list's rule | `Composition.allOf`: the statement first, one run of each entry, accept where every run accepts | `../run/verifier/lean/CoreComposition/List.lean` |
| the older composition | `V1.protocol`, a `tiedSameB` over the three checks, and H1's development `Core.Remote.protocol` (`verity/remote/v0`) | `verifier/lean/CoreRemoteComposition.lean` |
| its hosts | `remote-v1 spec` and `product spec` host the list; `remote-v1` and `remote` the older composition | `verifier/lean/RemoteV1Main.lean`, `../onsite/verifier/lean/ProductMain.lean` |
| the auditor's device | none at the site; the challenger answers SPOT's coins | `../run/verifier/live_challenger/` |

## What varies

| implementation | the policy's check | Pearl+'s rounds | SPOT's rounds | on the one loop |
| --- | --- | --- | --- | --- |
| `Core.Remote.V1.list` | exists | exists | exists | exists |
| `Core.Remote.V1.protocol`, the older composition | exists | never written | never written | never written |

A new implementation supplies: its entries (`Composition.Entry.ofCheck` or `ofRun`), its ties and the keys each entry takes from the statement.
Fixed for every implementation: the three subprotocols and their ids, and the ties `V1.tied`, `V1.run` and `V1.executionPhase`.

## Interfaces

- From the workload: the statement (`Composition.ListStatement`), the run's first message: `record`, the registration
  record the policy and SPOT commit to (`V1.tied`) and Pearl+'s run names (`V1.run`); `window`, the window record W
  Pearl+'s passes are held to, which the policy's record is chained right after (`V1.executionPhase`); each entry's
  public outputs; and what serving made, which the policy takes (`policyTakes`) and SPOT takes (`sampledTakes`).
- From the configuration: each entry's auditor parameters (`[params."ID"]` in `tools/verity/configurations/remote_list.toml`).
- It gives: the verifier's bit, and each entry's verdict by its id (`verity run`'s `VERDICT` line).

## Try it

~~~sh
uv run verity bench lists remote
~~~

On a CPU, with Flock's verifier built (`lake build` in `../proof/flock/verifier/`): one run of the list at cheap
public parameters, then one JSON line, `list`, each party's and subparty's `outcomes` (the verifier's
`{"bit": true, "reason": null}` where it accepts) and `seconds`; exit 0 where the verifier accepts.
