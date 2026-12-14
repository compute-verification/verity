# security/Properties: what the code does

This tree states what the code's Lean functions do: the checks each protocol runs. Each statement is listed in
`security/Properties/lean-audit.json` and proved under `security/Proofs/Properties/` (`proved_in`). The tree is the
package `security_properties` (`security/Properties/lakefile.toml`). [`security/README.md`](../README.md) has the
argument and what code outside `security/` may do.

## Try it

~~~sh
git grep -n "^def .* : Prop" -- security/Properties/Pous.lean
~~~

This lists the statements PoUS's root module makes about its code, each with its line. It needs only the checkout.

## Who may import it

- `Proofs.*` imports it, and nothing else: `security_proofs` is the one package that requires it
  (`security/Proofs/lakefile.toml`).
- It requires `security` and, by path, the code packages it states properties of (`security/Properties/lakefile.toml`).
  No module here imports one of `Proofs/` (`trees` in `security/lean-audit.json`).
- `layers` in `security/Properties/lean-audit.json` lists what each module prefix may import: the definitions and the
  code a property is about, never a proof.
- The Lean check (`tools/verity/lean/check.py`) fails on an import outside `layers` or `trees`.

## Areas

An area is a directory, a root module, or both; the code it is about is named by its Lean root. Its owner is read
from the registry, path by path: `research msg owners PATH`.

| Area | What it states |
|---|---|
| `ResourceAccounting/` | `Poub`'s verdicts, the joint period's bridges, a registered circuit's proof blocks and space |
| `Certifier/` | The certificate and records checks (`NetworkCheck`), the network attester |
| `Core/` | The evaluator's primitives and the hardware description's fold and check are `Definitions.Core`'s |
| `Flock/` | The circuit a registered Flock circuit file describes; the verifier's two fixed nets build |
| `Hash/` | Core's identity hash is Flock's SHA-512 |
| `InferenceOnly/`, `InferenceOnly.lean` | What the inference-only check's verdicts mean (`InferenceOnlyCheck`) |
| `Pous/`, `Pous.lean` | PoUS's setup, timed audit, period and wipe (`PousCheck`, `MemoryChallenger`) |
| `Pouw/`, `Pouw.lean` | PoUW's execution phase, its check, commitments, credit and period (`PouwWindow`, `PouwVerifier`) |
| `Spec/`, `Spec.lean` | A spec on the one loop: what a list's verdict and a stated spec's accept, and the game of a spec's order with its honest run (`Runtime.Build`) |
| `Spot/`, `Spot.lean` | SPOT's one-stage audit: its verdict, sample, plan check and wires (`Spot`) |
| `System/` | A protocol's audit of the machines at its deployed check, over a run (`Definitions/System`): PoUS's period |
| `Verity/` | Soundness at a composite's compiled verifier ([README](Verity/README.md)) |
| `Annot.lean` | The description-level annotation check's property (`Flock.AnnotExpand`) |
| `Attest.lean` | A party's signed period roots and liveness records (`Attest.Period`) |
| `Challenger.lean` | Coins from the device's log: what a sample's coins are (`Spot.OneStageZk`) |
| `Composition.lean` | The composition of core protocols (`CoreComposition`) |
| `ZkServer.lean` | The outer prover's record (`ZkServer.Record`, `ZkServer.Release`) |
| `NetworkPeriod.lean` | The network period check's bound (`NetworkCheck.Period`) |
| `NetworkScan.lean` | The rows form's scan fits its layout (`NetworkCheck.Period.scanOf`) |
| `Remote.lean`, `Remote/` | Remote's acceptance and the inference-only policy (`CoreRemoteComposition`); the policy's spec, and remote's for the policy's run inside it, are sound in a spec's game |
