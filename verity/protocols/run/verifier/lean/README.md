# core_composition: the lists' rule and the older composition

This package holds two things. The lists' rule (`Composition.allOf`, `List.lean`) is what remote's and onsite's lists
are made of (`Core.Remote.V1.list`, `../../../remote/verifier/lean/CoreRemote.lean`; `Core.Onsite.list`,
`../../../onsite/verifier/lean/CoreOnsite.lean`): the paragraph "The lists' rule" below. The older composition,
`product` and `tiedSameB` over `Core.Protocol`, described first, is one verdict over the same subprotocols' cases;
`CoreRemoteComposition.lean`, `CoreOnsiteComposition.lean`, `Core.Composites` and `security/Properties/Composition.lean`
read it, and through them the served period's verdict (`benchmarks/one_stage/composite.py`) and the deployed
guarantees. Three Lake packages hold them, each on the core interface
(`../../../interface`) by path, with no Mathlib: `core_composition` also on the base package (`core_base`: canonical JSON, bytes and SHA-512), onsite and remote also on Flock's verifier and their
subprotocols' packages:

- `core_composition` (here, lib `CoreComposition`, namespace `Core.Composition`): the lists' rule (`List.lean`);
  `product id subprotocols`, the `Core.Protocol` of the older composition, with its verdict rule, its formats and the commitment's binding (`Product.lean`);
  `same id ss components`, the product whose subprotocols `ss` must commit to one record (`Same.lean`), and `tiedSame id
  ss ties components`, `same` whose subprotocols of each tie must name one value (`TiedSame.lean`); all over blobs
  (`Blobs.lean`). The stub subprotocols and the `#guard`s that pin the rules are the protocol examples' test package's
  (`tests/verity/protocols/lean/ProtocolExamples/Stubs.lean`, `CompositionGuards.lean`).
- `core_onsite` (`verity/protocols/onsite/verifier/lean`): onsite's list, and its older composition `Core.Onsite.protocol` (`verity/onsite/v1`): SPOT, the inference-only policy,
  Pearl+'s run verdict, PoUS, PoUB-P2 (on PoUS's store), network attestation and the memory attester's
  wipe, the policy and SPOT on one registration record, Pearl+'s run on it and its W the one it is chained after, as at
  remote v1, and PoUS and PoUB-P2 on one store (a `tiedSameB`).
- `core_remote` (`../../../remote/verifier/lean`): remote's list, and its older composition `Core.Remote.V1.protocol` (`verity/remote/v1`): SPOT,
  the inference-only policy and Pearl+'s run, the policy and SPOT on one registration record and the run's
  commitment naming it (a `tiedSameB`); and H1's development executable `Core.Remote.protocol` (`verity/remote/v0`),
  with PoUW's period in Pearl+'s place and every window of the period on that record, which no configuration names.

The older composition's rule and formats are written once, over any list of subprotocols, and its values differ in
their id and subprotocols. Each one's executable is the core CLI (`onsite id | check | serve`,
`remote id | check | serve`), and its `serve` is what the difftest drives.

**The lists' rule (`List.lean`).** `Composition.allOf id entries` is the list of its entries' specs on one
statement (`Core.Spec.all`, `Core.Spec.on`), which the prover says as the run's first message (`Core.Spec.adaptive`;
where an attester is in the run, the verifier then sends it to every party): one run of each entry's spec, and then
the verifier's bit, 1 where every run was accepted, so an undecided subprotocol is no accept. A tie is no check of the
list's. The list's statement (`Statement`) holds each tied value once, by name, with what each subprotocol's check
publishes, and each entry's statement is built from it. A run's parameters hold no statement: the record holds it as
the run's first message, and the bit is about it. An entry (`entry`, `Entry`) is any spec whose last round also holds its own case, read from
what the verifier holds of the run, to the statement's values (`Core.Spec.also`, `named`; a case that names another is
a `STRAY`): a subprotocol's own rounds (`Entry.ofRun`, the case read from the run), or its check on a case made before
the run (`Entry.ofCheck`), which every entry of `Composition.all id ss ties components` is, the record of `ss`
(`RECORD`) and each tie of `ties` its values. The older composition's commitment, the binding of the digests, is no message
of the list: each subprotocol's commitment is the first message of its own run. `Core.Remote.V1.list`,
`Core.Onsite.list` and `Core.Onsite.countedList` are the three, read off the `tied`, ties and components the protocols
read, and `remote-v1 spec`, `onsite spec` and `onsite-counted spec` host them (`ids`, `serve`). Pearl+'s run is its
own rounds in remote's list and in onsite's (`Core.Remote.V1.workOf`): its spec's run after the epoch is served
(`PouwVerifier.PearlPlus.RunSpec.afterServing`), which opens with the salt session's commitment the verifier's
device kept from the run before serving, which opens the epoch before the list's run: the window record the passes
fix under that salt is a value the list's statement states. In onsite's list so are the network period,
with the network attester a party, and PoUS, PoUB and the wipe, with the memory attester a party
(`Core.Onsite.entries`). The policy's and SPOT's entries, and every entry of `countedList`, are checks. `onsite spec`
also hosts PoUS's, PoUB's and the wipe's entries alone, as a list on one statement that states the
store once (`Core.Onsite.memory`, `verity/onsite/memory/v1`). `product spec` hosts the two lists
(`Core.Composites.lists`) and three that are no list: registration's log's check and PoUS's setup, each run once
before the period, and Pearl+'s run, which its parameters before the epoch run before the list's
(`Core.Composites.specs`). These are what `verity.build.build` gives a configuration's parties to walk. A list holds
one run of each subprotocol: no registration read once at its head, and no loop over a monitoring period's epochs.

These two older compositions are the only ones a verifier runs. `product IDS id | check | serve` (`verity/protocols/onsite/verifier/lean/CoreComposites.lean`,
`Core.Composites.ofIds`; its Python, `verity.build.COMPOSITES`, holds a v0 configuration's subprotocols) is each one's
CLI for its subprotocols, in any order, and refuses every other set, since protocol soundness covers only onsite and
`verity/remote/v1`: H1's `verity/remote/v0` is refused, and runs only as its development executable. Remote's plain
sibling (`Core.HardwareDescription.Registration.Composite.plain`, the inference-only policy's rows check in v0's place) is refused by
name until its soundness is proved (`Core.Composites.plainRefusal`).

Their security argument, layer by layer from one proof to the training slowdown, is the remote protocol's README
(`verity/protocols/remote/verifier/lean/README.md`, "The security argument, end to end"); onsite shares its layers and adds its own subprotocols'.

## The older composition

The JSON key `components` below is the wire format's name for the list of subprotocols.

| input | format |
| --- | --- |
| params | `{"components":[{"id":ID,"params":PARAMS},...]}`: exactly the product's subprotocols, in the order of their ids |
| commitment | 64 bytes: SHA-512 of the product's id, a zero byte, and `{"components":[{"commitment":HEX,"id":ID},...]}`, the subprotocols' digests in order (`bind`); the product's own digest |
| evidence | `{"components":[{"commitment":HEX,"evidence":HEX,"id":ID,"params":PARAMS},...]}`: each subprotocol's case (what its own `serve` reads), under its id, in the same order |

All three are canonical JSON or bytes, and an object with a key missing or a key more is refused. The check runs each
subprotocol's `answer` on its case, then decides, reject first:

| the subprotocols' answers | the older composition |
| --- | --- |
| any rejects, whatever the others answer | reject |
| the cases don't fit (a subprotocol unknown, missing, repeated or out of order, or a case under other params) | reject |
| the cases fit, and the subprotocols tied to one record committed to two (one record, below), whatever they answer | reject |
| none rejects, and the commitment isn't the binding of their digests | reject |
| none rejects, the commitment binds them, and some is undecided | undecided |
| every one accepts, and the commitment binds them | accept |

Any rejection rejects, even when another subprotocol is undecided: otherwise a prover could hide a rejection by leaving
another subprotocol undecided. And every subprotocol counts: each one's rejection rejects the product.

On acceptance the product makes public each subprotocol's public outputs and keeps each one's profile, both as JSON objects
keyed by the subprotocol's id. On rejection or undecided nothing is public.

`Properties.Composition` (`security/Properties/Composition.lean`, proved in `security/Proofs/Properties/Composition.lean`)
states the accept row against this code. `answerAccepts` covers every `Core.Protocol`: what `answer` accepts decodes,
and its check accepts it. `acceptMeans` covers `Core.Composition.check`: what it accepts fits the composition, every
subprotocol accepts its own case, and the commitment is `bind` of the subprotocols' digests.

## Subprotocols

| subprotocol | onsite | remote | `Core.Protocol` | id |
| --- | --- | --- | --- | --- |
| network attestation (over the period: its execution phases of transfer blocks certified and proved, and the bound `K` on what left the site) | yes | | `NetworkVerifier.Period.protocol` (`network_verifier`, `../../../accounting/network/verifier/lean`) | `verity/certifier/v0` |
| SPOT (the audit on the proofs themselves, one-stage v2's, which it reads as blobs; one-stage v1 and the recursive audit, which its soundness doesn't cover, refused, and the two-stage audit built and refused by name, `Spot.Levels.TWO_LEVELS_REFUSED`, until a soundness theorem covers its accept) | yes | yes | `VStar.Recursive.Sampled.protocol` (`core_vstar_recursive`, `../../../proof/spot_flock/verifier/lean`) | `verity/sampled-proofs/v1` |
| PoUW (Pearl+'s run verdict: a workload's retained passes sampled at δ, its credit at Pearl's assumption) | yes | yes | `PouwVerifier.PearlPlus.Protocol.protocol` (`pouw_pearlplus`, `../../../accounting/compute/pouw/verifier/lean/pearlplus`) | `verity/pouw/pearl-plus/v1` |
| PoUW's period credit (the period's windows credited all or nothing), H1's development executable's work | | | `PouwVerifier.Period.protocol` (`pouw_verifier`, `../../../accounting/compute/pouw/verifier/lean/check`) | `verity/pouw/period/v1` |
| the inference-only policy (its check: the registered circuit's division into inference blocks within their gate and unregistered-input budgets, and the provenance of the registered information) | yes | yes | `InferenceOnlyVerifier.Protocol.protocol` (`inference_only_verifier`, `../../../policy/training_detection/inference_only/verifier/lean`) | `verity/inference-only/v0` |
| PoUS (its check of a run) | yes | | `PousVerifier.RunProtocol.protocol` (`pous_verifier`, `../../../accounting/memory/pous/verifier/check`) | `verity/pous/p2/v4/run` |
| PoUB-P2 (its session over PoUS's store) | yes | | `Poub.P2Protocol.protocol` (`poub`, `../../../accounting/memory/poub/verifier/lean`) | `verity/remote-bandwidth/p2/v0` |
| the wipe (the memory attester's streamed-label wipe of the period) | yes | | `MemoryAttester.WipeProtocol.protocol` (`core_memory_attester`, `../../../accounting/memory/pous/attester/lean`) | `verity/wipe/v0` |

Every subprotocol of both products is ported to its own `Core.Protocol`.

A subprotocol without a port is a stub, `Core.Example.protocol` under an id that says so
(`tests/verity/protocols/lean/ProtocolExamples/Stubs.lean`). A port replaces
its stub in `Core.Onsite.components` and `Core.Remote.components` with its own `Core.Protocol` value, its package a
`[[require]]` of each product, keeping each list in the order of its ids (`ordered`, which each product's `#guard`
checks), and deletes the stub. The difftest's reference (`tests/verity/protocols/run/verifier/lean/reference.py`) replaces the stub's mirror with the port's
own Python (`Ported`), or its Python's answers on cases made once (`Recorded`), and its cases come from the port's own
difftest or its period hook.

The inference-only policy has no rounds and reads no coins. Its case is the registered circuit, the policy's budgets and
the registration log before the run (params), the run's own registration record (commitment: its digest is the one
SPOT's audit commits to) and the division with θ and θ's provenance (evidence). It accepts exactly
when the record names the registered circuit (its `program` is the circuit's SHA-512, as SPOT's audit asks of its
own record) and the policy's check (`InferenceOnlyVerifier.Theta.evaluate`) finds that the division complies. Each product ties
the policy's record to SPOT's (one record, below), so the circuit the policy checked is the one SPOT
audited.

A stated exception: the policy's v0 publishes the division and each inference block's profile (its gates and
unregistered-input bits) in the clear. Both products compose it for one run of record only, as an exception to
everything-zero-knowledge, and v1's private form (the division committed under hiding leaves, compliance proved, a
padded profile) replaces it. `tests/verity/protocols/run/verifier/lean/test_inference_only_not_composed.py` refuses any protocol that publishes
private data among the products' subprotocols unless its `KNOWN` lists it with its reason, and `KNOWN` only shrinks;
`benchmarks/one_stage/composite.py` writes the exception's line into the record it renders.

A subprotocol that reads blobs (`Core.BlobProtocol`, the content-addressed files beside its three byte strings) makes the product one too: `productB` (`CoreComposition/Blobs.lean`) hands the caller's blobs to
every subprotocol, those that read none ignore them (`Protocol.withoutBlobs`), and on the blobs it is `product` of its
subprotocols on them (`productB_on`). `onsite check P C E [BLOB ...]` reads them after the evidence, and a `serve` case
carries them as hex under `blobs`.

## One record

Every subprotocol whose commitment is the run's record must commit to the composition's one. `same id ss components`
(`sameB` over blobs) is the product of the subprotocols, except that once the cases fit, subprotocols `ss` that didn't
all commit to the first one's digest reject it whatever the subprotocols answer (`strays`: `record: s committed D, t
committed D'`); one whose commitment doesn't decode rejects as a subprotocol. Its formats are the product's. Each
product is one:

- remote, `tiedSameB "verity/remote/v1" [verity/inference-only/v0, verity/sampled-proofs/v1] [run, executionPhase] components`
  (and H1's development executable, the same over `verity/remote/v0` with `[executionPhases]`), whose policy and SPOT
  each commit to the run's registration record (in either form, the one-stage audit's);
- onsite, `tiedSameB "verity/onsite/v1" [verity/inference-only/v0, verity/sampled-proofs/v1] [store, run, executionPhase]
  components` (`Core.Onsite.ties`), whose policy and SPOT each commit to the run's registration record (in
  either form, the one-stage audit's).

Each product's `#guard`s pin that two records reject it with the policy among the subprotocols. Onsite's network
attestation names one record a window, in their evidence and their period commitment, so they join the check
when each window's record names the registration log's head (`Core.Registration`, `../../../registration/verifier/lean`), which then is the one
every subprotocol names.

A tie (`Tie`, `Tie.lean`, which holds it and a case and imports nothing, so the lists' rule reads no older
composition) is the values each named subprotocol reads off its own case (its commitment's bytes, or its
evidence's) with its own decoder, which must all be one value (`Tie.strays`: `what: s and t named different values`,
neither value, which can be witness). `tiedSame id ss ties components`
(`tiedSameB` over blobs) is `same` with its ties held (`holdTies`): a verdict of `same` that isn't a reject becomes a
reject when a tie strays, and a reject stays itself. Onsite's ties are `Core.Onsite.store` and remote v1's two (below), read
from `core_remote` rather than restated; `Core.Onsite.store` puts PoUS and PoUB-P2 on one store: the root
of `C*` PoUS's setup published (its commitment's `root`) and the root PoUB-P2's registration names (its commitment's
`root`; the case's params' `store_root`, which `Poub.P2Protocol` refuses unless it is that root, is PoUS's). PoUB's generic session (`verity/remote-bandwidth/v0`), whose payload
root is its own salted tree's, is not a subprotocol. Once the log exists, both read the store's hardware entry.
Remote v1's ties put Pearl+'s run on the policy's record (`Core.Remote.V1.run`) and the policy's record right after the
window record Pearl+ holds the run's passes to (`Core.Remote.V1.executionPhase`). H1's development executable's one tie,
`Core.Remote.executionPhases`, puts every window of PoUW's period on the policy's record: the digest of the
record the policy's commitment is, and the digest of each window's Commit record as the period's credit reads it
(`PouwVerifier.Credit.commitOf?`). The period's own commitment is the auditor's ledger, so it can't join `same`.

## The difftest

`uv run tools/check/suites.py verity-core-composition` builds `onsite` and `remote` and drives each one's `serve`
through the harness's `ProtocolPort` (`../../../../../tools/difftest/python/verity_difftest`), holding every field of each outcome but its reason, on
refusals only (no accepting onsite or remote run is compared), to `tests/verity/protocols/run/verifier/lean/reference.py`: the composition rule above, over the harness's framing of the core interface
(`verity_difftest.protocol.answer`), and each subprotocol's own Python, which that subprotocol's own difftest holds its
Lean to:

- PoUW's period: `period_check.case_twin`, with `credit.commit_of` reading each window's Commit record for remote's tie;
- SPOT: its form's split (`spot`) over one-stage v2's decoders and checks before the proof check
  (the challenger's coins and coin trees, the registered file, the proofs' blobs) and then the one-stage difftest's
  `check`, on v2's audits whose sample at the challenger's coins is empty, those with one break each (`V2_BREAKS`, among
  them v1's params or evidence, refused by name) and v1's audits with one or two changes under the form `one-stage`
  (refused as v1's), the recursive form's params refused by name, whether or not they name its files, and the
  two-stage form's evidence up to its keys (its params are outside the mirror);
- network attestation: its period difftest's `reference`, the Python mirror over the network attester's certificates and
  one-stage's answers, on small signed periods from its `build`;
- the inference-only policy: its protocol difftest's `reference`, the policy's Python check (`check_theta`) behind
  the protocol's decoders, on θ's provenance difftest's declarations with at most one change, from its `drawn`, or on
  the one-stage audit's own registered circuit and record (`policy_on`);
- the wipe: its mirror, `wipe_protocol_case.answer`, on signed wipes from its `case`;
- PoUS and PoUB-P2: their Python verifiers' answers on one committed `C*` (`tests/verity/protocols/run/verifier/lean/periods.py`: `pous.period_prover.audit`
  signed at its deployed parameters, honest and cheating, and an honest run on another store; PoUB-P2's sessions over
  that `C*`, honest, cheating and unverified, as `p2_case` answers them), whose Lean their packages' difftests hold to
  those verifiers (`../../../../../tests/verity/protocols/accounting/memory/pous/verifier/check/test_run_protocol.py`, `../../../../../tests/verity/protocols/accounting/memory/poub/verifier/lean/test_p2_case.py`).

Hypothesis samples 1000 cases a product (seed 0), and fewer in the short form each thousand-case test has (`FEWER`),
which a check that leaves the test out still runs: each subprotocol's case accepts, rejects, is undecided or fails to decode
(one sample in six every one aimed at acceptance, one in six all but one, which is aimed at undecided; the inference-only
policy is never undecided), every case hands the subprotocols the same blobs, and the composition's inputs, its blobs or
the case itself are often broken. SPOT's cases are all refused (v1's audits, refused by name, and v1's audits
with one or two changes), so every product's case rejects in the difftest and no tie decides a verdict there; the
ties' refusals are pinned by each product's `#guard`s. `test_spot_refuses_one_stage_v1` shows remote and
onsite refusing v1 by name with every other subprotocol aimed at acceptance, in Lean and Python. Often the tied
subprotocols are put on one record (`one_record`), and otherwise they mostly commit to two, which the product refuses.
On one record the policy declares the one-stage audit's own circuit on its record, which it accepts. An honest period's
windows each name their own Commit record, not the audit's, so remote's development `executionPhases` tie refuses them,
and a period whose windows are put on the audit's record (`windows_on`) refuses itself.
`test_remote_refuses_two_records_and_else_keeps_the_products_verdict` shows that the record checks change no other
verdict of remote's. Onsite's PoUS and PoUB-P2 cases are on one store, but for PoUS's honest run on another
(`periods.OTHER_STORE`, a quarter of its cases aimed at acceptance), which onsite refuses beside PoUB-P2's unless it
rejects already; `test_onsite_refuses_a_stray_tie_and_else_keeps_its_verdict` shows that its two ties' refusals change
no other verdict. A case that names PoUB-P2's by the generic audit's id is refused, as no subprotocol.
`product` names the two older compositions and refuses every other subset of their subprotocols
(`test_product_names_only_the_composites`, H1's development executable's among them), and over onsite's
subprotocols its `serve` gives onsite's verdicts (`test_product_over_onsites_subprotocols_is_onsite`); remote v1's has
no difftest until Pearl+'s run has reference cases.

A bare `uv run` inside this directory stops its workspace search at `tests/verity/protocols/pyproject.toml`; run the suite
through `suites.py`, or `pytest` with the workspace's `.venv`.
