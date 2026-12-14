# Protocol soundness: start here

One theorem says what an accepted run of Verity guarantees, at each older composition's compiled verifier: the verifier accepts
while one of its subprotocols' claims fails with probability at most the sum of their errors. An older composition is named by the list of
its subprotocols' ids (`Verity.Registration.Composite`, `security/Definitions/Core/HardwareDescription.lean`), so the theorem holds at
every list, and onsite, remote and remote's plain sibling are three of them (`Composite.onsite`, `Composite.remote`,
`Composite.plain`). It is the union bound over
the list's subprotocols in one game, from each subprotocol's **target**, which it takes as a hypothesis until that
subprotocol's own proof discharges it. This page says where it is, what it reads and what it rests on.

Its verifier is the older composition (`Core.Protocol`), which the served period reads, not a list's run. Over a
spec and its loop, the game and a spec's soundness are stated (`security/Properties/Spec/`), and a list's soundness
from an entry's whose parties may be any and hold the prover (`Core.Spec.AllSoundWith`) is proved
(`Core.Spec.AllWith.allSoundWith`), with the verifier and the prover alone (`Core.Spec.AllSoundFor`) its corollary
(`Core.Spec.AllWith.allSoundFor`); their lock lists neither as a guarantee (`shape.frozen`: unstated).

**Imports.** These modules import what the `Properties.Verity` entry of `layers` lists
(`security/Properties/lean-audit.json`): the older compositions' compiled code, the definitions and the composition's
properties, never a proof. Their proofs (`security/Proofs/Properties/Verity/`) import them, and so do two readers of
`Sha512.lean`: `security/Proofs/ResourceAccounting/ReadUnit/Gates.lean` and `security/Properties/Spot/HistoryTable.lean`.

## The theorem

| Name | Statement | Proof |
|---|---|---|
| `Verity.soundness_at_of_targets : Verity.SoundnessOf` | at every list `k` of subprotocols' ids, `k`'s subprotocols' targets give `Vocab.SoundnessAt k` | `security/Proofs/Properties/Verity/Soundness.lean` |
| `Verity.soundness_of_subprotocols : Verity.Soundness` | `SoundnessOf` at onsite's list, from its seven targets | the same file |
| `Verity.remote_soundness_of_subprotocols : Verity.RemoteSoundness` | `SoundnessOf` at remote's list, from two targets and the two statements on the committed files | `security/Proofs/Properties/Verity/InferenceOnly.lean` |
| `Verity.plain_soundness_of_subprotocols : Verity.PlainSoundness` | `SoundnessOf` at remote's plain sibling's list, the rows check in v0's place, from its three targets | the same file |
| `Verity.Vocab.enforces` | an older composition's compiled verifier with `Vocab.SoundnessAt k` is one layer of the run (`Verity.Guarantees.VerdictEnforces`), at the sets its subprotocols' claims put what the machines computed in (`Verity.Guarantees.ClaimsComputed`, a premise) | `security/Proofs/Properties/Verity/Verdict.lean` |

The statements are in `Soundness.lean` (this directory). **Remote's**: for any device and any names `V` the subprotocols
define (`Vocab`), if SPOT and PoUW each meet their target at remote and the two statements on the committed files hold
(below), then at all parameters `θ`, committed files `F` and commitments `c` and for every prover strategy, the
probability that remote's compiled verifier (`Core.Remote.V1.protocol`, `verity/remote/v1`) accepts files that passed
the commit phase's check while SPOT's, PoUW's or the inference-only policy's claim fails is at most the three errors
at that strategy summed. Onsite's is the same conclusion over its seven, from its seven targets. Each takes its targets
by name, which are the target of every subprotocol its list names, `SoundnessOf`'s hypothesis (`Vocab.targets_remote`,
`Vocab.targets_onsite`).

**The two statements on the committed files** (`Committed.lean`). The policy's claim is on the case as sent, of which its target is proved
(`Vocab.inferenceOnlySound`); these are what that leaves unsaid of the committed files:

- `Vocab.ReadsByPath`, stated and not proved, and no statement's hypothesis yet: a wire is one commitment. On a play
  SPOT accepts, each reader unit's wired row reads, under the record's root for its writer's output field, the place its
  writer unit writes at the wire's closed form (`Circuits.Wire.leafAt`): `FlockProofs.Registered.check_ok` at wired
  ports, lifted to the record.
- `Flock.Bridge.GateARow`, proved (`Flock.Bridge.gateARow`, `Proofs/Flock/Bridge/GateARow.lean`): every proof block of
  the committed circuit has one gate for each of its file's rows, so `Γ`, which counts rows a block, counts the gates
  PoUW's claim counts. Being proved, it is no hypothesis of remote's soundness.

No clause of the conclusion reads either: the conclusion's clause for the policy is still on the case as sent.

The lock (`security/Properties/lean-audit.json`) records each with no named assumption among its hypotheses, which are
the targets, and with its two witnesses at the idle deployment (`Idle.lean`):
`*_honest`, every target holds at `Idle.unbounded`, and `*_nontrivial`, the conclusion fails
at `Idle.exact` for a verifier that accepts everything.

## The subprotocols each composes

`Verity.subprotocols k` (`Game.lean`) is the subprotocols the older composition at `k` composes: those whose compiled check's id
(`Subprotocol.idAt`) `k` lists. A subprotocol's compiled check is the same in every older composition but PoUW's, which is
Pearl+'s run verdict in one that lists Pearl+'s id and H1's period credit elsewhere (`Subprotocol.protocolAt`,
`Verity.component`), and the older composition's verifier (`Verity.verifier k`) composes the listed ones under the code's one
rule, with each tie between two it lists (`Verity.ties`). At onsite's and remote's lists it is the verifier the code
builds from that list (`Verity.ofIds_onsite`, `Verity.ofIds_remote`,
`security/Proofs/Properties/Verity/Soundness/Composite.lean`); the code builds no other (`Core.Composites.ofIds`), and
refuses the plain sibling's list by name until its soundness is proved (`Verity.ofIds_plain`). No compiled check carries
the rows check's id yet: the game reads it as `Verity.rowsCheck`, whose behavior nothing states (`rowsUnbuilt`, an
`escapes` entry of the lock), so its target there is proved only from the compiled check that replaces it. Its claim
there is `Verity.rowsHeld`, which nothing states either: v0's clause, which `Vocab.inferenceOnlySound` proves at an
older composition that lists v0 and not the rows check, would read no case at the plain sibling (`Verity.v0_not_mem_plain`,
`Vocab.holds_plain`, `Verity.not_inferenceOnlySound_hyp_plain`).

| Subprotocol | Target | Compiled check | Remote | Plain | Onsite |
|---|---|---|---|---|---|
| SPOT | `SpotSound` | `VStar.Recursive.Sampled.protocol` (id `verity/sampled-proofs/v1`): one-stage v2 (`Spot.OneStageZk`); one-stage v1 and the recursive audit are refused by name | yes | yes | yes |
| PoUW | `PouwSound` | `PouwVerifier.PearlPlus.Protocol.protocol` (`verity/pouw/pearl-plus/v1`): Pearl+'s run verdict, its claim in MACs | yes | yes | yes |
| the inference-only policy | `InferenceOnlySound` | `InferenceOnlyCheck.Protocol.protocol` (`verity/inference-only/v0`) | yes | | yes |
| | | `Verity.rowsCheck` (`verity/inference-only/rows/v1`): the rows check, not yet compiled | | yes | |
| PoUS | `PousSound` | `PousCheck.RunProtocol.protocol` (`verity/pous/p2/v4/run`) | | | yes |
| PoUB-P2, on PoUS's store | `BandwidthAuditSound` | `Poub.P2Protocol.protocol` (`verity/remote-bandwidth/p2/v0`) | | | yes |
| the network attester | `NetworkAttesterSound` | `NetworkCheck.Period.protocol` (`verity/certifier/v0`) | | | yes |
| the wipe | `WipeSound` | `MemoryChallenger.WipeProtocol.protocol` (`verity/wipe/v0`) | | | yes |

## How to read it

In this order:

1. **The game**, `Verity.Game` (`security/Definitions/Core/Game.lean`): the prover `send`s, the verifier flips a live
   `coin`, the game `ret`urns; a `Strategy` picks every message from the history, and `Game.prob` is the exact
   probability over the coins.
2. **The play** (`Game.lean`): the prover sends `θ`, `F` and `c` before any coin, then `Verity.play`, in which it drives
   the device (`Verity.releases`): each frame carries the bytes a release answers, then the device flips and releases
   its coins, and a refused frame ends the releases; the evidence comes last. `Exchange.sent` is what the older composition reads; `Accepts k` is its compiled verifier's verdict on it.
3. **`Vocab`**: the names each subprotocol defines, given until it defines them: v2's reading of the committed files, the
   positions, the coin families, the fixed extractor, each subprotocol's fixed collision finders and LMS forger, the gates
   computed, the world, and the published certificates, `δ`s, `ε_forge` and losses.
4. **The claims and errors**: `Vocab.Holds k θ F c σ a` is subprotocol `a`'s claim (SPOT's on the extractor's
   trace, the five period claims as `ResourceAccounting.PeriodLive.Holds`, the policy's as `Properties.Remote.PolicyHeld` of its own
   case in the play's messages (`PolicyCase`), the Program its check judges and no field of `Vocab`, the wipe's as
   `Verity.Wipe.OfRun.Kept`'s negation); `Vocab.Verdict` is `a` accepting its own case inside the older composition's acceptance;
   `Vocab.error` is `δ + ε_forge + loss` where the finders and forger meet their premises, `⊤` elsewhere.
5. **`Target` and `SoundnessAt`**: `Vocab.Target k a` bounds `Pr[Verdict ∧ ¬ Holds]` by `a`'s error at every
   `θ F c σ`; `Vocab.SoundnessAt k` bounds `Pr[Accepts k ∧ Registered ∧ ∃ a, ¬ Holds]` by the sum. The seven named
   targets are `Target` at one subprotocol each.
6. **The proof** (`security/Proofs/Properties/Verity/Soundness.lean`): `accepts_same` and `accepts_components` (at
   every list, the older composition's acceptance is a `same` composition and each subprotocol's on its own case, from
   `Properties.Composition`),
   then `prob_exists_finset_le`, the union bound. `sent_reachable` and `Vocab.accepts_reachable` say the event covers
   every input whose blobs begin with the committed files, so no input shape escapes it.

## Where each target is discharged

- **The five period subprotocols** (SPOT, PoUW, PoUS, PoUB-P2, the network attester): a target is the
  per-period guarantee `ResourceAccounting.PeriodLive.Sound` at `Vocab.live` (`Vocab.target_audit`;
  `security/Definitions/Compose/JointLive.lean`), so each discharges its target by proving that guarantee. PoUW's in
  an older composition that lists Pearl+'s id (remote, its plain sibling and onsite) is Pearl+'s claim in MACs instead, which
  reads `Properties.Pouw.PearlPlus`.
- **SPOT** at the one-stage form: `Verity.Sampled.spotSound_of_targets`
  (`security/Proofs/Properties/Verity/Sampled/Target.lean`) proves `SpotSound` at every list, for a vocabulary whose
  sampled fields are the deployment's sessions (`Sampled.Deployed`, `Sampled.Covers`), from the coupling at each session
  (`Sampled.CouplingTarget`). It reads Flock's knowledge soundness through one listed theorem,
  `Flock.SecurityProofs.SampledKSLiveV5`, at the session v2 sets up (`Sampled.Live.v5_at`); the rest it reads are
  lemmas instantiating that theorem's binders and the coupling's pieces. `Verity.Sampled.remote_soundness_deployedReady`
  (`security/Proofs/Properties/Verity/Sampled/OpensAt.lean`) states remote's soundness with it.
- **The inference-only policy**: `Vocab.inferenceOnlySound` (`security/Proofs/Properties/Verity/InferenceOnly.lean`)
  proves its target of the case as sent. Onsite's statement still takes the target; remote's proof applies it.
- **The others** are hypotheses of the theorem. Each subprotocol's own guarantee, in its own form, is in
  [the guarantees to read first](../../README.md#the-guarantees-to-read-first).

## What it rests on

The targets, and at remote the two statements on the committed files, are the theorem's only hypotheses. Three kinds
of assumption enter beside them, by their lock names:

- **SHA-512 collision resistance**, `Claims.ExpectedCR` (`ecr/sha-512`, `security/Definitions/Core/Interaction.lean`;
  `security/lean-audit.json`). It is asked only of each subprotocol's fixed finder: `Vocab.FinderCR` is
  `Claims.ExpectedCR` there, which bounds the finder's collision probability at `ε_cr`, its budget of SHA-512 calls
  over `2^256` (`Vocab.crBound`, `Vocab.finder_calls`), and where it fails the error is `⊤`. Further finders a subprotocol's bound reads (`Vocab.finders`) are held to the bound
  `ecr/sha-512` gives at their own budgets (`Vocab.finderCR`), and a second file with a registered digest enters the
  same way (`Vocab.fileFinder`, `Vocab.publicFinder`).
- **LMS unforgeability**, `Hash.Assumptions.LmsUnforgeable` (`euf-cma/lms-sha512-n64`,
  `security/Definitions/Hash/Assumptions.lean`; `security/Properties/lean-audit.json`). It is asked only of each
  subprotocol's fixed forger at the compiled LMS verifier (`Verity.lmsVerify`, `Vocab.Unforgeable`) and adds
  `ε_forge(t, Q)` to the error. A log a subprotocol's check reads that isn't the device's whole log is such a forgery,
  or a SHA-512 collision of the log's signed chain (`Vocab.Logged`).
- **The auditor's live-coin challenger**, `Verity.Assumptions.ChallengerLogsCoins`, `Verity.Assumptions.FlipsAfterRecorded`
  and `Verity.Assumptions.VerifierReadsLog` (`security/Definitions/Core/Assumptions/Challenger.lean`;
  `security/lean-audit.json`): the challenger logs every coin it releases, flips each only after what it samples is
  recorded, and the verifier reads coins only from that log. The game's device, each release's coins flipped uniformly after
  the bytes they answer, is the challenger they describe. They are stated over the challenger's log
  (`security/Definitions/Core/Challenger.lean`), not over `Verity.Game`, and are not hypotheses of the theorem; what they
  give is `Verity.Guarantees.SampleAfterRecorded` (`security/Proofs/Core/Challenger.lean`). The challenger is an auditor
  device (`trusted-device`, `Verity.Assumptions.TrustedDevice`).

Each subprotocol's own proof of its target adds that subprotocol's named assumptions.
