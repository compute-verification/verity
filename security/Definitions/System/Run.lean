module

public import Definitions.Core.Game
public import Definitions.Model.Amounts
public import Definitions.Model.Argument
public import Definitions.Model.Circuits
public import Definitions.System.Proof.Spot
public import Definitions.System.Proof.Recursion
public import Definitions.System.Accounting.Network.Count
public import Definitions.System.Accounting.Network.Coverage
public import Definitions.System.Accounting.Compute.Pouw
public import Definitions.System.Accounting.Memory.Pous
public import Definitions.System.Accounting.Memory.Poub
public import Definitions.System.Accounting.Memory.Wipe
public import Definitions.System.Policy.InferenceOnly
public import Definitions.System.Registration

/-!
# An accepted run is not prohibited

The security argument at the model's sets, over one run of the protocol (`Verity.Interaction`): a developer's
program plays the attester's and the verifier's game and computes a computation, everything the machines did, which
the verifier's output does not hold.

`RemoteNoTraining` is the statement of record for a deployment that runs the policy and audits of work: over one
period, at the sets of `Definitions.Model.Circuits`, with the hardware assumption the compute rate, a unit of
compute a gate and the fan-in. That the machines' declared gates are the circuit the developer declares, but for
`B` of its proof blocks (`DeclaredBut`), is a subprotocol's set, enforced with its error, as the work at each window
is; the inference blocks those proof blocks are in are charged as undeclared gates, `B c` of them. It is the
argument over the resources (`Exhausted`) at work: each window's work is a resource, its limit the compute rate,
and a training circuit needs more work outside the declared circuit than the limits leave (`TrainingNeedsWork`).

`OnsiteNoTraining` is the statement for a deployment whose auditor has devices at the datacenter: at each window a
subprotocol enforces how much the server carries across the cut that opens it and another how much is delivered to
it, and the blocks are the windows, each reading at most `k_S`, the two added. It reads no declared circuit, no
work and, of the hardware, the latencies and whatever the two subprotocols' sets need: the accounted part is the
registered inputs, and a training circuit carries more outside them, or is delivered more, than the thresholds
allow (`TrainingNeedsReads`). `OnsitePooledNoTraining` is it at one subprotocol of memory for the whole frame, which
accounts for what the servers carry in at all but `m` windows: those windows' gates are in no block, and their
number is what the compute rate allows, so it reads the compute rate and the fan-in too.

`MemoryNoTraining` is `OnsiteNoTraining` at proofs of use of the two resources, with no count of the bits
delivered: at each window one subprotocol enforces the bits of the registered inputs its server holds and another
the bits of them delivered to it, and what the server's memory and its links' capacity over the window leave beside
them is what it carries in and what is delivered to it outside them (`MemoryAccounted`, `LinksAccounted`).
`PoubSecure` is it at PoUB (`PoubAudited`) with no audit of space, at a frame whose servers are the chips PoUB's
sessions are at: PoUS's audit is at a chip with its memory, where the link PoUB counts is inside the server.

`RemoteSecure` and `OnsiteSecure` are the two at the subprotocols a deployment runs, one statement for each list
`run` accepts: the proof layer (`ProofsDeclared`), the policy and an audit of work at each window (PoUW's is
`PouwWorkRun`) with no device at the datacenter; PoUS (`RegisteredHeldAudited`) and the network attester, its
coverage of the wires (`coverage`) and its count on them (`countOn`), with devices there. `OnsiteWipeSecure` is
the second at the wipe (`WipeCarried`) in place of the bits held. Their premises are what ties each subprotocol to
the machines and, on site at a cut at tick 0, which the run's capacity audit cannot come before, that PoUS's audit
enforces the registered inputs held.

`RemoteReleaseSecure` is the first at the verdict the auditor reads in place of the audit's, an outer proof's or
the ZK server's release (`ReleaseDeclared`), with that verdict's error added. Its premise, that the verdict stands
for the audit's (`ReleaseStands`), no statement derives.

`RemoteRegisteredSecure` is the first of the prover who registers first (`RegisteredFirst`): the declared circuit is
the one the registration declares, which the prover chooses before any coin, and the verifier checks the
registration.

`OnsiteLogSecure` and `OnsiteWipeLogSecure` are the on-site two at the hardware description of a registration log
(`Site.ofLog`): the coverage's verdict is the verifier's check of the log, the frame's one server is the
developer's leaves, and the auditor's devices are the log's (`CoverageEnters`), so they take nothing of the
coverage.
-/

@[expose] public section

namespace Verity.Guarantees

open Verity Verity.Security InferenceOnly Spot.Sampling

open scoped ENNReal

universe v

/-- **With the policy and an audit of work at each window, an accepted run is no training circuit**: the security
argument at a deployment whose auditor has no device at the datacenter, over one period, the frame `F`. The
verifier checks the policy on the circuit `declared a` the developer declares: its computed gates divide into at
most `n` blocks of a `(c, k)`-partition that its proof blocks lie inside (`CompliesNested`). A subprotocol `proofs`
enforces that the computation's declared gates are that circuit, computed as it has them but for `B` of its proof
blocks (`DeclaredBut`); and at each window `(i, j)` an audit `audit i j` enforces that the declared gates do at
least `amount i j a` work, an amount read off the output, which the verifier compares with the threshold `x_w i j`.
A window with no audit has the audit that accepts every output with no error, and the amount and the threshold
zero. Where each of them enforces its set, and `Y` is at least `macBound` at the undeclared gates the work leaves
and `B c` more, for every program the verifier accepts while the program's circuit is within the compute rate of
`hw`, every computed gate using at least one unit and reading at most `f` gates, and is a `(k, q, ω, b)`-training
circuit of more than `Y` MACs, with probability at most their errors added. -/
def RemoteNoTraining : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
    (declared : α → RegisteredCircuit) (proofs : Layer α (Computation L E))
    (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E)) (amount : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    proofs.Enforces I → (∀ a, proofs.enforced a ⊆ DeclaredBut F (declared a) B) →
    (∀ i j, (audit i j).Enforces I) → (∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => (proofs.verdict a ∧ CompliesNested c k n (declared a)) ∧
        ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit P a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit P a ∉ TrainingCircuit F k ω q b o Y) (proofs.error + ∑ i, ∑ j, (audit i j).error)

/-- **With what a server carries in and what is delivered to it accounted for at each window, an accepted run is no
training circuit**: the security argument at a deployment whose auditor has devices at the datacenter. `H` is the
feasible computations, within the latencies of `hw` with every gate holding one bit. At each window `(i, j)` a
subprotocol `memory i j` enforces a set whose feasible computations carry at most `kept i j a` bits outside the
registered inputs across the cut that opens the window, and `network i j` one whose feasible computations are
delivered at most `count i j a` bits outside them in the window, amounts read off the output, which the verifier
compares with the thresholds `s` and `y`. Where each of them enforces its set, and `Y` is at least `macBound` at
the frame's `n J` windows as blocks, each reading at most `k_S = s + y`, for every program the verifier accepts
while the program's circuit is feasible and is a `(k_S, q, ω, b)`-training circuit of more than `Y` MACs, with
probability at most their errors added. -/
def OnsiteNoTraining : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (H : Set (Computation L E)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (kept count : Fin F.n → Fin F.cuts.J → α → ℕ),
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y → H ⊆ Causal hw ∩ Boolean →
    (∀ i j, (memory i j).Enforces I) →
    (∀ i j a, H ∩ (memory i j).enforced a ⊆ CarriedAtMost F i j (kept i j a)) →
    (∀ i j, (network i j).Enforces I) →
    (∀ i j a, H ∩ (network i j).enforced a ⊆
      (F.delivered i j).OutsideAtMost Computation.registered (count i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => ∀ i j, ((memory i j).verdict a ∧ kept i j a ≤ s) ∧ (network i j).verdict a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ H → I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, ((memory i j).error + (network i j).error))

/-- **With what the servers carry in accounted for at all but `m` windows, an accepted run is no training
circuit**: `OnsiteNoTraining` at one subprotocol of memory for the whole frame. `H` is the feasible computations,
within the latencies and the compute rate of `hw`, every gate holding one bit, using at least one unit of compute
where computed and reading at most `f` gates. A subprotocol `memory` enforces a set whose feasible computations
carry at most `s` bits outside the registered inputs across the cut that opens each window but at most `m`
(`CarriedAtMostBut`), and at each window `network i j` one whose feasible computations are delivered at most
`count i j a` bits outside them in the window. A window that is not accounted for is charged whole: its gates, at
most its server's compute over its ticks and so at most `W`, are in no block. Where each subprotocol enforces its
set, and `Y` is at least `macBound` at the frame's `n J` windows as blocks, each reading at most `k_S = s + y`,
and `m W` gates more (`unaccountedMacs`), for every program the verifier accepts while the program's circuit is
feasible and is a `(k_S, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most memory's error
and the network's added: memory's error is counted once for the frame. -/
def OnsitePooledNoTraining : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (H : Set (Computation L E)) (f ω s y m W : ℕ) (q b o Y : ℝ)
    (memory : Layer α (Computation L E)) (network : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (count : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o → (∀ i j, hw.compute (F.server i) * F.len j ≤ W) →
    macBound (F.n * F.cuts.J) (s + y) ω q b o (unaccountedMacs (F.n * F.cuts.J) (s + y) f (m * W) ω q b) ≤ Y →
    H ⊆ Causal hw ∩ Boolean ∩ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
    memory.Enforces I → (∀ a, H ∩ memory.enforced a ⊆ CarriedAtMostBut F s m) →
    (∀ i j, (network i j).Enforces I) →
    (∀ i j a, H ∩ (network i j).enforced a ⊆
      (F.delivered i j).OutsideAtMost Computation.registered (count i j a)) →
    ∀ P, Sound (I.run P) (fun a => memory.verdict a ∧ ∀ i j, (network i j).verdict a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ H → I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (memory.error + ∑ i, ∑ j, (network i j).error)

/-- **With its memory and its links used up by the registered inputs at each window, an accepted run is no
training circuit**: `OnsiteNoTraining` at proofs of use of space and of bandwidth, which reads no count of the bits
delivered. The frame's servers are locations of `hw`. At each window `(i, j)` a subprotocol `space i j` enforces a
set of computations whose server holds at least `held i j a` bits of the registered inputs at the cut that opens
the window, and `bandwidth i j` one of computations to whose server the links deliver at least `read i j a` bits of
them in the window, amounts read off the output. What the server's memory leaves beside the bits held is what it
carries outside the registered inputs (`MemoryAccounted`), and what its links' capacity over the window's ticks
leaves beside the bits delivered is what is delivered outside them (`LinksAccounted`); the verifier compares the two
with the thresholds `s` and `y`. A window with no audit of a resource has the audit that accepts every output with
no error and the amount zero, so the limit whole. Where each of them enforces its set, and `Y` is at least
`macBound` at the frame's `n J` windows as blocks, each reading at most `k_S = s + y`, for every program the
verifier accepts while the program's circuit is within the latencies, the memory and the links of `hw`, every gate
holding one bit, and is a `(k_S, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most their
errors added. -/
def MemoryNoTraining : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (ω s y : ℕ) (q b o Y : ℝ)
    (space bandwidth : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (held read : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (∀ i j, (space i j).Enforces I) →
    (∀ i j a, (space i j).enforced a ⊆ RegisteredHeldAtLeast F i j (held i j a)) →
    (∀ i j, (bandwidth i j).Enforces I) →
    (∀ i j a, (bandwidth i j).enforced a ⊆ RegisteredDeliveredAtLeast F i j (read i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => ∀ i j, ((space i j).verdict a ∧ hw.M (F.server i) - held i j a ≤ s) ∧
        (bandwidth i j).verdict a ∧
          ResourceAccounting.linkCapacity hw.ends hw.β (F.server i) * F.len j - read i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, ((space i j).error + (bandwidth i j).error))

/-- **At PoUB: an accepted run is no training circuit.** The subprotocol is PoUB at each window, and the statement
is `MemoryNoTraining` at it with no audit of space. The frame's servers are locations of `hw`, the chips PoUB's
sessions are at: a server's memory is the state the chip holds itself, at most `s`, and its links are the ones
the store reaches it on with every other link at its boundary. PoUB's audit, with a store of `N` blocks of `bl`
bits, `h`-bit tags and `t` sampled blocks, is at the machines at each window (`PoubAudited`) with verdict
`bandwidth i j`, against devices of `St` bits of on-chip state, `c` bits of side sources, `G` regenerations and
`qo` oracle queries. Its certificate is `kb bl − St − c − G bl − lam` bits of the registered inputs, for any `kb`
and slack `lam`, and what each server's links' capacity over a window leaves beside it is at most `y`. For every
program the verifier accepts while the program's circuit is within the latencies, the memory and the links of `hw`,
every gate holding one bit, and is a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with probability at
most PoUB's errors, `((kb − 1)/N)^t + t/2^h + C(qo, kb)/2^lam` a window, added. -/
def PoubSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (ω s y : ℕ) (q b o Y : ℝ)
    (bandwidth : Fin F.n → Fin F.cuts.J → α → Prop) (N bl h St c G qo t kb lam : ℕ)
    [Nonempty (ResourceAccounting.BandwidthCoins N bl h t)],
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (∀ i, hw.M (F.server i) ≤ s) →
    (∀ i j, ResourceAccounting.linkCapacity hw.ends hw.β (F.server i) * F.len j -
      (kb * bl - St - c - G * bl - lam) ≤ y) →
    (∀ i j, PoubAudited I F i j N bl h St c G qo t (bandwidth i j)) →
    ∀ P, Sound (I.run P) (fun a => ∀ i j, bandwidth i j a)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ _i : Fin F.n, ∑ _j : Fin F.cuts.J,
        ((((kb - 1 : ℕ) : ℝ≥0∞) / N) ^ t + (t : ℝ≥0∞) / 2 ^ h + (qo.choose kb : ℝ≥0∞) / 2 ^ lam))

/-- **The remote deployment: an accepted run is no training circuit.** The subprotocols are the proof layer, the
policy and PoUW, and the statement is `RemoteNoTraining` at them. The declared circuit `d` is public. The proof
layer is the sampled audit of `d`'s proof blocks under the design `D`, knowledge sound and binding with errors
`εks` and `εbind`, where what it commits is what the machines computed (`CommittedComputed`); the policy's check is
that `d` divides into at most `n` blocks of a `(c, k)`-partition that its proof blocks lie inside
(`CompliesNested`); and at each window `(i, j)` an audit `audit i j` enforces that the declared gates do at least
`amount i j a` work (PoUW's is `PouwWorkRun`). For every program the verifier accepts, the amounts at least the
thresholds `x_w`, while the program's circuit is within the compute rate of `hw`, every computed gate using at
least one unit and reading at most `f` gates, and is a `(k, q, ω, b)`-training circuit of more than `Y` MACs, with
probability at most `miss(B + 1) + εks + εbind` and the audits' errors added. -/
def RemoteSecure : Prop :=
  ∀ {L : Type*} {E : Type} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (Reg : Type)
    (session : Finset (Fin d.m) → Reg → Game Bool) (A : Spot.Sampling.ExtractionAnalysis D Reg session)
    (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
    (εks εbind : ℝ≥0∞) (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (amount : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    A.KnowledgeSound (fun _ _ => εks) → A.BindSound (fun _ _ => εbind) → CommittedComputed I F d A view →
    (∀ i j, (audit i j).Enforces I) → (∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => ((view a).1 = true ∧ CompliesNested c k n d) ∧
        ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit P a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit P a ∉ TrainingCircuit F k ω q b o Y)
      (D.miss (B + 1) + εks + εbind + ∑ i, ∑ j, (audit i j).error)

/-- **The remote deployment at the registration: an accepted run is no training circuit.** `RemoteSecure` of the
prover who registers first (`Interaction.registerFirst`). The prover sends a registration `θ` before any coin, and
`I θ` is the run at it. The declared circuit is the one the registration declares, `d θ`, and the design, the
session and its analysis are that circuit's. The verifier checks the registration (`ok`) and the policy on the
circuit it declares. Where at every registration that passes the check `RemoteSecure`'s premises hold of the run at
it, and the design misses `B + 1` proof blocks with probability at most `μ`, for every registration and every
program the verifier accepts, the registration passing the check and the amounts at least the thresholds `x_w`,
while the program's circuit is within the compute rate of `hw`, every computed gate using at least one unit and
reading at most `f` gates, and is a `(k, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most
`μ + εks + εbind` and the audits' errors added. -/
def RemoteRegisteredSecure : Prop :=
  ∀ {L : Type*} {E : Type} [DecidableEq L] {α Θ : Type} (I : Θ → Interaction.{_, v} α (Computation L E))
    (ok : Θ → Prop) (F : Frame L) (hw : ResourceAccounting.Hardware L E) (d : Θ → RegisteredCircuit)
    (D : ∀ θ, SamplingDesign (Fin (d θ).m)) (Reg : Θ → Type)
    (session : ∀ θ, Finset (Fin (d θ).m) → Reg θ → Game Bool)
    (A : ∀ θ, Spot.Sampling.ExtractionAnalysis (D θ) (Reg θ) (session θ))
    (view : ∀ θ, α → Bool × Finset (Fin (d θ).m)) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ)
    (q b o Y : ℝ) (μ εks εbind : ℝ≥0∞) (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (amount : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    (∀ θ, ok θ → (D θ).miss (B + 1) ≤ μ ∧ (A θ).KnowledgeSound (fun _ _ => εks) ∧
      (A θ).BindSound (fun _ _ => εbind) ∧ CommittedComputed (I θ) F (d θ) (A θ) (view θ) ∧
      ∀ i j, (audit i j).Enforces (I θ)) →
    (∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) →
    ∀ P, Sound ((Interaction.registerFirst I).run P)
      (fun x => ok x.1 ∧ ((view x.1 x.2).1 = true ∧ CompliesNested c k n (d x.1)) ∧
        ∀ i j, (audit i j).verdict x.2 ∧ x_w i j ≤ amount i j x.2)
      (fun x => (Interaction.registerFirst I).circuit P x ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        (Interaction.registerFirst I).circuit P x ∉ TrainingCircuit F k ω q b o Y)
      (μ + εks + εbind + ∑ i, ∑ j, (audit i j).error)

/-- **The remote deployment behind a release: an accepted run is no training circuit.** `RemoteSecure` at the
verdict the auditor reads in place of the audit's (`ReleaseDeclared`): an outer proof's, of the audit's verifier, or
the ZK server's release. Where `release` stands for the audit's verdict with error `κ` (`ReleaseStands`),
for every program the verifier accepts at `release`, the amounts at least the thresholds `x_w`, while the program's
circuit is within the compute rate of `hw`, every computed gate using at least one unit and reading at most `f`
gates, and is a `(k, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most
`κ + miss(B + 1) + εks + εbind` and the audits' errors added. -/
def RemoteReleaseSecure : Prop :=
  ∀ {L : Type*} {E : Type} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (Reg : Type)
    (session : Finset (Fin d.m) → Reg → Game Bool) (A : Spot.Sampling.ExtractionAnalysis D Reg session)
    (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
    (εks εbind κ : ℝ≥0∞) (release : α → Prop) (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
    (amount : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    A.KnowledgeSound (fun _ _ => εks) → A.BindSound (fun _ _ => εbind) → CommittedComputed I F d A view →
    ReleaseStands I release view κ →
    (∀ i j, (audit i j).Enforces I) → (∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => (release a ∧ CompliesNested c k n d) ∧ ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit P a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit P a ∉ TrainingCircuit F k ω q b o Y)
      (κ + (D.miss (B + 1) + εks + εbind) + ∑ i, ∑ j, (audit i j).error)

/-- **The on-site deployment: an accepted run is no training circuit.** The subprotocols are PoUS and the network
attester at each window, with the attesters' coverage of the wires, and the statement is `OnsiteNoTraining` at
them. The frame's servers are locations of `hw`. The coverage, with the verdict `covered`, enforces that what
enters a server enters on a link with an end at an auditor's device, one of `cert` (`coverage`). At the cut that
opens each window `(i, j)` the registered inputs held are audited (`RegisteredHeldAudited`) with verdict
`memory i j`, amount `held i j` and error `ε i j`: for capacity where a tick of the run comes before the cut
(`RegisteredAudited`), and at tick 0, which no tick of the run comes before, by the premise that the audit
enforces them. The attester enforces its record `count i j` of what its links delivered, with error `δ i j`
(`countOn`). What the server's memory leaves
beside the registered inputs held is what it carries outside them (`MemoryAccounted`), and what the attester's
links delivered is what entered (`EntersAttested`). For every program the verifier accepts, each window's memory
less the amount held at most `s` and each count at most `y`, while the program's circuit is within the latencies,
the memory and the links of `hw`, every gate holding one bit, and is a `(s + y, q, ω, b)`-training circuit of more
than `Y` MACs, with probability at most `∑ (ε i j + δ i j)`. The remote deployment's subprotocols run on site too,
and `RemoteSecure` holds of it. -/
def OnsiteSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ)
    (covered : α → Prop) (memory network : Fin F.n → Fin F.cuts.J → α → Prop)
    (held count : Fin F.n → Fin F.cuts.J → α → ℕ) (ε : Fin F.n → Fin F.cuts.J → ℝ)
    (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (coverage F hw cert covered).Enforces I →
    (∀ i j, RegisteredHeldAudited I F i j (memory i j) (held i j) (ε i j)) →
    (∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) →
    ∀ P, Sound (I.run P)
      (fun a => covered a ∧
        ∀ i j, (memory i j a ∧ hw.M (F.server i) - held i j a ≤ s) ∧ network i j a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, (ENNReal.ofReal (ε i j) + δ i j))

open Pous in
/-- **The on-site deployment at the wipe: an accepted run is no training circuit.** The subprotocols are the wipe
and the network attester at each window, with the attesters' coverage of the wires, and the statement is
`OnsiteNoTraining` at them. At the cut that opens each window `(i, j)` the wipe of `N` labels is at the machines
with the verdict `memory i j` and the bound `s` (`WipeAtMachine`), so it enforces what the server carries across
the cut (`WipeCarried`); it reads no memory of `hw` and no bits held. The coverage and the attester are as in
`OnsiteSecure`. For every program the verifier accepts, each count at most `y`, while the program's circuit is
within the latencies and the links of `hw`, every gate holding one bit, and is a `(s + y, q, ω, b)`-training
circuit of more than `Y` MACs, with probability at most the wipe's error (`StreamedWipe.bound` at any `g`, and the
advantage `adv` against the labels' PRF) and `δ i j`, added over the windows. -/
def OnsiteWipeSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ)
    (covered : α → Prop) (memory network : Fin F.n → Fin F.cuts.J → α → Prop)
    (count : Fin F.n → Fin F.cuts.J → α → ℕ) (N kc bl qp M Eg κ g : ℕ) [NeZero N]
    (prf : Bits κ → Fin N → Bits bl) (adv : ℝ≥0∞) (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞),
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (coverage F hw cert covered).Enforces I →
    (∀ i j, WipeAtMachine I F i j (memory i j) s (q := qp) (M := M) (Eg := Eg) (k := kc) prf adv) →
    (∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) →
    ∀ P, Sound (I.run P)
      (fun a => covered a ∧ ∀ i j, memory i j a ∧ network i j a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, (StreamedWipe.bound N kc bl qp M Eg g + adv + δ i j))

/-- **The on-site deployment at a registration log: an accepted run is no training circuit.** `OnsiteSecure` with
the coverage the verifier's check of the log. For all digests `D`, auditors `A` and logs, and every hardware `hw`
whose links are the log's hardware description's and of which the developer's leaves are a location: the frame's
one server is the developer's leaves (`Site.developer`), the auditor's devices' leaves are the log's network
attesters and memory attesters (`Site.auditors`), and the coverage's verdict is the check of the log on site with
every boundary link mediated (`CoverageEnters`). PoUS and the attester are as in `OnsiteSecure`, at each window
`j`. For every program the verifier accepts, the log passing the check, while the program's circuit is within the
latencies, the memory and the links of `hw`, every gate holding one bit, and is a `(s + y, q, ω, b)`-training
circuit of more than `Y` MACs, with probability at most `∑ (ε j + δ j)`. -/
def OnsiteLogSecure : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ)
    (cuts : ResourceAccounting.Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (Site.ofLog log).links.length)))
    (hw : ResourceAccounting.Hardware String (Fin (Site.ofLog log).links.length)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin cuts.J → α → Prop) (held count : Fin cuts.J → α → ℕ) (ε : Fin cuts.J → ℝ)
    (δ : Fin cuts.J → ℝ≥0∞),
    hw.ends = (Site.ofLog log).linkEnds → (Site.ofLog log).developer ∈ hw.units →
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound cuts.J (s + y) ω q b o 0 ≤ Y →
    (∀ j, RegisteredHeldAudited I (Frame.single (Site.ofLog log).developer t cuts) 0 j (memory j) (held j)
      (ε j)) →
    (∀ j, (countOn (Frame.single (Site.ofLog log).developer t cuts) 0 j hw (Site.ofLog log).auditors (network j)
      (count j) (δ j)).Enforces I) →
    ∀ P, Sound (I.run P)
      (fun a => (Registration.Valid D A Registration.Composite.onsite log ∧ (Site.ofLog log).Mediated) ∧
        ∀ j, (memory j a ∧ hw.M (Site.ofLog log).developer - held j a ≤ s) ∧ network j a ∧ count j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit (Frame.single (Site.ofLog log).developer t cuts) (s + y) ω q b o Y)
      (∑ j, (ENNReal.ofReal (ε j) + δ j))

open Pous in
/-- **The on-site deployment at a registration log and the wipe: an accepted run is no training circuit.**
`OnsiteWipeSecure` with the coverage the verifier's check of the log, as in `OnsiteLogSecure`: the frame's one
server is the developer's leaves and the auditor's devices' leaves are the log's. It reads no memory of `hw`. For
every program the verifier accepts, the log passing the check and each count at most `y`, while the program's
circuit is within the latencies and the links of `hw`, every gate holding one bit, and is a
`(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most the wipe's error and `δ j`,
added over the windows. -/
def OnsiteWipeLogSecure : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ)
    (cuts : ResourceAccounting.Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (Site.ofLog log).links.length)))
    (hw : ResourceAccounting.Hardware String (Fin (Site.ofLog log).links.length)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin cuts.J → α → Prop) (count : Fin cuts.J → α → ℕ) (N kc bl qp M Eg κ g : ℕ) [NeZero N]
    (prf : Bits κ → Fin N → Bits bl) (adv : ℝ≥0∞) (δ : Fin cuts.J → ℝ≥0∞),
    hw.ends = (Site.ofLog log).linkEnds →
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound cuts.J (s + y) ω q b o 0 ≤ Y →
    (∀ j, WipeAtMachine I (Frame.single (Site.ofLog log).developer t cuts) 0 j (memory j) s (q := qp) (M := M)
      (Eg := Eg) (k := kc) prf adv) →
    (∀ j, (countOn (Frame.single (Site.ofLog log).developer t cuts) 0 j hw (Site.ofLog log).auditors (network j)
      (count j) (δ j)).Enforces I) →
    ∀ P, Sound (I.run P)
      (fun a => (Registration.Valid D A Registration.Composite.onsite log ∧ (Site.ofLog log).Mediated) ∧
        ∀ j, memory j a ∧ network j a ∧ count j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit (Frame.single (Site.ofLog log).developer t cuts) (s + y) ω q b o Y)
      (∑ j, (StreamedWipe.bound N kc bl qp M Eg g + adv + δ j))

end Verity.Guarantees
