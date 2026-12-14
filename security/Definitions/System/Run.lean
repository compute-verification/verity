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

The protocol's security is one statement at every value of the public parameters (`Guarantees.Secure`): where each
subprotocol `pp` enables is sound on the ones before it, and no feasible computation in all their sets is
prohibited (`Parameters.Excludes`), for every prover the verifier accepts while the actual computation is feasible
and prohibited with probability at most the subprotocols' errors added. A configuration is a value of `pp`: the
subprotocols it enables, in order, with its feasible set and its prohibited set. Its statement is that one at it,
and its verdict, its sets and its error are read off the list.

Two configurations are here, with the training circuits prohibited in both.

* `remote`, with no device at the datacenter, enables the proof layer, the policy on it, and an audit of work at
  each window, its amount compared with a threshold. A computation is feasible within the compute rate, every
  computed gate using a unit of compute and reading at most `f` gates. Its fact about sets: a training circuit
  needs more work outside the declared circuit than the limits leave (`TrainingNeedsWork`).
* `onsite`, with devices there, enables the attesters' coverage of the wires, a subprotocol of memory, and the
  network attester's count at each window, compared with a threshold. The network attester is a party of the run
  (`NetworkAttester`), and its count takes no premise (`CountAttested`). Its fact about sets: a training circuit
  carries more outside the registered inputs, or is delivered more, than the thresholds allow
  (`TrainingNeedsReads`).

Each statement below is `Parameters.Secure` at one of the two, from what ties each enabled subprotocol to the
machines.

* `RemoteSecure`: `remote` at the sampled audit of the declared circuit's proof blocks (`proofs`), from the premise
  that what it commits is what the machines computed (`CommittedComputed`), and at any audits of work (PoUW's is
  `PouwWorkRun`). `RemoteReleaseSecure` is it at the verdict the auditor reads in place of the audit's, an outer
  proof's or the outer prover's release, with that verdict's error added; that the verdict stands for the audit's
  (`ReleaseStands`) no statement derives. `RemoteRegisteredSecure` is it of the prover who registers first
  (`RegisteredFirst`): the declared circuit is the one the registration declares, which the prover chooses before
  any coin.
* `OnsiteSecure`: `onsite` at PoUS at each window (`RegisteredHeldAudited`), the memory less the amount held
  compared with a threshold. `OnsiteWipeSecure` is it at the wipe (`WipeAtMachine`) in place of the bits held.
  `OnsiteLogSecure` and `OnsiteWipeLogSecure` are the two at the hardware description of a registration log
  (`HardwareDescription.ofLog`): the coverage's verdict is the verifier's check of the log, the frame's one server is the
  developer's leaves, and the auditor's devices are the log's (`CoverageEnters`), so they take nothing of the
  coverage.
-/

@[expose] public section

namespace Verity.Security

open Verity InferenceOnly

open scoped ENNReal

variable {L E : Type*} [DecidableEq L] {α : Type}

/-- **The remote configuration**: the public parameters of a run whose auditor has no device at the datacenter,
over one period, the frame `F`. It enables the proof layer `proof`, which ties the declared circuit `d` to the
computation; the policy on `d`, at most `n` blocks of a `(c, k)`-partition that its proof blocks lie inside; and at
each window `(i, j)` the audit of work `audit i j`, its amount `amount i j` in the transcript compared with the
threshold `x_w i j`. A window with no audit has the audit that accepts every transcript with no error, and the
amount and the threshold zero. Feasible is within the compute rate of `hw`, every computed gate using at least one
unit and reading at most `f` gates; prohibited is a `(k, q, ω, b)`-training circuit of more than `Y` MACs. -/
noncomputable def remote (F : Frame L) (hw : ResourceAccounting.Hardware L E) (d : RegisteredCircuit)
    (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ) (proof : Layer α (Computation L E))
    (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E)) (amount : Fin F.n → Fin F.cuts.J → α → ℕ) :
    Parameters α (Computation L E) where
  enabled := [proof, policy F c k n B fun _ => d,
    Layer.over fun w : Fin F.n × Fin F.cuts.J => (audit w.1 w.2).check fun a => x_w w.1 w.2 ≤ amount w.1 w.2 a]
  feasible := WorkWithin hw ∩ Priced ∩ FanInAtMost f
  prohibited _ := TrainingCircuit F k ω q b o Y

/-- **The on-site configuration**: the public parameters of a run whose auditor has devices at the datacenter,
their leaves `cert`, over one period, the frame `F`. It enables the attesters' coverage of the wires, with the
verdict `covered`; the subprotocol of memory `memory`, which bounds what each server carries across the cut that
opens each window; and at each window `(i, j)` the network attester's record `count i j` of what its links
delivered, with the verdict `network i j` and no error, compared with the threshold `y`. Feasible is `feasible`,
within the latencies and the links of `hw` with every gate holding one bit; prohibited is a
`(s + y, q, ω, b)`-training circuit of more than `Y` MACs. -/
noncomputable def onsite (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ)
    (q b o Y : ℝ) (feasible : Set (Computation L E)) (covered : α → Prop) (memory : Layer α (Computation L E))
    (network : Fin F.n → Fin F.cuts.J → α → Prop) (count : Fin F.n → Fin F.cuts.J → α → ℕ) :
    Parameters α (Computation L E) where
  enabled := [coverage F hw cert covered, memory,
    Layer.over fun w : Fin F.n × Fin F.cuts.J =>
      (countOn F w.1 w.2 hw cert (network w.1 w.2) (count w.1 w.2) 0).check fun a => count w.1 w.2 a ≤ y]
  feasible := feasible
  prohibited _ := TrainingCircuit F (s + y) ω q b o Y

end Verity.Security

namespace Verity.Guarantees

open Verity Verity.Security InferenceOnly Spot.Sampling

open scoped ENNReal

universe v

/-- **The remote configuration: an accepted run is no training circuit.** `remote` at the sampled audit of `d`'s
proof blocks under the design `D` (`proofs`), knowledge sound and binding with errors `εks` and `εbind`, where what
it commits is what the machines computed (`CommittedComputed`), and at audits that each enforce that the declared
gates do at least their amount of work (PoUW's is `PouwWorkRun`). Where `Y` is at least `macBound` at the
undeclared gates the work leaves and `B c` more, the protocol is secure: for every prover the verifier accepts,
the amounts at least the thresholds `x_w`, while the actual computation is feasible and a training circuit of more
than `Y` MACs, with probability at most `miss(B + 1) + εks + εbind` and the audits' errors added. -/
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
    (remote F hw d c k n f ω B x_w q b o Y (proofs F d D view B εks εbind) audit amount).Secure I

/-- **The remote configuration at the registration: an accepted run is no training circuit.** `RemoteSecure` of
the prover who registers first (`Interaction.registerFirst`). The prover sends a registration `θ` before any coin,
and `I θ` is the run at it. The declared circuit is the one the registration declares, `d θ`, and the design, the
session and its analysis are that circuit's. The verifier checks the registration (`ok`). Where at every
registration that passes the check `RemoteSecure`'s premises hold of the run at it, and the design misses `B + 1`
proof blocks with probability at most `μ`, the protocol at the registration is secure: for every registration and
every prover the verifier accepts, the registration passing the check, while the actual computation is feasible
and a training circuit of more than `Y` MACs, with probability at most `μ + εks + εbind` and the audits' errors
added. -/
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
    (Layer.atRegistered ok
      (fun θ => (remote F hw (d θ) c k n f ω B x_w q b o Y (proofs F (d θ) (D θ) (view θ) B εks εbind) audit
        amount).security)
      (μ + εks + εbind + ∑ i, ∑ j, (audit i j).error)).Enforces (Interaction.registerFirst I)

/-- **The remote configuration behind a release: an accepted run is no training circuit.** `RemoteSecure` with the
proof layer behind the verdict the auditor reads in place of the audit's (`Layer.behind`): an outer proof's, of the
audit's verifier, or the outer prover's release. Where `release` stands for the audit's verdict with error `κ`
(`ReleaseStands`), the protocol is secure, with `κ` added to the error. -/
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
    (remote F hw d c k n f ω B x_w q b o Y ((proofs F d D view B εks εbind).behind release κ) audit
      amount).Secure I

/-- **The on-site configuration: an accepted run is no training circuit.** `onsite` at PoUS. The frame's servers
are locations of `hw`. At the cut that opens each window `(i, j)` the registered inputs held are audited
(`RegisteredHeldAudited`) with verdict `memory i j`, amount `held i j` and error `ε i j`: for capacity where a tick
of the run comes before the cut (`RegisteredAudited`), and at tick 0, which no tick of the run comes before, by
the premise that the audit enforces them. The server's memory less the amount held, which is what it carries
outside the registered inputs (`MemoryAccounted`), is compared with the threshold `s`. The network attester `A`
is a party of the run, and the count at each window is its record. Where the coverage enforces that what enters a
server enters on a link with an end at an auditor's device (`coverage`), the protocol is secure: for every prover
the verifier accepts while the actual computation is within the latencies, the memory and the links of `hw`,
every gate holding one bit, and is a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with probability
at most `∑ ε i j`. The remote configuration's subprotocols run on site too, and `RemoteSecure` holds of it. -/
def OnsiteSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ)
    (covered : α → Prop) (memory network : Fin F.n → Fin F.cuts.J → α → Prop)
    (held : Fin F.n → Fin F.cuts.J → α → ℕ) (ε : Fin F.n → Fin F.cuts.J → ℝ) (A : NetworkAttester I F hw cert),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (coverage F hw cert covered).Enforces I →
    (∀ i j, RegisteredHeldAudited I F i j (memory i j) (held i j) (ε i j)) →
    (onsite F hw cert ω s y q b o Y (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) covered
      (Layer.over fun w : Fin F.n × Fin F.cuts.J =>
        (registeredHeld F w.1 w.2 (memory w.1 w.2) (held w.1 w.2) (ENNReal.ofReal (ε w.1 w.2))).check fun a =>
          hw.M (F.server w.1) - held w.1 w.2 a ≤ s)
      network fun i j a => A.record a i j).Secure I

open Pous in
/-- **The on-site configuration at the wipe: an accepted run is no training circuit.** `onsite` at the wipe. At
the cut that opens each window `(i, j)` the wipe of `N` labels is at the machines with the verdict `memory i j` and
the bound `s` (`WipeAtMachine`), so it enforces what the server carries across the cut (`WipeCarried`); it reads
no memory of `hw` and no bits held. The coverage and the network attester are as in `OnsiteSecure`. The protocol is
secure: for every prover the verifier accepts while the actual computation is within the latencies and the links
of `hw`, every gate holding one bit, and is a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with
probability at most the wipe's error (`StreamedWipe.bound` at any `g`, and the advantage `adv` against the labels'
PRF), added over the windows. -/
def OnsiteWipeSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ)
    (covered : α → Prop) (memory network : Fin F.n → Fin F.cuts.J → α → Prop) (N kc bl qp M Eg κ g : ℕ)
    [NeZero N] (prf : Bits κ → Fin N → Bits bl) (adv : ℝ≥0∞) (A : NetworkAttester I F hw cert),
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (coverage F hw cert covered).Enforces I →
    (∀ i j, WipeAtMachine I F i j (memory i j) s (q := qp) (M := M) (Eg := Eg) (k := kc) prf adv) →
    (onsite F hw cert ω s y q b o Y (Causal hw ∩ Boolean ∩ DeliveredWithin hw) covered
      (Layer.over fun w : Fin F.n × Fin F.cuts.J =>
        wipe F w.1 w.2 (memory w.1 w.2) s (StreamedWipe.bound N kc bl qp M Eg g + adv))
      network fun i j a => A.record a i j).Secure I

/-- **The on-site configuration at a registration log: an accepted run is no training circuit.** `OnsiteSecure`
with the coverage the verifier's check of the log. For all digests `D`, auditors `A` and logs, and every hardware
`hw` whose links are the log's hardware description's and of which the developer's leaves are a location: the
frame's one server is the developer's leaves (`HardwareDescription.developer`), the auditor's devices' leaves are the log's
network attesters and memory attesters (`HardwareDescription.auditors`), and the coverage's verdict is the check of the log on
site with every boundary link mediated (`CoverageEnters`). PoUS and the network attester are as in `OnsiteSecure`,
at each window `j`. -/
def OnsiteLogSecure : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ)
    (cuts : ResourceAccounting.Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (HardwareDescription.ofLog log).links.length)))
    (hw : ResourceAccounting.Hardware String (Fin (HardwareDescription.ofLog log).links.length)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin cuts.J → α → Prop) (held : Fin cuts.J → α → ℕ) (ε : Fin cuts.J → ℝ)
    (att : NetworkAttester I (Frame.single (HardwareDescription.ofLog log).developer t cuts) hw (HardwareDescription.ofLog log).auditors),
    hw.ends = (HardwareDescription.ofLog log).linkEnds → (HardwareDescription.ofLog log).developer ∈ hw.units →
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound cuts.J (s + y) ω q b o 0 ≤ Y →
    (∀ j, RegisteredHeldAudited I (Frame.single (HardwareDescription.ofLog log).developer t cuts) 0 j (memory j) (held j)
      (ε j)) →
    (onsite (Frame.single (HardwareDescription.ofLog log).developer t cuts) hw (HardwareDescription.ofLog log).auditors ω s y q b o Y
      (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw)
      (fun _ => Registration.Valid D A Registration.Composite.onsite log ∧ (HardwareDescription.ofLog log).Mediated)
      (Layer.over fun w : Fin 1 × Fin cuts.J =>
        (registeredHeld (Frame.single (HardwareDescription.ofLog log).developer t cuts) w.1 w.2 (memory w.2) (held w.2)
          (ENNReal.ofReal (ε w.2))).check fun a => hw.M (HardwareDescription.ofLog log).developer - held w.2 a ≤ s)
      (fun _ => network) fun i j a => att.record a i j).Secure I

open Pous in
/-- **The on-site configuration at a registration log and the wipe: an accepted run is no training circuit.**
`OnsiteWipeSecure` with the coverage the verifier's check of the log, as in `OnsiteLogSecure`: the frame's one
server is the developer's leaves and the auditor's devices' leaves are the log's. It reads no memory of `hw`. -/
def OnsiteWipeLogSecure : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ)
    (cuts : ResourceAccounting.Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (HardwareDescription.ofLog log).links.length)))
    (hw : ResourceAccounting.Hardware String (Fin (HardwareDescription.ofLog log).links.length)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin cuts.J → α → Prop) (N kc bl qp M Eg κ g : ℕ) [NeZero N]
    (prf : Bits κ → Fin N → Bits bl) (adv : ℝ≥0∞)
    (att : NetworkAttester I (Frame.single (HardwareDescription.ofLog log).developer t cuts) hw (HardwareDescription.ofLog log).auditors),
    hw.ends = (HardwareDescription.ofLog log).linkEnds →
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound cuts.J (s + y) ω q b o 0 ≤ Y →
    (∀ j, WipeAtMachine I (Frame.single (HardwareDescription.ofLog log).developer t cuts) 0 j (memory j) s (q := qp) (M := M)
      (Eg := Eg) (k := kc) prf adv) →
    (onsite (Frame.single (HardwareDescription.ofLog log).developer t cuts) hw (HardwareDescription.ofLog log).auditors ω s y q b o Y
      (Causal hw ∩ Boolean ∩ DeliveredWithin hw)
      (fun _ => Registration.Valid D A Registration.Composite.onsite log ∧ (HardwareDescription.ofLog log).Mediated)
      (Layer.over fun w : Fin 1 × Fin cuts.J =>
        wipe (Frame.single (HardwareDescription.ofLog log).developer t cuts) w.1 w.2 (memory w.2) s
          (StreamedWipe.bound N kc bl qp M Eg g + adv))
      (fun _ => network) fun i j a => att.record a i j).Secure I

end Verity.Guarantees
