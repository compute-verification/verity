module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Argument

/-!
# Network: the bits that entered (trusted)

The count's amount is an upper bound: during a window the links deliver to its server at most `y` bits in all
(`DeliveredAtMost`). It is established in one of two ways.

* By no subprotocol, at the links' capacity, which every computation within the hardware's links meets
  (`CountAtCapacity`). A configuration with no attester takes the amount there, and the bound on training reads the
  smaller of the count and the capacity.
* By the network attester (`NetworkAttester`), a party of the run: the auditor's device observes, at each window,
  the bits its links deliver to the window's server (`Computation.observed`), the links with an end at one of its
  leaves, and its record is in the transcript. The attester is honest, which is the trust in the device and its
  host, so the protocol is sound with no error for the computations of which its record is what its links
  delivered (`countOn`, `CountAttested`). The count takes no premise.

An attester sees its own links. `CoveredCount` is what the attesters' coverage gives: on a hardware whose every
link across a server's boundary has an end at an attester's leaf (`Covered`, which the check of the hardware
description gives of the developer's hardware on site, `Coverage`), a computation within the links is delivered no
more than the attester's links deliver, so the attester's record bounds what entered.
-/

@[expose] public section

universe v

namespace Verity.Security

open Verity ResourceAccounting Finset

open Classical in
/-- The bits the attester's links deliver to server `i` during window `j`: at each of the window's ticks, the bits
the server's gates placed at that tick read from outside it on a link of `hw` with an end in `cert`, the attester's
leaves. A bit read at two ticks is delivered twice. -/
noncomputable def Computation.observed {L E : Type*} [DecidableEq L] (M : Computation L E) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (hw : Hardware L E) (cert : Finset L) : ℕ :=
  ∑ t ∈ Finset.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ),
    M.run.A.width ((M.run.A.into (M.run.A.region (F.server i) (Set.Ico t (t + 1)))).filter fun a =>
      M.run.A.x a ∉ F.server i ∧ ∃ g ∈ M.run.A.region (F.server i) (Set.Ico t (t + 1)), a ∈ M.run.A.reads g ∧
        ((hw.ends (M.usage.link g a)).1 ∈ cert ∨ (hw.ends (M.usage.link g a)).2 ∈ cert))

/-- **A count on the attester's links** into window `(i, j)`'s server: an attester's layer (`Layer.attester`) of
the bits its links deliver to the server during the window, with `y a` its record in the transcript `a`. -/
noncomputable def countOn {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : Hardware L E) (cert : Finset L) (accept : α → Prop) (y : α → ℕ) (error : ENNReal) :
    Layer α (Computation L E) :=
  .attester accept (fun M => M.observed F i j hw cert) y error

/-- **The network attester** of the run `I`, with leaves `cert`: the attester (`Interaction.Attester`) that
observes, at each window `(i, j)` of the frame, the bits its links deliver to the window's server. -/
abbrev NetworkAttester {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : Hardware L E) (cert : Finset L) :=
  I.Attester fun (M : Computation L E) (i : Fin F.n) (j : Fin F.cuts.J) => M.observed F i j hw cert

end Verity.Security

namespace Verity.Guarantees

open Verity ResourceAccounting Verity.Security

/-- **Every computation within the links meets the count at their capacity**: on a hardware `hw`, of the hardware
the links' clause alone (`DeliveredWithin hw`), at every window of a frame the links deliver to the window's server
at most `b ω` bits in all, `b` the most a server's links carry a tick and `ω` the longest window. -/
def CountAtCapacity : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (M : Computation L E),
    M ∈ DeliveredWithin hw → ∀ (i : Fin F.n) (j : Fin F.cuts.J), M ∈ DeliveredAtMost F i j (F.b hw * F.ω)

/-- **The network attester's count is sound, with no error.** In a run with the network attester `A`, at every
window the protocol is sound, under any verdict, for the computations of which `A`'s record is what its links
delivered. It is the attester's honesty (`Attested`). -/
def CountAttested : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : Hardware L E) (cert : Finset L) (A : NetworkAttester I F hw cert) (i : Fin F.n) (j : Fin F.cuts.J)
    (accept : α → Prop), (countOn F i j hw cert accept (fun a => A.record a i j) 0).Enforces I

/-- **With coverage, what entered is what the attester's links delivered.** On a hardware `hw` whose every link
across server `i`'s boundary has an end at an attester's leaf (`Covered`), a computation within the links
(`DeliveredWithin hw`) is delivered, in each window of the server, at most the bits the attester's links deliver. -/
def CoveredCount : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (cert : Finset L) (i : Fin F.n)
    (j : Fin F.cuts.J) (M : Computation L E), Covered hw.ends hw.β cert (F.server i) → M ∈ DeliveredWithin hw →
    M.delivered F i j Finset.univ ≤ M.observed F i j hw cert

end Verity.Guarantees
