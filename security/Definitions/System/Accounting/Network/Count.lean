module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Argument

/-!
# Network: the bits that entered (trusted)

The count's amount is an upper bound: during a window the links deliver to its server at most `y` bits in all
(`DeliveredAtMost`). It is established in one of two ways.

* By no subprotocol, at the links' capacity, which every computation within the hardware's links meets
  (`CountAtCapacity`). A deployment with no attester takes the amount there, and the bound on training reads the
  smaller of the count and the capacity.
* By an attester on the server's links (`count`): the device observes the bits the links deliver to the server
  during the window, and its record is the amount (`CountDelivered`). That the attester enforces its set, the
  record being what the links delivered, is the trust in the device and in where it sits; no statement derives it
  from the network attester's program.

An attester sees its own links. `countOn` is the attester whose record is the bits delivered on the links with an
end at one of its leaves (`Computation.observed`), and `CoveredCount` is what the attesters' coverage gives: on a
hardware whose every link across a server's boundary has an end at an attester's leaf (`Covered`, which the check
of the hardware description gives of the developer's hardware on site, `Coverage`), a computation within the links
is delivered no more than the attester's links deliver, so `countOn`'s record bounds what entered.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **A count of what entered** window `(i, j)`'s server: an attester (`Narrowing.attester`) that observes the
bits the links deliver to the server during the window, with `y a` its record in the output `a`. -/
noncomputable def count {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (accept : α → Prop) (y : α → ℕ) (error : ENNReal) : Narrowing α (Computation L E) :=
  .attester accept (fun M => M.delivered F i j univ) y error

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

/-- **A count on the attester's links** into window `(i, j)`'s server: an attester (`Narrowing.attester`) that
observes the bits its links deliver to the server during the window, with `y a` its record in the output `a`. -/
noncomputable def countOn {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : Hardware L E) (cert : Finset L) (accept : α → Prop) (y : α → ℕ) (error : ENNReal) :
    Narrowing α (Computation L E) :=
  .attester accept (fun M => M.observed F i j hw cert) y error

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **Every computation within the links meets the count at their capacity**: on a hardware `hw`, of the hardware
the links' clause alone (`DeliveredWithin hw`), at every window of a frame the links deliver to the window's server
at most `b ω` bits in all, `b` the most a server's links carry a tick and `ω` the longest window. -/
def CountAtCapacity : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (M : Computation L E),
    M ∈ DeliveredWithin hw → ∀ (i : Fin F.n) (j : Fin F.cuts.J), M ∈ DeliveredAtMost F i j (F.b hw * F.ω)

/-- **A count that enforces its record enforces the count's clause**: where the attester of window `(i, j)`
enforces its set, the run against every program is sound for `DeliveredAtMost` at the record, with the attester's
error. -/
def CountDelivered : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (accept : α → Prop) (y : α → ℕ) (error : ENNReal),
    (count F i j accept y error).Enforces I →
    ∀ P, Sound (I.run P) accept (fun a => I.circuit P a ∈ DeliveredAtMost F i j (y a)) error

/-- **With coverage, what entered is what the attester's links delivered.** On a hardware `hw` whose every link
across server `i`'s boundary has an end at an attester's leaf (`Covered`), a computation within the links
(`DeliveredWithin hw`) is delivered, in each window of the server, at most the bits the attester's links deliver. -/
def CoveredCount : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (cert : Finset L) (i : Fin F.n)
    (j : Fin F.cuts.J) (M : Computation L E), Covered hw.ends hw.β cert (F.server i) → M ∈ DeliveredWithin hw →
    M.delivered F i j Finset.univ ≤ M.observed F i j hw cert

end Slowdown.Guarantees
