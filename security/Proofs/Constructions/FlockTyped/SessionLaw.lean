module

public import Proofs.Constructions.FlockTyped.OpeningLaw
public import Proofs.Constructions.FlockTyped.ZerocheckPhase
public import Proofs.Constructions.FlockTyped.LincheckPhase
public import Proofs.Constructions.FlockTyped.LinkPhase
public import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! The composed laws, at a field of characteristic 2: the honest repetition's response passes `checkRepetition`
(`repetition_correct`, the library's `RepetitionCorrect`) and the honest session passes `flock`
(`session_correct`, `SessionCorrect`), from each phase's law. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security

variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

include facts fixed pf in
omit [Extension F] in
/-- **The front's law**: on a satisfying table, at the link claims of any link points and outer coins not 1, the front's
    check of the honest responses leaves the honest batched claim, which is true of the table, and equations and a
    product that hold; and the c the honest front repeats is the one the zerocheck's check leaves. -/
theorem honestFront_correct (S : Constraints) (z : Table S) (points : LinkPoints F S) (c : RepetitionCoins F S)
    (hz : Satisfies S z) (hout : ∀ i, c.zerocheck.outer i ≠ 1) :
    let f := honestFront lagrange skip pinned packing S z (link S points) c
    let v := checkFront lagrange skip pinned packing S (fun i => (link S points i).lift) f.2.1 f.2.2.1 f.2.2.2 c
    v.1 = f.1.1 ∧ Hold v.2.1 ∧ v.2.2.Holds ∧ f.1.1.Holds packing.pack z ∧
      (checkZerocheck skip pinned S f.2.1 c.zerocheck).1.c = f.1.2 := by
  intro f v
  obtain ⟨z₁, z₂, z₃⟩ := zerocheck_phase_correct lagrange skip pinned facts fixed S z c.zerocheck hz hout
  obtain ⟨l₁, l₂, l₃⟩ := lincheck_phase_correct lagrange S z _ c.lincheck hz z₃
  have hcs : ∀ i, (gather (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1
      c.lincheck).1 (Evaluations.cClaim lagrange (zerocheck lagrange skip pinned S z c.zerocheck).1)
      (link S points) i).Holds z := fun i => by
    unfold gather
    split_ifs
    · exact l₃
    · exact z₃.2.2
    · exact link_correct S z points _ hz
  obtain ⟨s₁, s₂, s₃⟩ := ringSwitch_correct packing pf S z _ c.ringSwitch hcs
  have hlift : (fun i => (link S points i).lift) = link S points := funext fun i => by
    simp only [Claim.lift, Sent.zero, zero_add]
  simp only [v, f, honestFront, checkFront, hlift]
  rw [z₁, l₁, s₁]
  exact ⟨rfl, List.forall_mem_append.mpr ⟨l₂, s₂⟩, z₂, s₃, rfl⟩

include facts fixed pf in
/-- **A repetition's law** (`RepetitionCorrect`). -/
theorem repetition_correct [DecidableEq Digest] : RepetitionCorrect lagrange skip pinned packing ω node leaf saltBits low := by
  intro S w points c hz h1 h2 hout hfit hsalt r chk
  obtain ⟨claim, equations, product, holds, -⟩ :=
    honestFront_correct lagrange skip pinned facts fixed packing pf S w.table points c hz hout
  have opened := opening_holds ω node leaf saltBits low packing.pack packing.bit S w _ c.opening h1 h2 hfit hsalt
    pf.pack_bit holds
  simp only [r, chk, repetition, checkRepetition, Common.mapResponse, Prod.map_fst, Prod.map_snd, id]
  rw [claim]
  exact ⟨List.forall_mem_append.mpr ⟨equations, opened.1⟩, product, opened.2⟩

section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

include facts fixed pf in
/-- **The session's law** (`SessionCorrect`). -/
theorem session_correct [DecidableEq F] [DecidableEq Digest] :
    SessionCorrect D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low := by
  exact session_of_repetition D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low
    (repetition_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low)
end session

end Constructions.FlockTyped
