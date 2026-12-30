import Proofs.Constructions.FlockTyped.Hidden
import Proofs.Constructions.FlockTyped.MaskedRepetitionLaw
import constructions.FlockTyped.MaskedSession

/-! The masked session's law, at a field of characteristic 2: masked Flock accepts every session the honest masked
prover sends (`masked_session_correct`, the library's `MaskedSessionCorrect`), and the prover answers at coins that pass
the rank test, are not degenerate and have neither β zero (`masked_session_answers`, `MaskedSessionAnswers`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F) (padding : F)
  {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)

omit [CharP F 2] [DecidableEq F] [Extension F] [DecidableEq Digest] in
/-- A repetition's tape keeps level 0's salts, so its hidden commitment is the table's. -/
theorem hiddenCommitment_repetition (pack : Word → F) (unpack : F → Word) (S : Constraints) (w : Witness S)
    (bl : Blinds F) (r : ℕ) (hs : (w.repetition saltBits r).Salted saltBits) :
    hiddenCommitment ω padding node leaf saltBits pack unpack S (w.repetition saltBits r) bl =
      hiddenCommitment ω padding node leaf saltBits pack unpack S w bl := by
  have plain : ∀ tape, saltsAt saltBits (hiddenSchedule S.m) tape 0 = saltsAt saltBits (schedule S.m) tape 0 := fun tape => by
    have d : ((hiddenSchedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d = ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d := by
      unfold hiddenSchedule
      cases schedule S.m <;> rfl
    simp only [saltsAt, d, List.take_zero]
  simp only [hiddenCommitment, hiddenCommit, plain, saltsAt_repetition saltBits S w r hs]
  rfl

section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : CircuitStatement D commit → MaskSlot)

include facts fixed pf in
/-- Repetition r of the masked session, with its answer, at the session's cap. -/
theorem masked_session_repetition (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape F (constraints s))
    (points : LinkPoints F (constraints s)) (c : MaskedCoins F (constraints s)) (r : Fin 2)
    (hz : Satisfies (constraints s) (encode s a)) (hu : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (hc : c.Fit)
    (hs : ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits)
    (hd : c.degenerate = false) (hβ : c.inner.β ≠ 0) :
    let w := maskedWitness D commit constraints encode slot s a tape
    ∃ o m, maskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (w.repetition saltBits r) tape.blinds r (link (constraints s) points) (tape.pads r) c = some (o, m) ∧
      let v := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) r
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds)
        (link (constraints s) points) m c o
      Hold v.1 ∧ v.2 = true := by
  intro w
  rw [← hiddenCommitment_repetition ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds r hs]
  exact maskedRepetition_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low
    (w.repetition saltBits r) tape.blinds r r.isLt points (tape.pads r) c
    (fill_correct _ _ _ _ hu hz).1 h1 h2 hc.1 hc.2.1 hc.2.2 hs hd hβ

include facts fixed pf in
/-- **The masked session's law** (`MaskedSessionCorrect`). -/
theorem masked_session_correct :
    MaskedSessionCorrect D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low := by
  intro s a tape c m hz hu h1 h2 hc₁ hc₂ hs sent
  unfold maskedSession at sent
  dsimp only at sent
  split at sent
  · cases sent
  obtain ⟨⟨o₁, m₁⟩, run₁, sent⟩ := Option.bind_eq_some_iff.mp sent
  obtain ⟨⟨o₂, m₂⟩, run₂, rfl⟩ := Option.map_eq_some_iff.mp sent
  let w := maskedWitness D commit constraints encode slot s a tape
  have R : ∀ (r : Fin 2) (c' : MaskedCoins F (constraints s)) o m, c'.Fit →
      maskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (w.repetition saltBits r) tape.blinds r (link (constraints s) c.points) (tape.pads r) c' = some (o, m) →
      let v := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) r
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds)
        (link (constraints s) c.points) m c' o
      Hold v.1 ∧ v.2 = true := fun r c' o m hc run => by
    obtain ⟨hd, hβ⟩ := maskedRepetition_some lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low run
    obtain ⟨o', m', run', good⟩ := masked_session_repetition lagrange skip pinned facts fixed packing pf ω padding node leaf
      tauLeaf saltBits point low D commit constraints encode slot s a tape c.points c' r hz hu h1 h2 hc
      (hs r r.isLt) hd hβ
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (run.symm.trans run'))
    exact good
  obtain ⟨a₁, b₁⟩ := R 0 c.first o₁ m₁ hc₁ run₁
  obtain ⟨a₂, b₂⟩ := R 1 c.second o₂ m₂ hc₂ run₂
  simp only [maskedFlock, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append]
  exact ⟨⟨b₁, b₂⟩, fun e he => he.elim (a₁ e) (a₂ e)⟩

include facts fixed pf in
/-- **Where the honest masked prover answers** (`MaskedSessionAnswers`). -/
theorem masked_session_answers :
    MaskedSessionAnswers D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low := by
  intro s a tape c hz hu h1 h2 hc₁ hc₂ hs hr hd₁ hd₂ hβ₁ hβ₂
  have R := fun (r : Fin 2) c' hc hd hβ => masked_session_repetition lagrange skip pinned facts fixed packing pf ω padding node
    leaf tauLeaf saltBits point low D commit constraints encode slot s a tape c.points c' r hz hu h1 h2 hc
    (hs r r.isLt) hd hβ
  obtain ⟨o₁, m₁, run₁, -⟩ := R 0 c.first hc₁ hd₁ hβ₁
  obtain ⟨o₂, m₂, run₂, -⟩ := R 1 c.second hc₂ hd₂ hβ₂
  unfold maskedSession
  dsimp only
  simp only [hr, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [run₁, Option.bind_some, run₂]
  rfl

end session

end Constructions.FlockTyped
