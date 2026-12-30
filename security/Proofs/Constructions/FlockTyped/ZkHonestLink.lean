import Proofs.Constructions.FlockTyped.ZkHonest
import Proofs.Constructions.FlockTyped.ZkHeadline

/-! Link 1 in two parts: the honest prover's tape from the core's randomness (`honestTape`), on which the prover's
answer is `assemble` of the core's real view (`HonestPointwise`); and the prover's window, with what neither reads, a
relabelling of the core's randomness under which its tape, as the prover reads it (`MaskedTape.reading`), is
`honestTape` (`WindowSplits`). Link 1 follows (`honest_assembled`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Game

section tape
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

/-- Level 0's salts by position on the honest tape: the core's at the opened rows, the hidden leaves' at the others. -/
def honestSalts0 (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) : ℕ → List Bool :=
  byPosition (c.opened0 low) (c.hidden0 low) (fun q => (κ.2.2.2.2.2.2.1 q).bits) (fun q => (ys (.inl q)).bits)

/-- Repetition r's salts above level 0 on the honest tape: the core's. -/
def honestAbove (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (r : Fin 2) : List Bool :=
  List.ofFn fun i => decide (κ.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r i = 1)

/-- **The honest prover's tape from the core's randomness** κ and the hidden leaves' salts: level 0's salts at the
    opened rows the core's, at the others the hidden leaves'; each repetition's salts above level 0 the core's; the slot
    the core's mask slot; level 0's hiding the core's; and each repetition's pads the core's, its columns' salts as
    level 0's are laid out, τ's salt the core's. -/
def honestTape (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) : MaskedTape F S :=
  let s := κ.2.2.2.2.2.2
  let above := honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ
  ⟨(List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
      (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys) ++
      above 0 ++ above 1, maskBits S sl κ.1, blindsAt S κ.2.1,
    fun r => { padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) with
      salts := byPosition (c.shown low r) (c.unshown low r) (fun k => (s.2.2.2.1 r k).bits)
        (fun k => (ys (.inr (r, k))).bits)
      tauSalt := (s.2.2.2.2.2.2.1 r).bits }⟩

end tape

section reading
variable {E : Type} [Mul E] [OfNat E 0] {S : Constraints}

/-- The pads at the triple's products h_ab and w zeroed, which the prover closes (`closePads`). -/
def zeroProducts (h : Fin (padCount S) → E) : Fin (padCount S) → E := fun i =>
  if i = (Slot.product : Slot S).index ∨ i = (Slot.w : Slot S).index then 0 else h i

/-- **The tape as the prover reads it**: each repetition's pads zero at the triple's products. -/
def MaskedTape.reading (t : MaskedTape E S) : MaskedTape E S :=
  { t with pads := fun r => { t.pads r with h := zeroProducts (t.pads r).h } }

/-- The closed pads read no product. -/
theorem closePads_zeroProducts (h : Fin (padCount S) → E) : closePads S (zeroProducts h) = closePads S h := by
  have ne : ∀ s : Slot S, s = .a ∨ s = .b ∨ s = .x ∨ s = .y →
      ¬ (s.index = (Slot.product : Slot S).index ∨ s.index = (Slot.w : Slot S).index) := by
    rintro s (rfl | rfl | rfl | rfl) <;> simp only [Slot.index, Fin.ext_iff] <;> omega
  funext i
  simp only [closePads, zeroProducts, ite_eq_right (ne _ (.inl rfl)), ite_eq_right (ne _ (.inr (.inl rfl))),
    ite_eq_right (ne _ (.inr (.inr (.inl rfl)))), ite_eq_right (ne _ (.inr (.inr (.inr rfl))))]
  split_ifs with h₁ h₂ h₃ <;> first | rfl | (exfalso; tauto)

end reading

section link
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

omit [CharP F 2] [Fintype F] in
/-- A repetition reads no product of its pads. -/
theorem maskedRepetitionResponse_zeroProducts (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (drawn : Pads F (padCount S)) (k : MaskedCoins F S) :
    maskedRepetitionResponse (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point
        low S w bl rep links { drawn with h := zeroProducts drawn.h } k =
      maskedRepetitionResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S w bl rep
        links drawn k := by
  unfold maskedRepetitionResponse
  simp only [closePads_zeroProducts]

omit [CharP F 2] [Fintype F] in
/-- **The masked prover reads its tape as `reading` gives it.** -/
theorem maskedResponse_reading (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape F (constraints s)) (c : MaskedSessionCoins F (constraints s)) :
    maskedResponse (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
        tauLeaf saltBits point low s a tape.reading c =
      maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
        point low s a tape c := by
  unfold maskedResponse
  simp only [MaskedTape.reading, maskedRepetitionResponse_zeroProducts]
  rfl

/-- **Link 1a: on the honest tape, the honest answer is the core's real view, assembled.** At a covered statement, a
    satisfying encoded table and coins of the deployed lengths where the prover does not stop, for every core
    randomness κ and hidden leaves' salts. -/
def HonestPointwise : Prop := ∀ (M : Hm96Leaf leaf saltBits) s a (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → Satisfies (constraints s) (encode s a) → c.Fit →
  c.stops packing pinned (slot s) = false →
  ∀ κ ys, (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s a (honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M κ ys) c).1 =
    assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
      ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
        M).viewR (encode s a) κ ys)

/-- **Link 1b: the window is the core's randomness, relabelled.** With a finite J beside the prover's window and J′
    beside the core's randomness and the hidden leaves' salts, the two are in bijection, and on it the tape as the
    prover reads it (`MaskedTape.reading`) is the honest tape. Proved as `window_splits` (`ZkWindowSplits.lean`), J
    the core's ideal seeds, J′ each repetition's pads h_ab and h_w. -/
def WindowSplits : Prop := ∀ (M : Hm96Leaf leaf saltBits) s (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → c.Fit →
  ∃ (J J' : Type) (_ : Fintype J) (_ : Fintype J') (_ : Nonempty J) (_ : Nonempty J')
    (Φ : Window F (constraints s) (slot s) saltBits × J ≃
      ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
        M).Rand × ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
          (slot s) c M).Hid → SaltBits saltBits)) × J'),
    ∀ x, (window x.1).reading = honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      (constraints s) (slot s) c M (Φ x).1.1 (Φ x).1.2

/-- **Link 1 from its two parts.** -/
theorem honest_assembled
    (hp : HonestPointwise lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
      constraints encode slot)
    (hw : WindowSplits lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      slot) :
    HonestAssembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      encode slot := by
  intro M s a c cov hz hc hst Ev
  obtain ⟨J, J', iJ, iJ', nJ, nJ', Φ, hΦ⟩ := hw M s c cov hc
  have e1 := FlockSoundness.ZK.prCoin_congr_equiv Φ (fun y => Ev (maskedResponse D commit constraints encode slot
    lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a (honestTape lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M y.1.1 y.1.2) c).1)
  simp only [← hΦ, maskedResponse_reading] at e1
  have e2 := FlockSoundness.ZK.prCoin_fst (E := J) (fun t : Window F (constraints s) (slot s) saltBits =>
    Ev (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s a (window t) c).1)
  have e3 := FlockSoundness.ZK.prCoin_fst (E := J') (fun p : (tableAt lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low (constraints s) (slot s) c M).Rand × ((tableAt lagrange skip pinned packing ω padding
        node leaf tauLeaf saltBits point low (constraints s) (slot s) c M).Hid → SaltBits saltBits) =>
    Ev (assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
      ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
        M).viewR (encode s a) p.1 p.2)))
  rw [← e2, e1, ← e3]
  congr 1
  funext y
  rw [hp M s a c cov hz hc hst]

end link

end Constructions.FlockTyped
