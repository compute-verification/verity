import Proofs.Constructions.FlockTyped.ZkMaskSlices
import Proofs.Constructions.FlockTyped.ZkHeadline

/-! The honest pads satisfy the replayed inner row (`InnerAt`, link 5): the honest masked prover's covered messages
before its inner row are the core's, rebuilt (`messagesAt`), up to the numbers it sends in the clear from T' on, which
the replay does not read. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

section pieces
variable {F : Type} [Field F] [CharP F 2] [Extension F]

omit [CharP F 2] in
/-- One message a lane round. -/
theorem front_rounds_length (split : Bool) : ∀ (f : Front F) (rs : List (Wide F)), (f.rounds split rs).2.length = rs.length
  | _, [] => rfl
  | f, r :: rs => by simp only [Front.rounds, List.length_cons, front_rounds_length]

variable (ω : ℕ → F) (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)
  (S : Constraints)

omit [CharP F 2] in
/-- **The masked opening's numbers before T' read the table alone**, not the tape. -/
theorem hiddenOpening_front (z : Table S) (t t' : List Bool) (bl : Blinds F) (rep : ℕ) (b : Batched F F S)
    (k : HiddenCoins F) :
    let o := (hiddenOpening ω padding node leaf low saltBits pack unpack S ⟨z, t⟩ bl rep b k).2
    let o' := (hiddenOpening ω padding node leaf low saltBits pack unpack S ⟨z, t'⟩ bl rep b k).2
    o.value = o'.value ∧ o.first = o'.first ∧ o.lanes = o'.lanes ∧ o.handOver = o'.handOver :=
  ⟨rfl, rfl, rfl, rfl⟩

omit [CharP F 2] in
/-- Level 0's lane messages after the first: one a lane coin but the last. -/
theorem hiddenOpening_lanes (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S) (k : HiddenCoins F) :
    (hiddenOpening ω padding node leaf low saltBits pack unpack S w bl rep b k).2.lanes.length =
      k.opening.lanes0.length - 1 := by
  simp only [hiddenOpening, hiddenRounds]
  rw [front_rounds_length, List.length_dropLast]

end pieces

section blinded
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)

omit [CharP F 2] [DecidableEq F] in
/-- The lane rounds' front is level 0's front halved at every lane coin. -/
theorem laneFrontAt_halveAll (r : Fin 2) (z : Table S) (hc : (c.rep r).plain.opening.lanes0 ≠ []) :
    laneFrontAt lagrange skip pinned packing S c r z = halveAll (c.rep r).plain.opening.lanes0
      (firstFront S (packed packing.pack (⟨z, []⟩ : Witness S)) (frontRun lagrange skip pinned packing S c r z).2.2.1
        (c.rep r).plain.opening).1 := by
  simp only [laneFrontAt]
  rw [(rounds_halves _ _).1]
  conv_rhs => rw [← List.dropLast_append_getLast hc]
  simp [halveAll, List.foldl_append, List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast hc]

omit [CharP F 2] [DecidableEq F] in
/-- At the deployed lengths the lane rounds leave level 0's message words. -/
theorem laneFrontAt_size (r : Fin 2) (z : Table S) (hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m)
    (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) : (laneFrontAt lagrange skip pinned packing S c r z).size = words0 S := by
  have ne : (c.rep r).plain.opening.lanes0 ≠ [] := by
    intro e; rw [e] at hc; unfold firstLanes at hc; simp at hc; split_ifs at hc
  rw [laneFrontAt_halveAll lagrange skip pinned packing S c r z ne, halveAll_size, hc]
  simp only [firstFront, words0, (hiddenLevel_shape h1 h2).2]
  have : 6 ≥ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
  rw [show S.m - 7 = firstLanes S.m + (S.m - 7 - firstLanes S.m) by omega, pow_add, Nat.mul_div_cancel_left _
    (Nat.two_pow_pos _)]
  congr 1
  omega

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem blindsAt_extra (vis : VisAt (F := F) S) (r i : Fin 2) (col : Fin (words0 S)) :
    (blindsAt S vis).extra (2 * r.val + i.val) col.val = vis.2.1 r i col := by
  fin_cases r <;> fin_cases i <;> simp [blindsAt, extendFin, extraLanes]

omit [DecidableEq F] in
/-- **The blinded word's claim T' is the core's**: the levels above level 0 at the core's restarted table send the
    honest prover's T'. -/
theorem blinded_eq (M : Hm96Leaf leaf saltBits) (r : Fin 2) (w : Table S) (u : MaskAt S sl) (vis : VisAt (F := F) S)
    (t : List Bool) (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2)
    (hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) :
    (aboveAt lagrange skip pinned packing ω node leaf saltBits low S c r
        ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).y1' w u
          vis.2.1 r) hi).blinded =
      (hiddenOpening ω padding node leaf low saltBits packing.pack packing.bit S ⟨filledAt S sl w u, t⟩
        (blindsAt S vis) r.val (frontRun lagrange skip pinned packing S c r (filledAt S sl w u)).2.2.1
        (c.rep r).opening).2.handOver.blinded := by
  have ne : (c.rep r).plain.opening.lanes0 ≠ [] := by
    intro e; rw [e] at hc; unfold firstLanes at hc; simp at hc; split_ifs at hc
  set z := filledAt S sl w u
  have rhs : (hiddenOpening ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩
        (blindsAt S vis) r.val (frontRun lagrange skip pinned packing S c r z).2.2.1 (c.rep r).opening).2.handOver.blinded =
      ({ laneFrontAt lagrange skip pinned packing S c r z with
          word := fun col => (laneFrontAt lagrange skip pinned packing S c r z).word col +
            (blindsAt S vis).word (2 * r.val) col * (c.rep r).pair.1 +
            (blindsAt S vis).word (2 * r.val + 1) col * (c.rep r).pair.2 } : Front F).inner := rfl
  rw [rhs]
  simp only [aboveAt]
  rw [inner_eq, inner_eq]
  obtain ⟨hs, hw⟩ := laneFrontAt_weight lagrange skip pinned packing S c r (publicTable S) z
  simp only [hs, hw]
  refine Finset.sum_congr rfl fun col hcol => ?_
  congr 1
  rw [laneFrontAt_size lagrange skip pinned packing S c r z hc h1 h2, Finset.mem_range] at hcol
  simp only [extendFin, hcol, ↓reduceDIte]
  rw [laneFrontAt_word lagrange skip pinned packing S c r z ne, foldList_lanes]
  have hl : lanes0 S = 2 ^ (c.rep r).plain.opening.lanes0.length := by rw [hc, lanes0, (hiddenLevel_shape h1 h2).1]
  have e0 := blindsAt_extra S vis r 0 ⟨col, hcol⟩
  have e1 := blindsAt_extra S vis r 1 ⟨col, hcol⟩
  simp only [Fin.val_zero, Fin.val_one, add_zero] at e0 e1
  simp only [FlockSoundness.ZK.Table.y1', FlockSoundness.ZK.Table.y1, FlockSoundness.ZK.Table.Wr, tableAt,
    Blinds.word, e0, e1, Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero]
  show (∑ l : Fin (lanes0 S), eqList (c.rep r).plain.opening.lanes0 l.val *
      ofERing (packed packing.pack (⟨filledAt S sl w u, []⟩ : Witness S) (col * lanes0 S + l.val))) + _ = _
  rw [Fin.sum_univ_eq_sum_range (fun l => eqList (c.rep r).plain.opening.lanes0 l *
      Wide.ofE (packed packing.pack (⟨z, []⟩ : Witness S) (col * 2 ^ (c.rep r).plain.opening.lanes0.length + l))),
    Fin.sum_univ_eq_sum_range (fun l => eqList (c.rep r).plain.opening.lanes0 l *
      ofERing (packed packing.pack (⟨filledAt S sl w u, []⟩ : Witness S) (col * lanes0 S + l)))]
  have hsum : (∑ i ∈ range (lanes0 S), eqList (c.rep r).plain.opening.lanes0 i *
      ofERing (packed packing.pack (⟨filledAt S sl w u, []⟩ : Witness S) (col * lanes0 S + i))) =
      ∑ i ∈ range (2 ^ (c.rep r).plain.opening.lanes0.length), eqList (c.rep r).plain.opening.lanes0 i *
        Wide.ofE (packed packing.pack (⟨z, []⟩ : Witness S) (col * 2 ^ (c.rep r).plain.opening.lanes0.length + i)) := by
    rw [hl]; rfl
  rw [hsum]
  have hO : ∀ x : F, ofERing x = Wide.ofE x := fun _ => rfl
  simp only [hO]
  ring

end blinded

end Constructions.FlockTyped
