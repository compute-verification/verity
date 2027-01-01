module

public import Proofs.Constructions.FlockTyped.ZkMaskSlices
public import Proofs.Constructions.FlockTyped.OpeningLevelsAgree
public import Proofs.Constructions.FlockTyped.ZkHeadline
public import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! The honest pads satisfy the replayed inner row (`InnerAt`, link 5): the honest masked prover's covered messages
before its inner row are the core's, rebuilt (`messagesAt`), up to the numbers it sends in the clear from T' on, which
the replay does not read. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security Common

section pieces
variable {F : Type} [Field F] [CharP F 2] [Extension F]

variable (ω : ℕ → F) (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)
  (S : Constraints)

omit [CharP F 2] in
/-- **The masked opening's numbers before T' read the table alone**, not the tape. -/
theorem openHidden_front (z : Table S) (t t' : List Bool) (bl : Blinds F) (rep : ℕ) (b : Batched F F S)
    (k : HiddenCoins F) :
    let o := (openHidden ω padding node leaf low saltBits pack unpack S ⟨z, t⟩ bl rep b k).2
    let o' := (openHidden ω padding node leaf low saltBits pack unpack S ⟨z, t'⟩ bl rep b k).2
    o.value = o'.value ∧ o.first = o'.first ∧ o.lanes = o'.lanes ∧ o.handOver = o'.handOver :=
  ⟨rfl, rfl, rfl, rfl⟩

omit [CharP F 2] in
/-- Level 0's lane messages after the first: one a lane coin but the last. -/
theorem openHidden_lanes (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S) (k : HiddenCoins F) :
    (openHidden ω padding node leaf low saltBits pack unpack S w bl rep b k).2.lanes.length =
      k.opening.lanes0.length - 1 := by
  simp only [openHidden, hiddenOpening, hiddenRounds]
  rw [Front.length_rounds, List.length_dropLast]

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
      (firstFront S (packed packing.pack (⟨z, []⟩ : Witness S)) (frontPhases lagrange skip pinned packing S c r z).2.2.1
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
  simp only [firstFront_eq, words0, (hiddenLevel_shape h1 h2).2]
  have : 6 ≥ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
  rw [show S.m - 7 = firstLanes S.m + (S.m - 7 - firstLanes S.m) by omega, pow_add, Nat.mul_div_cancel_left _
    (Nat.two_pow_pos _)]
  congr 1
  omega

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem blindsAt_extra (vis : VisAt (F := F) S) (r i : Fin 2) (col : Fin (words0 S)) :
    (blindsAt S vis).extra (2 * r.val + i.val) col.val = vis.2.1 r i col := by
  fin_cases r <;> fin_cases i <;> simp [blindsAt, extendFin, extraLanes]

/-- The honest prover's blinded word: the lane rounds' word plus its repetition's pair of extra lanes at the pair's
    coins. -/
def laneBlinded (r : Fin 2) (z : Table S) (bl : Blinds F) : ℕ → Wide F := fun col =>
  (laneFrontAt lagrange skip pinned packing S c r z).word col + bl.word (2 * r.val) col * (c.rep r).pair.1 +
    bl.word (2 * r.val + 1) col * (c.rep r).pair.2

omit [DecidableEq F] in
/-- **The honest blinded word is the core's restarted table**, at every column: below level 0's message words the
    lanes folded at the lane coins plus the pair, past them zero on both sides. -/
theorem laneBlinded_eq (M : Hm96Leaf leaf saltBits) (r : Fin 2) (w : Table S) (u : MaskAt S sl)
    (vis : VisAt (F := F) S) (hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m) (h1 : 25 ≤ S.m)
    (h2 : S.m ≤ 35) :
    laneBlinded lagrange skip pinned packing S c r (filledAt S sl w u) (blindsAt S vis) =
      extendFin 0 ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).y1'
        w u vis.2.1 r) := by
  have ne : (c.rep r).plain.opening.lanes0 ≠ [] := by
    intro e; rw [e] at hc; unfold firstLanes at hc; simp at hc; split_ifs at hc
  set z := filledAt S sl w u
  have hl : lanes0 S = 2 ^ (c.rep r).plain.opening.lanes0.length := by rw [hc, lanes0, (hiddenLevel_shape h1 h2).1]
  funext col
  simp only [laneBlinded]
  rw [laneFrontAt_word lagrange skip pinned packing S c r z ne, foldList_lanes]
  rw [extendFin]
  split
  next hcol =>
    have e0 := blindsAt_extra S vis r 0 ⟨col, hcol⟩
    have e1 := blindsAt_extra S vis r 1 ⟨col, hcol⟩
    simp only [Fin.val_zero, Fin.val_one, add_zero] at e0 e1
    simp only [FlockSoundness.ZK.Table.y1', FlockSoundness.ZK.Table.y1, FlockSoundness.ZK.Table.Wr, tableAt,
      Blinds.word, e0, e1, Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero]
    show _ = (∑ l : Fin (lanes0 S), eqList (c.rep r).plain.opening.lanes0 l.val *
        ofERing (packed packing.pack (⟨filledAt S sl w u, []⟩ : Witness S) (col * lanes0 S + l.val))) + _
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
  next hcol =>
    simp only [Blinds.word, blindsAt, extendFin]
    have off : ∀ l : Fin (2 ^ (c.rep r).plain.opening.lanes0.length),
        packed packing.pack (⟨z, []⟩ : Witness S) (col * 2 ^ (c.rep r).plain.opening.lanes0.length + l.val) = 0 := by
      intro l
      have big : 2 ^ S.m ≤ 128 * (col * 2 ^ (c.rep r).plain.opening.lanes0.length + l.val) := by
        have : words0 S * 2 ^ (c.rep r).plain.opening.lanes0.length * 128 = 2 ^ S.m := by
          rw [words0, (hiddenLevel_shape h1 h2).2, hc, ← pow_add, show (128 : ℕ) = 2 ^ 7 from rfl, ← pow_add]
          have : 6 ≥ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
          congr 1; omega
        have hw : words0 S ≤ col := not_lt.mp hcol
        calc 2 ^ S.m = words0 S * 2 ^ (c.rep r).plain.opening.lanes0.length * 128 := this.symm
          _ ≤ col * 2 ^ (c.rep r).plain.opening.lanes0.length * 128 :=
            Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hw)
          _ ≤ 128 * (col * 2 ^ (c.rep r).plain.opening.lanes0.length + l.val) := by
            rw [Nat.mul_comm, Nat.mul_add]; exact Nat.le_add_right _ _
      simp only [packed, bit]
      have none : ∀ v : Fin 128, ¬ (128 * (col * 2 ^ (c.rep r).plain.opening.lanes0.length + l.val) + v.val) /
          2 ^ S.kLog < 2 ^ S.blocksLog := fun v h => by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← pow_add, show S.blocksLog + S.kLog = S.m from rfl] at h
        omega
      simp only [none, ↓reduceDIte]
      rw [pack_eq]
      simp
    have hcol' : ¬ col < words0 S := hcol
    have z0 : (Wide.ofE (0 : F)) = 0 := rfl
    simp only [off, hcol', ↓reduceDIte, dite_eq_ite, ite_self, z0, mul_zero, zero_mul, Finset.sum_const_zero,
      add_zero]

omit [DecidableEq F] in
/-- **The blinded word's claim T' is the core's**: the levels above level 0 at the core's restarted table send the
    honest prover's T'. -/
theorem blinded_eq (M : Hm96Leaf leaf saltBits) (r : Fin 2) (w : Table S) (u : MaskAt S sl) (vis : VisAt (F := F) S)
    (t : List Bool) (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2)
    (hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) :
    (aboveAt lagrange skip pinned packing ω node leaf saltBits low S c r
        ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).y1' w u
          vis.2.1 r) hi).blinded =
      (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨filledAt S sl w u, t⟩
        (blindsAt S vis) r.val (frontPhases lagrange skip pinned packing S c r (filledAt S sl w u)).2.2.1
        (c.rep r).opening).2.handOver.blinded := by
  set z := filledAt S sl w u
  have rhs : (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩
        (blindsAt S vis) r.val (frontPhases lagrange skip pinned packing S c r z).2.2.1 (c.rep r).opening).2.handOver.blinded =
      ({ laneFrontAt lagrange skip pinned packing S c r z with
          word := laneBlinded lagrange skip pinned packing S c r z (blindsAt S vis) } : Front F).inner := by
    rw [openHidden_eq]
    dsimp only
    rw [hiddenRounds_eq]
    rfl
  rw [rhs, laneBlinded_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w u vis
    hc h1 h2]
  simp only [aboveAt]
  obtain ⟨hs, hw⟩ := laneFrontAt_weight lagrange skip pinned packing S c r (publicTable S) z
  rw [inner_eq, inner_eq]
  simp only [hs, hw]
  rfl

/-- The masked claim at 2r + k is claim k of repetition r. -/
theorem maskedClaim_pair (r : Fin 2) (k : Fin S.claims) (hk : k.val < 2) :
    maskedClaim S ⟨2 * r.val + k.val, by omega⟩ = (r, k) := by
  simp only [maskedClaim, Prod.mk.injEq]
  constructor <;> apply Fin.ext <;> simp <;> omega

/-- The region claims are independent of both the mask and the private table. -/
theorem slices_public (r : Fin 2) (w : Table S) (u : MaskAt S sl)
    (whole : S.WholeWords) (unread : sl.Unread S) (hreg : RegionsPublic S w)
    (k : Fin S.claims) (v : Fin 128) (hk : ¬ k.val < 2) :
    slicesAt lagrange skip pinned packing S sl c r (publicTable S) k v =
      (frontPhases lagrange skip pinned packing S c r (filledAt S sl w u)).2.2.2.slices k v := by
  obtain ⟨k, hk'⟩ := k
  simp only at hk
  have e : (⟨k, hk'⟩ : Fin S.claims) = linkClaim S ⟨k - 2, by unfold Constraints.claims at hk'; omega⟩ := by
    apply Fin.ext; simp [linkClaim]; omega
  rw [e, frontPhases_slices lagrange skip pinned packing S c r _ (fillSlot sl (fun _ => false) (publicTable S)), filledAt,
    link_slices_at packing S sl w _ (fun _ => false) c.points _ _ _ _ v whole unread hreg]
  simp only [slicesAt]
  rw [frontPhases_slices lagrange skip pinned packing S c r (fillSlot sl (fun _ => false) (publicTable S))
    (fillSlot sl (fun _ => false) (publicTable S))]

/-- **The rebuilt messages' slices are the honest prover's**: the masked claims' from the core's ν + Φ(u), the region
    claims' the public ones, at a table holding the public bits at the region positions, whose regions are of whole
    words, on an aligned slot they do not read. -/
theorem slices_view (M : Hm96Leaf leaf saltBits) (r : Fin 2) (w : Table S) (u : MaskAt S sl) (al : sl.Aligned S)
    (whole : S.WholeWords) (unread : sl.Unread S) (hreg : RegionsPublic S w) (k : Fin S.claims) (v : Fin 128) :
    (if h : k.val < 2 then ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c
        M).nu w + (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).maskHom
          u) ⟨2 * r.val + k.val, by show _ < 4; omega⟩ v
      else slicesAt lagrange skip pinned packing S sl c r (publicTable S) k v) =
      (frontPhases lagrange skip pinned packing S c r (filledAt S sl w u)).2.2.2.slices k v := by
  split_ifs with hk
  · rw [Pi.add_apply, Pi.add_apply, slices_masked lagrange skip pinned packing S sl c r k hk w u v al]
    have mc := maskedClaim_pair S r k hk
    simp only [FlockSoundness.ZK.Table.maskHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk]
    simp only [tableAt, mc]
    rfl
  · exact slices_public lagrange skip pinned packing S sl c r w u whole unread hreg k v hk

end blinded

/-! ## The pads from the core's randomness -/

section pads
variable {F : Type} [Field F] (S : Constraints)

/-- The prover's pads from the core's: the exposed ones and h_x, h_y as the core draws them, h_ab and h_w zero (the
    prover closes them), the mask in the deployed order. -/
def padsAt (free : (Fin (exposedCount S) → F) × F × F) (padh padμ : Fin innerPadding → F)
    (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → F) : Pads F (padCount S) :=
  ⟨fun i => match toPadIdx S i with
    | .inl j => free.1 j
    | .inr j => if j.val = 0 then free.2.1 else if j.val = 1 then free.2.2 else 0,
    padh, fun i => μ (toPadIdx S i), padμ, fun _ => [], []⟩

theorem exposedCount_lt : exposedCount S + 4 = padCount S := by
  simp only [exposedCount, padCount]; omega

/-- A pad in the core's order and in the deployed one. -/
def padEquiv : FlockSoundness.ZK.PadIdx (exposedCount S) ≃ Fin (padCount S) where
  toFun i := ⟨padNat S i, padNat_lt S i⟩
  invFun := toPadIdx S
  left_inv i := by
    have := exposedCount_lt S
    rcases i with i | j
    · simp [padNat, toPadIdx, i.isLt]
    · fin_cases j <;> simp [padNat, toPadIdx]
  right_inv i := by
    have := exposedCount_lt S
    have hi := i.isLt
    apply Fin.ext
    simp only [toPadIdx]
    split_ifs <;> simp [padNat] <;> omega

end pads

section inner
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

omit [DecidableEq F] in
/-- **The closed pads are the core's full pad vector**, h_ab = h_a·h_b and h_w = h_x·h_y. -/
theorem closePads_padsAt (free : (Fin (exposedCount S) → F) × F × F) (padh padμ : Fin innerPadding → F)
    (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (i : Fin (padCount S)) :
    closePads S (padsAt S free padh padμ μ).h i =
      (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).hFull free
        (toPadIdx S i) := by
  have e := exposedCount_lt S
  have pa : (Slot.product : Slot S).index.val = exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have xa : (Slot.x : Slot S).index.val = exposedCount S + 1 := by simp only [Slot.index, exposedCount, padCount]; omega
  have ya : (Slot.y : Slot S).index.val = exposedCount S + 2 := by simp only [Slot.index, exposedCount, padCount]; omega
  have wa : (Slot.w : Slot S).index.val = exposedCount S + 3 := by simp only [Slot.index, exposedCount, padCount]; omega
  have aa : (Slot.a : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have ba : (Slot.b : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have hi := i.isLt
  have ti : ∀ j : Fin (padCount S), toPadIdx S j = if h : j.val < exposedCount S then .inl ⟨j.val, h⟩
      else if j.val = exposedCount S + 1 then .inr 0 else if j.val = exposedCount S + 2 then .inr 1
      else if j.val = exposedCount S then .inr 2 else .inr 3 := fun _ => rfl
  have n0 : ¬ exposedCount S < exposedCount S := by omega
  have n1 : ¬ exposedCount S + 1 < exposedCount S := by omega
  have n2 : ¬ exposedCount S + 2 < exposedCount S := by omega
  have n3 : ¬ exposedCount S + 3 < exposedCount S := by omega
  have d01 : exposedCount S ≠ exposedCount S + 1 := by omega
  have d02 : exposedCount S ≠ exposedCount S + 2 := by omega
  have d21 : exposedCount S + 2 ≠ exposedCount S + 1 := by omega
  have d31 : exposedCount S + 3 ≠ exposedCount S + 1 := by omega
  have d32 : exposedCount S + 3 ≠ exposedCount S + 2 := by omega
  have d30 : exposedCount S + 3 ≠ exposedCount S := by omega
  simp only [closePads, padsAt, Fin.ext_iff, pa, wa]
  split_ifs with h₁ h₂
  · rw [ti, ti, ti]
    simp only [aa, ba, h₁, n0, d01, d02, ↓reduceDIte, ↓reduceIte, FlockSoundness.ZK.Table.hFull]
    rfl
  · rw [ti, ti, ti]
    simp only [h₂, xa, ya, n1, n2, n3, d21, d31, d32, d30, ↓reduceDIte, ↓reduceIte, FlockSoundness.ZK.Table.hFull]
    rfl
  · rw [ti]
    split_ifs
    all_goals first | rfl | (exfalso; omega)

omit [CharP F 2] [Extension F] [DecidableEq F] [Inhabited Digest] in
/-- Two messages with the same covered numbers have the same number at every slot. -/
theorem MaskedMessages.get_congr (m m' : MaskedMessages Digest F F S) (c' : F) (hz : m.zerocheck = m'.zerocheck)
    (hl : m.lincheck = m'.lincheck) (hv : m.opening.value = m'.opening.value) (hf : m.opening.first = m'.opening.first)
    (hls : m.opening.lanes = m'.opening.lanes) (hh : m.opening.handOver = m'.opening.handOver) (s : Slot S) :
    m.get c' s = m'.get c' s := by
  cases s <;> simp [MaskedMessages.get, hz, hl, hv, hf, hls, hh]

omit [DecidableEq F] [CharP F 2] in
/-- A covered slot ignores the opening tape and the later, public answers. -/
theorem clearRun_at (r : Fin 2) (z : Table S) (bl : Blinds F) (t : List Bool)
    (lig : Above Digest F) (s : Slot S) :
    let run := clearRun lagrange skip pinned packing ω padding node leaf saltBits low S c r z bl
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ bl r.val
      fr.2.2.1 (c.rep r).opening).2
    let m : MaskedMessages Digest F F S := ⟨fr.1.2, fr.2.1.2, fr.2.2.2,
      { o with after := lig.after, folds := lig.folds, last := lig.last, word := lig.word }⟩
    run.1.at run.2 s.index.val = m.get fr.1.1.c s := by
  intro run fr o m
  rw [MaskedMessages.at_index]
  obtain ⟨hv, hf, hl, hh⟩ := openHidden_front ω padding node leaf saltBits low packing.pack packing.bit S
    z [] t bl r.val fr.2.2.1 (c.rep r).opening
  exact MaskedMessages.get_congr S _ _ _ rfl rfl hv hf hl hh s

omit [DecidableEq F] [CharP F 2] [Extension F] in
theorem exposedAt_add (v : Fin (exposedCount S) → F)
    (free : (Fin (exposedCount S) → F) × F × F) (padh padμ : Fin innerPadding → F)
    (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (i : Fin (padCount S)) (hi : i.val < exposedCount S) :
    exposedAt (fun j => v j + free.1 j) i =
      v ⟨i.val, hi⟩ + closePads S (padsAt S free padh padμ μ).h i := by
  have hp : i ≠ (Slot.product : Slot S).index := by
    intro h; subst i; simp only [Slot.index, exposedCount, padCount] at hi; omega
  have hw : i ≠ (Slot.w : Slot S).index := by
    intro h; subst i; simp only [Slot.index, exposedCount, padCount] at hi; omega
  simp only [exposedAt, closePads, hp, hw, ↓reduceIte, padsAt, toPadIdx, hi, ↓reduceDIte]

omit [DecidableEq F] in
theorem vals_at (r : Fin 2) (w : Table S) (u : MaskAt S sl) (vis : VisAt (F := F) S)
    (i : Fin (exposedCount S)) :
    let run := clearRun lagrange skip pinned packing ω padding node leaf saltBits low S c r
      (filledAt S sl w u) (blindsAt S vis)
    (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).vals
      r w u vis i = run.1.at run.2 i.val := rfl

omit [DecidableEq F] in
/-- The core's messages before the inner row, at its randomness κ. -/
theorem view_pre (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (T.view w κ).pre = (T.nu w + T.maskHom κ.1, fun r i => T.vals r w κ.1 κ.2.1 i + (κ.2.2.1 r).1 i,
      T.y1' w κ.1 κ.2.1.2.1, T.ybar κ.2.1.1 κ.2.1.2.2, fun r => T.innerMsg r (κ.2.2.1 r),
      fun r => T.lig r (T.y1' w κ.1 κ.2.1.2.1 r) (κ.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r)) := rfl

omit [DecidableEq F] in
/-- Each exposed slot is the clear prover value plus its own pad. -/
theorem slots_view (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (t : List Bool) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    let z := filledAt S sl w κ.1
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    let lig := (T.view w κ).pre.2.2.2.2.2 r
    let m : MaskedMessages Digest F F S := ⟨fr.1.2, fr.2.1.2, fr.2.2.2,
        { o with after := lig.after, folds := lig.folds, last := lig.last, word := lig.word }⟩
    ∀ s : Slot S, s.index.val < exposedCount S →
      exposedAt ((T.view w κ).pre.2.1 r) s.index = m.get fr.1.1.c s + p s.index := by
  intro T z fr o p lig m s hs
  exact (exposedAt_add S
      (T.vals r w κ.1 κ.2.1) (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) s.index hs).trans
      (congrArg (· + p s.index) ((vals_at lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low S sl c M r w κ.1 κ.2.1 ⟨s.index.val, hs⟩).trans
        (clearRun_at lagrange skip pinned packing ω padding node leaf saltBits low S c r z
          (blindsAt S κ.2.1) t lig s)))

/-- **The rebuilt messages are the honest prover's**: at a table with public regions and the core's randomness κ, the
    messages `messagesAt` rebuilds from the core's view are the honest prover's covered messages, with the numbers it
    sends in the clear from T' on the core's. -/
theorem messages_view (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (t : List Bool) (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hz : RegionsPublic S w) (hfit : (c.rep r).Fit) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    let z := filledAt S sl w κ.1
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    let lig := (T.view w κ).pre.2.2.2.2.2 r
    messagesAt lagrange skip pinned packing S sl c r (T.view w κ).pre =
      cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2,
        { o with after := lig.after, folds := lig.folds, last := lig.last, word := lig.word }⟩ := by
  intro T z fr o p lig
  have hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m := lanes0_length _ hfit.1 h1 h2
  unfold messagesAt cover
  apply MaskedMessages.over_eq_of (c₁ := 0) (c₂ := fr.1.1.c)
  · exact slots_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ t
  · show (⟨_⟩ : RingSwitchResponse F S) = ⟨fr.2.2.2.slices⟩
    congr 1
    funext k v
    exact slices_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ.1 al
      whole unread hz k v
  · exact blinded_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ.1 κ.2.1
      t (κ.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r) hc h1 h2
  · show List.ofFn _ = (blindsAt S κ.2.1).padding (hiddenLevel0 S.m) r.val (c.rep r).plain.opening.lanes0 (c.rep r).pair
    erw [padding_eq S κ.2.1 r]
    congr 1
  · rfl
  · rfl
  · rfl
  · rfl
  · exact List.length_replicate
  · show (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2.lanes.length = _
    rw [openHidden_lanes]
    show (c.rep r).plain.opening.lanes0.length - 1 = _
    rw [hc]

omit [CharP F 2] [Extension F] [DecidableEq F] [Inhabited Digest] in
/-- An affine form in the deployed pads vanishing at the core's full pad vector, in the core's order. -/
theorem eval_core (a : Affine F (padCount S)) (hf : FlockSoundness.ZK.PadIdx (exposedCount S) → F)
    (h : a.eval (fun j => hf (toPadIdx S j)) = 0) :
    ∑ i, a.coeff ⟨padNat S i, padNat_lt S i⟩ * hf i = -a.const := by
  simp only [Affine.eval, foldr_finRange] at h
  have e : ∑ j : Fin (padCount S), a.coeff j * hf (toPadIdx S j) = ∑ i, a.coeff ⟨padNat S i, padNat_lt S i⟩ * hf i := by
    rw [← (padEquiv S).sum_comp]
    refine Finset.sum_congr rfl fun i _ => ?_
    have li : toPadIdx S ⟨padNat S i, padNat_lt S i⟩ = i := (padEquiv S).left_inv i
    show a.coeff ⟨padNat S i, padNat_lt S i⟩ * hf (toPadIdx S ⟨padNat S i, padNat_lt S i⟩) = _
    rw [li]
  rw [← e]
  exact eq_neg_of_add_eq_zero_right h

end inner

section law
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
  (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

omit [CharP F 2] [DecidableEq F] [DecidableEq Digest] [Inhabited Digest] in
/-- The replay reads no number the opening sends in the clear from T' on. -/
theorem replayOf_clear (k : MaskedCoins F S) (p : Fin (padCount S) → F) (zc : ZerocheckResponse F S)
    (lc : LincheckResponse F S) (rs : RingSwitchResponse F S) (o : HiddenResponse Digest F F) (a : Said F)
    (f : List (Fold Digest F)) (l : List (Said F)) (wd : List F) (c' : F) (ρσ : F × F) :
    replayOf lagrange skip pinned packing S c k
        (cover p ⟨zc, lc, rs, { o with after := a, folds := f, last := l, word := wd }⟩) c' ρσ =
      replayOf lagrange skip pinned packing S c k (cover p ⟨zc, lc, rs, o⟩) c' ρσ := by
  simp only [replayOf, maskedFront, laneClaim, read, cover, MaskedMessages.over, HiddenResponse.over]

omit [CharP F 2] [DecidableEq Digest] in
theorem fails_of_some {w : Witness S} {bl : Blinds F} {rep : ℕ} {links : Fin (2 * S.regions.length) → Claim F F S}
    {drawn : Pads F (padCount S)} {k : MaskedCoins F S} {a : MaskedOpenings Digest F × MaskedResponse Digest F S}
    (e : repetitionAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S w bl rep links
      drawn k = some a) :
    (repetitionResponse (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point
      low S w bl rep links drawn k).2 = false := by
  unfold repetitionAt maskedRepetition at e
  unfold repetitionResponse
  dsimp only at e
  split at e
  · cases e
  · next h => exact (by simpa using h : _ ∧ _).2

omit [DecidableEq F] [DecidableEq Digest] in
/-- The core's repeated c is the honest prover's, padded. -/
theorem repeated_view (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    let z := filledAt S sl w κ.1
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    repeatedAt S r (T.view w κ).pre = (frontPhases lagrange skip pinned packing S c r z).1.1.c + p (Slot.c : Slot S).index := by
  intro T z p
  have e4 := exposedCount_lt S
  have ic : (Slot.c : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have cl' : ∀ j, p j = T.hFull (κ.2.2.1 r) (toPadIdx S j) := fun j => closePads_padsAt lagrange skip pinned packing ω
    padding node leaf tauLeaf saltBits point low S sl c M (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) j
  rw [view_pre]
  show exposedAt (fun i => T.vals r w κ.1 κ.2.1 i + (κ.2.2.1 r).1 i) (Slot.c : Slot S).index = _
  simp only [exposedAt, ic, ↓reduceDIte]
  rw [cl']
  simp only [toPadIdx, ic, ↓reduceDIte, FlockSoundness.ZK.Table.hFull]
  congr 1
  show (clearRun lagrange skip pinned packing ω padding node leaf saltBits low S c r z (blindsAt S κ.2.1)).1.at
    (clearRun lagrange skip pinned packing ω padding node leaf saltBits low S c r z (blindsAt S κ.2.1)).2
    (Slot.c : Slot S).index.val = _
  rw [MaskedMessages.at_index]
  rfl

omit [DecidableEq F] [DecidableEq Digest] in
/-- The core's ρ, σ are the honest prover's. -/
theorem innerMsg_view (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    (T.view w κ).pre.2.2.2.2.1 r = ((c.rep r).inner.sacrifice * p (Slot.a : Slot S).index + p (Slot.x : Slot S).index,
      p (Slot.b : Slot S).index + p (Slot.y : Slot S).index) := by
  intro T p
  have e4 := exposedCount_lt S
  have ia : (Slot.a : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have ib : (Slot.b : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have ix : (Slot.x : Slot S).index.val = exposedCount S + 1 := by simp only [Slot.index, exposedCount, padCount]; omega
  have iy : (Slot.y : Slot S).index.val = exposedCount S + 2 := by simp only [Slot.index, exposedCount, padCount]; omega
  have n1 : ¬ exposedCount S + 1 < exposedCount S := by omega
  have n2 : ¬ exposedCount S + 2 < exposedCount S := by omega
  have d21 : exposedCount S + 2 ≠ exposedCount S + 1 := by omega
  have cl' : ∀ j, p j = T.hFull (κ.2.2.1 r) (toPadIdx S j) := fun j => closePads_padsAt lagrange skip pinned packing ω
    padding node leaf tauLeaf saltBits point low S sl c M (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) j
  rw [view_pre]
  simp only [cl', toPadIdx, ia, ib, ix, iy, n1, n2, d21, ↓reduceDIte, ↓reduceIte, FlockSoundness.ZK.Table.hFull]
  rfl

omit [DecidableEq Digest] in
/-- **The core's replay is the honest prover's batched inner row**: at a table with public regions and the core's randomness,
    the verifier's replay from the core's messages is the row the honest prover batches from its own, on any tape. -/
theorem replay_view (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (t : List Bool) (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hz : RegionsPublic S w) (hfit : (c.rep r).Fit) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    let z := filledAt S sl w κ.1
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    replayAt lagrange skip pinned packing S sl c r (T.view w κ).pre =
      replayOf lagrange skip pinned packing S c (c.rep r) (cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2, o⟩)
        (fr.1.1.c + p (Slot.c : Slot S).index)
        ((c.rep r).inner.sacrifice * p (Slot.a : Slot S).index + p (Slot.x : Slot S).index,
          p (Slot.b : Slot S).index + p (Slot.y : Slot S).index) := by
  intro T z fr o p
  have rep := repeated_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ
  have inn := innerMsg_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ
  show replayOf lagrange skip pinned packing S c (c.rep r) (messagesAt lagrange skip pinned packing S sl c r
    (T.view w κ).pre) (repeatedAt S r (T.view w κ).pre) ((T.view w κ).pre.2.2.2.2.1 r) = _
  rw [messages_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ t whole
    al unread h1 h2 hz hfit, rep, inn, replayOf_clear]

include facts fixed pf in
/-- **The honest pads satisfy repetition r's replayed inner row** (`Table.InnerHolds` at one repetition). -/
theorem inner_holds_rep (w : Table S) (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S)
    (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) (hz : Satisfies S w) (r : Fin 2) (hfit : (c.rep r).Fit)
    (hd : (c.rep r).degenerate = false) (hβ : (c.rep r).inner.β ≠ 0)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand) :
    let T := tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    ∑ i, T.lam r (T.view w κ).pre i * T.hFull (κ.2.2.1 r) i = T.theta r (T.view w κ).pre := by
  intro T
  set t := List.replicate ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum false
  set z := filledAt S sl w κ.1
  set drawn := { padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) with
    salts := fun _ => List.replicate saltBits false, tauSalt := List.replicate saltBits false }
  -- the stop reads no salt, so salts of `saltBits` bits let the repetition's law give it
  obtain ⟨o, m, run, -⟩ := maskedRepetition_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf
    saltBits point low ⟨z, t⟩ (blindsAt S κ.2.1) r.val r.isLt c.points drawn (c.rep r) (fill_correct _ _ _ _ unread hz).1
    h1 h2 hfit.1 hfit.2.1 hfit.2.2 (by simp [Witness.Salted, t]) hd hβ (by simp [Pads.Salted, drawn])
  have fails := fails_of_some lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S run
  set fr := frontPhases lagrange skip pinned packing S c r z
  set o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
    fr.2.2.1 (c.rep r).opening).2
  set p := closePads S drawn.h
  have key : (replayOf lagrange skip pinned packing S c (c.rep r) (cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2, o⟩)
      (fr.1.1.c + p (Slot.c : Slot S).index)
      ((c.rep r).inner.sacrifice * p (Slot.a : Slot S).index + p (Slot.x : Slot S).index,
        p (Slot.b : Slot S).index + p (Slot.y : Slot S).index)).eval p = 0 := by
    have e : (repetitionResponse (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low S ⟨z, t⟩ (blindsAt S κ.2.1) r.val (link S c.points) drawn (c.rep r)).2 =
        !decide ((replayOf lagrange skip pinned packing S c (c.rep r) (cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2, o⟩)
          (fr.1.1.c + p (Slot.c : Slot S).index)
          ((c.rep r).inner.sacrifice * p (Slot.a : Slot S).index + p (Slot.x : Slot S).index,
            p (Slot.b : Slot S).index + p (Slot.y : Slot S).index)).eval p = 0) := by
      simp only [repetitionResponse, maskedRepetitionResponse, Wide.tabulate_id]
      rfl
    rw [e] at fails
    simpa using fails
  have rv := replay_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ t
    whole al unread h1 h2 hz.regionsPublic hfit
  have cl := fun j => closePads_padsAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r) j
  have hp : (fun j => T.hFull (κ.2.2.1 r) (toPadIdx S j)) = p := funext fun j => (cl j).symm
  show ∑ i, (replayAt lagrange skip pinned packing S sl c r (T.view w κ).pre).coeff ⟨padNat S i, padNat_lt S i⟩ *
    T.hFull (κ.2.2.1 r) i = -(replayAt lagrange skip pinned packing S sl c r (T.view w κ).pre).const
  apply eval_core
  rw [hp, rv]
  exact key

variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

omit [CharP F 2] [Extension F] in
/-- A repetition's coins where the session does not stop: not degenerate, β not zero. -/
theorem rep_live {S : Constraints} {sl : MaskSlot} (c : MaskedSessionCoins F S) (hst : c.stops packing pinned sl = false)
    (r : Fin 2) : (c.rep r).degenerate = false ∧ (c.rep r).inner.β ≠ 0 := by
  have hs : (c.rep r).stops = false := by
    revert hst
    fin_cases r <;> simp only [MaskedSessionCoins.stops, MaskedSessionCoins.rep] <;> simp
    all_goals (intros; assumption)
  revert hs
  simp only [MaskedCoins.stops]
  cases (c.rep r).degenerate <;> simp

include facts fixed pf in
/-- **Link 5 holds** (`InnerAt`): the honest pads satisfy every repetition's replayed inner row. -/
theorem inner_at : InnerAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
    encode slot := by
  intro M s a c cov hz hc hst κ r
  obtain ⟨whole, al, unread, h1, h2⟩ := cov
  obtain ⟨hd, hβ⟩ := rep_live pinned packing c hst r
  have hfit : (c.rep r).Fit := by
    fin_cases r
    · exact hc.1
    · exact hc.2
  exact inner_holds_rep lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low
    (constraints s) (slot s) c M (encode s a) whole al unread h1 h2 hz r hfit hd hβ κ

end law

end Constructions.FlockTyped
