module

public import Proofs.Constructions.FlockTyped.ZkWindowEquiv
public import Proofs.Constructions.FlockTyped.ZkHonestPointwise

/-! Link 1b (`window_splits`): the prover's window, with the core's ideal seeds beside it, is the core's randomness and
the hidden leaves' salts, with the two pads the prover never reads beside them (`windowSplit`); on it the prover's tape,
as the prover reads it, is the honest tape (`window_split_reading`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-! ## The pads of one repetition -/

section pads
variable {E : Type} (S : Constraints)

/-- Two pairs as a function of Fin 4. -/
def fourEquiv : (E × E) × (E × E) ≃ (Fin 4 → E) where
  toFun x := ![x.1.1, x.1.2, x.2.1, x.2.2]
  invFun v := ((v 0, v 1), (v 2, v 3))
  left_inv _ := rfl
  right_inv v := by funext i; fin_cases i <;> rfl

/-- A repetition's pads in the deployed order from the core's free pads, h_ab and h_w beside them. -/
def padsEquiv : ((Fin (exposedCount S) → E) × E × E) × (E × E) ≃ (Fin (padCount S) → E) :=
  (Equiv.prodAssoc _ _ _).trans ((Equiv.prodCongr (Equiv.refl _) fourEquiv).trans
    ((Equiv.sumArrowEquivProdArrow _ _ _).symm.trans (Equiv.arrowCongr (padEquiv S) (Equiv.refl _))))

theorem toPadIdx_padEquiv (p : FlockSoundness.ZK.PadIdx (exposedCount S)) : toPadIdx S (padEquiv S p) = p :=
  (padEquiv S).left_inv p

theorem zeroProducts_padsEquiv [Field E] (x : ((Fin (exposedCount S) → E) × E × E) × (E × E))
    (padh padμ : Fin innerPadding → E) (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → E) :
    zeroProducts (padsEquiv S x) = (padsAt S x.1 padh padμ μ).h := by
  have hprod : (Slot.product : Slot S).index.val = exposedCount S := by
    simp only [Slot.index, exposedCount, padCount]; omega
  have hw : (Slot.w : Slot S).index.val = exposedCount S + 3 := by
    simp only [Slot.index, exposedCount, padCount]; omega
  have z : ∀ (h : Fin (padCount S) → E) i,
      zeroProducts h i = if i.val = exposedCount S ∨ i.val = exposedCount S + 3 then 0 else h i := by
    intro h i
    simp only [zeroProducts, Fin.ext_iff, hprod, hw]
  funext i
  obtain ⟨p, rfl⟩ := (padEquiv S).surjective i
  have e : (padsEquiv S x) (padEquiv S p) = Sum.elim x.1.1 (fourEquiv (x.1.2, x.2)) p := by
    simp only [padsEquiv, Equiv.trans_apply, Equiv.arrowCongr_apply, Function.comp_apply, Equiv.symm_apply_apply,
      Equiv.refl_apply]
    rfl
  rw [z, e]
  simp only [padsAt]
  rw [toPadIdx_padEquiv]
  rcases p with j | j
  · have v : (padEquiv S (.inl j)).val = j.val := rfl
    have := j.isLt
    simp [v, show ¬ (j.val = exposedCount S ∨ j.val = exposedCount S + 3) by omega]
  · have v : (padEquiv S (.inr j)).val = exposedCount S + ![1, 2, 0, 3] j := rfl
    rw [v]
    fin_cases j <;> simp [fourEquiv] <;> rfl

end pads

/-! ## The window from the core's randomness -/

section split
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

local notation "𝒯" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem opened0_nodup : (c.opened0 low).Nodup := List.nodup_dedup _

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem opened0_lt : ∀ p ∈ c.opened0 low, p < 2 ^ (hiddenLevel0 S.m).d := by
  intro p hp
  rcases List.mem_append.mp (List.mem_dedup.mp hp) with h | h
  · exact positions_lt low _ _ p h
  · exact positions_lt low _ _ p h

/-- Level 0's salts by position. -/
def salts0Equiv : (Fin (c.opened0 low).length → SaltBits saltBits) × (Fin (c.hidden0 low).length → SaltBits saltBits) ≃
    (Fin (2 ^ (hiddenLevel0 S.m).d * saltBits) → Bool) :=
  (posBitsEquiv (hiddenLevel0 S.m).d (c.opened0 low) (c.hidden0 low) (opened0_nodup low S c) (others_nodup _ _)
    (opened0_lt low S c) (fun _ => mem_others) rfl rfl saltBits).trans (flatEquiv _ _)

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem salts0Equiv_ofFn (a : Fin (c.opened0 low).length → SaltBits saltBits)
    (b : Fin (c.hidden0 low).length → SaltBits saltBits) :
    List.ofFn (salts0Equiv saltBits low S c (a, b)) = (List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
      (byPosition (c.opened0 low) (c.hidden0 low) (fun q => (a q).bits) (fun q => (b q).bits)) := by
  rw [salts0Equiv, Equiv.trans_apply]
  exact posBits_flat (hiddenLevel0 S.m).d (c.opened0 low) (c.hidden0 low) (opened0_nodup low S c) (others_nodup _ _)
    (opened0_lt low S c) (fun _ => mem_others) rfl rfl saltBits a b

/-- One repetition's salts above level 0 for both repetitions. -/
def aboveEquiv : (Fin 2 → Fin (aboveTapeLength saltBits S.m) → ZMod 2) ≃ (Fin (2 * aboveTapeLength saltBits S.m) → Bool) :=
  (Equiv.arrowCongr (Equiv.refl _) (bitsEquiv _)).trans (flatEquiv _ _)

theorem maskedTapeLength_eq : 2 ^ (hiddenLevel0 S.m).d * saltBits + 2 * aboveTapeLength saltBits S.m =
    maskedTapeLength saltBits S.m := by
  simp only [maskedTapeLength, aboveTapeLength]
  rw [schedule_headD]

/-- **The window's salts**: level 0's by position, then each repetition's above level 0. -/
def saltsEquiv : ((Fin (c.opened0 low).length → SaltBits saltBits) × (Fin (c.hidden0 low).length → SaltBits saltBits)) ×
    (Fin 2 → Fin (aboveTapeLength saltBits S.m) → ZMod 2) ≃ (Fin (maskedTapeLength saltBits S.m) → Bool) :=
  (Equiv.prodCongr (salts0Equiv saltBits low S c) (aboveEquiv saltBits S)).trans ((Fin.appendEquiv _ _).trans
    (Equiv.arrowCongr (finCongr (maskedTapeLength_eq saltBits S)) (Equiv.refl _)))

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem saltsEquiv_ofFn (a : Fin (c.opened0 low).length → SaltBits saltBits)
    (b : Fin (c.hidden0 low).length → SaltBits saltBits) (hi : Fin 2 → Fin (aboveTapeLength saltBits S.m) → ZMod 2) :
    List.ofFn (saltsEquiv saltBits low S c ((a, b), hi)) = (List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
      (byPosition (c.opened0 low) (c.hidden0 low) (fun q => (a q).bits) (fun q => (b q).bits)) ++
      List.ofFn (fun i => decide (hi 0 i = 1)) ++ List.ofFn (fun i => decide (hi 1 i = 1)) := by
  have e : List.ofFn (saltsEquiv saltBits low S c ((a, b), hi)) =
      List.ofFn (Fin.append (salts0Equiv saltBits low S c (a, b)) (aboveEquiv saltBits S hi)) := by
    rw [List.ofFn_congr (maskedTapeLength_eq saltBits S).symm]
    rfl
  rw [e, List.ofFn_fin_append, salts0Equiv_ofFn, List.append_assoc]
  congr 1
  simp only [aboveEquiv, Equiv.trans_apply, flat_ofFn]
  rw [show List.finRange 2 = [0, 1] from rfl]
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rfl

/-- **The slot's bits** from the core's mask slot, on a slot of whole words. -/
def maskEquiv (al : sl.Aligned S) : MaskAt S sl ≃ (Fin (2 ^ S.blocksLog * 2 ^ sl.log) → Bool) :=
  (Equiv.arrowCongr (Equiv.refl _) (bitsEquiv 128)).trans ((flatEquiv _ 128).trans
    (Equiv.arrowCongr (finCongr (by
      have : 128 ∣ 2 ^ sl.log := by have h := Nat.pow_dvd_pow 2 al.2.1; norm_num at h; exact h
      rw [maskWords, words_length, Nat.mul_assoc, Nat.div_mul_cancel this])) (Equiv.refl _)))

theorem maskEquiv_bits (al : sl.Aligned S) (u : MaskAt S sl) :
    extendFin false (maskEquiv S sl al u) = maskBits S sl u := by
  have hN : maskWords S sl * 128 = 2 ^ S.blocksLog * 2 ^ sl.log := by
    have : 128 ∣ 2 ^ sl.log := by have h := Nat.pow_dvd_pow 2 al.2.1; norm_num at h; exact h
    rw [maskWords, words_length, Nat.mul_assoc, Nat.div_mul_cancel this]
  funext t
  unfold extendFin maskBits
  by_cases ht : t < 2 ^ S.blocksLog * 2 ^ sl.log
  · have hw : t / 128 < maskWords S sl := Nat.div_lt_of_lt_mul (by omega)
    simp only [ht, hw, ↓reduceDIte]
    rfl
  · have hw : ¬ t / 128 < maskWords S sl := by omega
    simp only [ht, hw, ↓reduceDIte]

/-- Two pairs, two a repetition, as four: pair (a, b) at 2a + b. -/
def quadEquiv {α : Type} : (Fin 2 → Fin 2 → α) ≃ (Fin 4 → α) where
  toFun R e := R ⟨e.val / 2, by omega⟩ ⟨e.val % 2, Nat.mod_lt _ (by decide)⟩
  invFun R a b := R ⟨2 * a.val + b.val, by omega⟩
  left_inv R := by
    funext a b
    dsimp only
    congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  right_inv R := by
    funext e
    dsimp only
    congr 1
    apply Fin.ext
    dsimp only
    omega

/-- The extra lanes, two a repetition, as level 0's four. -/
def extraEquiv : (Fin 2 → Fin 2 → Fin (words0 S) → F) ≃ (Fin extraLanes → Fin (2 ^ (hiddenLevel0 S.m).cols) → F) :=
  quadEquiv

/-- The lanes' paddings, then the extra lanes'. -/
def padEquiv0 : (Fin (lanes0 S) → Fin (pad0 S) → F) × (Fin 2 → Fin 2 → Fin (pad0 S) → F) ≃
    (Fin (lanes0 S + extraLanes) → Fin (pad0 S) → F) where
  toFun x l i := if h : l.val < lanes0 S then x.1 ⟨l.val, h⟩ i
    else x.2 ⟨(l.val - lanes0 S) / 2, by have := l.isLt; simp only [extraLanes] at this; omega⟩
      ⟨(l.val - lanes0 S) % 2, Nat.mod_lt _ (by decide)⟩ i
  invFun P := (fun l => P ⟨l.val, by have := l.isLt; simp only [extraLanes]; omega⟩,
    fun a b => P ⟨lanes0 S + 2 * a.val + b.val, by simp only [extraLanes]; omega⟩)
  left_inv x := by
    obtain ⟨P, X⟩ := x
    refine Prod.ext ?_ ?_
    · funext l i
      simp [l.isLt]
    · funext a b i
      simp only [show ¬ lanes0 S + 2 * a.val + b.val < lanes0 S by omega, ↓reduceDIte]
      congr 1 <;> apply Fin.ext <;> simp only <;> omega
  right_inv P := by
    funext l i
    by_cases h : l.val < lanes0 S
    · simp [h]
    · simp only [h, ↓reduceDIte]
      congr 1
      apply Fin.ext
      simp only
      omega

omit [Field F] [CharP F 2] [Extension F] [DecidableEq F] in
theorem unshown_length (r : Fin 2) (hn : (c.shown low r).length = innerQueries) :
    (c.unshown low r).length = 2 ^ innerDepth (padCount S) - innerQueries := by
  have := others_length (innerDepth (padCount S)) (c.shown low r) (padsShown_nodup low _ _) (padsShown_lt low _ _)
  rw [MaskedSessionCoins.unshown, this, hn]

/-- Repetition r's pads columns' salts, by position. -/
def columnsEquiv (r : Fin 2) (hn : (c.shown low r).length = innerQueries) :
    (Fin innerQueries → SaltBits saltBits) × (Fin (2 ^ innerDepth (padCount S) - innerQueries) → SaltBits saltBits) ≃
      (Fin (2 ^ innerDepth (padCount S)) → Fin saltBits → Bool) :=
  posBitsEquiv _ (c.shown low r) (c.unshown low r) (padsShown_nodup low _ _) (others_nodup _ _) (padsShown_lt low _ _)
    (fun _ => mem_others) hn (unshown_length low S c r hn) saltBits

omit [Field F] [CharP F 2] [Extension F] [DecidableEq F] in
theorem columnsEquiv_salts (r : Fin 2) (hn : (c.shown low r).length = innerQueries)
    (a : Fin innerQueries → SaltBits saltBits) (b : Fin (2 ^ innerDepth (padCount S) - innerQueries) → SaltBits saltBits) :
    extendFin [] (fun j => List.ofFn (columnsEquiv saltBits low S c r hn (a, b) j)) =
      byPosition (c.shown low r) (c.unshown low r) (fun k => (a k).bits) (fun k => (b k).bits) :=
  posBits_extend _ (c.shown low r) (c.unshown low r) (padsShown_nodup low _ _) (others_nodup _ _)
    (padsShown_lt low _ _) (fun _ => mem_others) hn (unshown_length low S c r hn) saltBits a b

/-- What one repetition's pads window is drawn from: the free pads with h_ab and h_w beside them, pad_h, μ, pad_μ, the
    shown and other columns' salts and τ's salt. -/
abbrev RepDraw (S : Constraints) (saltBits : ℕ) :=
  (((Fin (exposedCount S) → F) × F × F) × (F × F)) × (Fin innerPadding → F) ×
    (FlockSoundness.ZK.PadIdx (exposedCount S) → F) × (Fin innerPadding → F) ×
    ((Fin innerQueries → SaltBits saltBits) × (Fin (2 ^ innerDepth (padCount S) - innerQueries) → SaltBits saltBits)) ×
    SaltBits saltBits

/-- Repetition r's pads window from its draw. -/
def repEquiv (r : Fin 2) (hn : (c.shown low r).length = innerQueries) :
    RepDraw (F := F) S saltBits ≃ PadsWindow F (padCount S) saltBits :=
  (Equiv.prodCongr (padsEquiv S) (Equiv.prodCongr (Equiv.refl _) (Equiv.prodCongr
    (Equiv.arrowCongr (padEquiv S) (Equiv.refl _)) (Equiv.prodCongr (Equiv.refl _)
      (Equiv.prodCongr (columnsEquiv saltBits low S c r hn) (bitsEquiv saltBits)))))).trans PadsWindow.equiv.symm

/-- The ideal seeds the window lacks: level 0's at both kinds of rows, the pads trees' at both kinds of columns, and
    τ's. -/
abbrev Unread : Type :=
  (Fin (c.opened0 low).length → M.B × SaltBits saltBits) × (Fin (c.hidden0 low).length → M.B × SaltBits saltBits) ×
    (Fin 2 → Fin innerQueries → M.B × SaltBits saltBits) ×
    (Fin 2 → Fin (2 ^ innerDepth (padCount S) - innerQueries) → M.B × SaltBits saltBits) × (Fin 2 → M.B × SaltBits saltBits)

/-- What a window's level 0 is drawn from: level 0's salts by kind of row and each repetition's above level 0, the
    core's mask slot, the extra lanes, and the lanes' and the extra lanes' paddings. -/
abbrev Level0Draw :=
  (((Fin (c.opened0 low).length → SaltBits saltBits) × (Fin (c.hidden0 low).length → SaltBits saltBits)) ×
    (Fin 2 → Fin (aboveTapeLength saltBits S.m) → ZMod 2)) × MaskAt S sl × (Fin 2 → Fin 2 → Fin (words0 S) → F) ×
    ((Fin (lanes0 S) → Fin (pad0 S) → F) × (Fin 2 → Fin 2 → Fin (pad0 S) → F))

/-- **A window from its level 0's draw and its pads' draw**, P, which `pe` gives as both repetitions' pads windows. -/
def windowOf (al : sl.Aligned S) {P : Type} (pe : P ≃ (Fin 2 → PadsWindow F (padCount S) saltBits)) :
    (Level0Draw (F := F) saltBits low S sl c) × P ≃ Window F S sl saltBits where
  toFun x := ⟨saltsEquiv saltBits low S c x.1.1, maskEquiv S sl al x.1.2.1, extraEquiv S x.1.2.2.1, padEquiv0 S x.1.2.2.2,
    pe x.2⟩
  invFun t := (((saltsEquiv saltBits low S c).symm t.salts, (maskEquiv S sl al).symm t.slot, (extraEquiv S).symm t.extra,
    (padEquiv0 S).symm t.pad), pe.symm t.pads)
  left_inv x := by simp only [Equiv.symm_apply_apply]
  right_inv t := by simp only [Equiv.apply_symm_apply]

omit [Field F] [CharP F 2] [Extension F] [DecidableEq F] in
theorem padsShown_fit (hc : c.Fit) (r : Fin 2) : (c.shown low r).length = innerQueries :=
  padsShown_length low _ _ (by
    rcases Fin.exists_fin_two.mp ⟨r, rfl⟩ with rfl | rfl
    · exact hc.1.2.2
    · exact hc.2.2.2)

/-- The core's randomness and hidden salts, the unread pads beside them, sorted by where the window reads them. -/
def sortEquiv : ((𝒯).Rand × ((𝒯).Hid → SaltBits saltBits)) × (Fin 2 → F × F) ≃
    ((Level0Draw (F := F) saltBits low S sl c) × (Fin 2 → RepDraw (F := F) S saltBits)) ×
    Unread leaf saltBits low S c M where
  toFun y :=
    let κ := y.1.1
    let ys := y.1.2
    let s := κ.2.2.2.2.2.2
    (((((s.1, fun q => ys (.inl q)), s.2.2.2.2.2.2.2.2), κ.1, κ.2.1.2.1, (κ.2.1.1, κ.2.1.2.2)),
      fun r => ((κ.2.2.1 r, y.2 r), κ.2.2.2.1 r, κ.2.2.2.2.2.1 r, κ.2.2.2.2.1 r,
        (s.2.2.2.1 r, fun k => ys (.inr (r, k))), s.2.2.2.2.2.2.1 r)),
      (s.2.1, s.2.2.1, s.2.2.2.2.1, s.2.2.2.2.2.1, s.2.2.2.2.2.2.2.1))
  invFun x :=
    ((((x.1.1.2.1, (x.1.1.2.2.2.1, x.1.1.2.2.1, x.1.1.2.2.2.2), fun r => (x.1.2 r).1.1,
      fun r => (x.1.2 r).2.1, fun r => (x.1.2 r).2.2.2.1, fun r => (x.1.2 r).2.2.1,
      x.1.1.1.1.1, x.2.1, x.2.2.1, fun r => (x.1.2 r).2.2.2.2.1.1, x.2.2.2.1, x.2.2.2.2.1,
      fun r => (x.1.2 r).2.2.2.2.2, x.2.2.2.2.2, x.1.1.1.2),
      fun h => match h with
        | .inl q => x.1.1.1.1.2 q
        | .inr (r, k) => (x.1.2 r).2.2.2.2.1.2 k)),
      fun r => (x.1.2 r).1.2)
  left_inv y := by
    obtain ⟨⟨κ, ys⟩, ex⟩ := y
    refine Prod.ext (Prod.ext rfl ?_) rfl
    funext h
    rcases h with q | ⟨r, k⟩ <;> rfl
  right_inv _ := rfl

/-- **The window from the core's randomness**, given the hidden salts and the two pads of each repetition the prover
    never reads; with them, the ideal seeds the window lacks. -/
def windowSplit (al : sl.Aligned S) (hc : c.Fit) :
    ((𝒯).Rand × ((𝒯).Hid → SaltBits saltBits)) × (Fin 2 → F × F) ≃ Window F S sl saltBits × Unread leaf saltBits low S c M :=
  (sortEquiv lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).trans
    (Equiv.prodCongr (windowOf saltBits low S sl c al
      (Equiv.piCongrRight fun r => repEquiv saltBits low S c r (padsShown_fit low S c hc r))) (Equiv.refl _))

omit [DecidableEq F] in
/-- **On the window from the core's randomness, the prover reads the honest tape.** -/
theorem window_split_reading (al : sl.Aligned S) (hc : c.Fit) (y : ((𝒯).Rand × ((𝒯).Hid → SaltBits saltBits)) ×
    (Fin 2 → F × F)) :
    (window (windowSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M al hc
      y).1).reading = honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        y.1.1 y.1.2 := by
  obtain ⟨⟨κ, ys⟩, ex⟩ := y
  show MaskedTape.mk _ _ _ _ = MaskedTape.mk _ _ _ _
  congr 1
  · exact saltsEquiv_ofFn saltBits low S c _ _ _
  · exact maskEquiv_bits S sl al κ.1
  · funext r
    show Pads.mk _ _ _ _ _ _ = Pads.mk _ _ _ _ _ _
    congr 1
    · exact zeroProducts_padsEquiv S _ _ _ _
    · exact columnsEquiv_salts saltBits low S c r _ _ _

end split

section link
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

omit [DecidableEq F] in
/-- **Link 1b holds** (`WindowSplits`). -/
theorem window_splits : WindowSplits lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
    constraints slot := by
  intro M s c cov hc
  let e := windowSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
    c M cov.2.1 hc
  refine ⟨Unread leaf saltBits low (constraints s) c M, Fin 2 → F × F, inferInstance, inferInstance, inferInstance,
    inferInstance, e.symm, fun x => ?_⟩
  obtain ⟨y, rfl⟩ := e.surjective x
  rw [Equiv.symm_apply_apply]
  exact window_split_reading lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
    (slot s) c M cov.2.1 hc y

end link

end Constructions.FlockTyped
