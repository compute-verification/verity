module

public import Proofs.Constructions.FlockTyped.ZkSimPointwise
public import Proofs.Constructions.FlockTyped.ZkWindowSplits

/-! Link 2 (`sim_assembled`): the simulator's window, with what the simulator never reads beside it, is the core's
simulator randomness and the hidden leaves' salts, with what the core's simulator never reads beside them (`simSplit`);
on it the simulator's tape agrees with them where the simulator reads it (`simSplit_reads`), so by `sim_pointwise` the
simulator's answer is the core's simulated view, assembled. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Game

/-! ## One simulated repetition's numbers -/

section rep
variable {F : Type} [Field F] (S : Constraints)

/-- A repetition's covered numbers in the deployed order, from the exposed ones and the triple's four. -/
def coveredEquiv : (Fin (exposedCount S) → F) × (Fin 4 → F) ≃ (Fin (padCount S) → F) :=
  (Equiv.sumArrowEquivProdArrow _ _ _).symm.trans (Equiv.arrowCongr (padEquiv S) (Equiv.refl _))

theorem coveredEquiv_exposed (a : Fin (exposedCount S) → F) (b : Fin 4 → F) (q : Slot S)
    (hq : q.index.val < exposedCount S) : coveredEquiv S (a, b) q.index = exposedAt a q.index := by
  show Sum.elim a b (toPadIdx S q.index) = _
  simp [toPadIdx, exposedAt, hq]

/-- Y in the deployed order, from the core's Y₁ and Y₂. -/
def yEquiv : (FlockSoundness.ZK.PadIdx (exposedCount S) → F) × (Fin innerPadding → F) ≃
    (Fin (padCount S + innerPadding) → F) :=
  (Equiv.prodCongr (Equiv.arrowCongr (padEquiv S) (Equiv.refl _)) (Equiv.refl _)).trans
    (Fin.appendEquiv (padCount S) innerPadding)

omit [Field F] in
theorem yEquiv_ofFn (Y1 : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (Y2 : Fin innerPadding → F) :
    List.ofFn (yEquiv S (Y1, Y2)) = List.ofFn (fun i => Y1 (toPadIdx S i)) ++ List.ofFn Y2 := by
  have e : yEquiv S (Y1, Y2) = Fin.append (fun i => Y1 (toPadIdx S i)) Y2 := by
    rw [yEquiv, Equiv.trans_apply]
    funext i
    rw [Fin.appendEquiv_apply]
    exact congrFun (congrArg₂ Fin.append rfl rfl) i
  rw [e, List.ofFn_fin_append]

variable (saltBits : ℕ) (low : F → ℕ) (c : MaskedSessionCoins F S)

/-- Repetition r's pads-code columns, by position: the shown ones, then the others. -/
def colsEquiv (r : Fin 2) (hn : (c.shown low r).length = innerQueries) :
    (Fin innerQueries → F) × (Fin (2 ^ innerDepth (padCount S) - innerQueries) → F) ≃
      (Fin (2 ^ innerDepth (padCount S)) → F) :=
  (Equiv.sumArrowEquivProdArrow _ _ _).symm.trans (Equiv.arrowCongr (posEquiv _ (c.shown low r) (c.unshown low r)
    (padsShown_nodup low _ _) (others_nodup _ _) (padsShown_lt low _ _) (fun _ => mem_others) hn
    (unshown_length low S c r hn)) (Equiv.refl _))

theorem colsEquiv_shown (r : Fin 2) (hn : (c.shown low r).length = innerQueries) (a : Fin innerQueries → F)
    (b : Fin (2 ^ innerDepth (padCount S) - innerQueries) → F) (q : Fin innerQueries) :
    extendFin 0 (colsEquiv S low c r hn (a, b)) ((c.shown low r).getD q.val 0) = a q := by
  have : Inhabited F := ⟨0⟩
  have hq : q.val < (c.shown low r).length := lt_of_lt_of_eq q.isLt hn.symm
  have hlt : (c.shown low r).getD q.val 0 < 2 ^ innerDepth (padCount S) := padsShown_lt low _ _ _ (by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hq]
    exact List.getElem_mem _)
  unfold extendFin
  rw [dite_eq_left_of_eq_true (eq_true hlt)]
  exact (byPosition_posEquiv _ (c.shown low r) (c.unshown low r) (padsShown_nodup low _ _) (others_nodup _ _)
    (padsShown_lt low _ _) (fun _ => mem_others) hn (unshown_length low S c r hn) a b ⟨_, hlt⟩).symm.trans
    (byPosition_opened (c.shown low r) a b hn (padsShown_nodup low _ _) q _)

/-- What one simulated repetition is drawn from: the exposed covered numbers and the triple's, the masked claims'
    slices, ρ, σ, Y₁ and Y₂, the shown and other columns' C_h, the shown and other columns' salts, and τ's salt. -/
abbrev SimRepDraw :=
  ((Fin (exposedCount S) → F) × (Fin 4 → F)) × (Fin 2 → Fin 128 → F) × F × F ×
    ((FlockSoundness.ZK.PadIdx (exposedCount S) → F) × (Fin innerPadding → F)) ×
    ((Fin innerQueries → F) × (Fin (2 ^ innerDepth (padCount S) - innerQueries) → F)) ×
    ((Fin innerQueries → SaltBits saltBits) × (Fin (2 ^ innerDepth (padCount S) - innerQueries) → SaltBits saltBits)) ×
    SaltBits saltBits

/-- Repetition r's simulated numbers from their draw. -/
def simRepEquiv (r : Fin 2) (hn : (c.shown low r).length = innerQueries) :
    SimRepDraw (F := F) S saltBits ≃ SimRepetition F S saltBits :=
  (Equiv.prodCongr (coveredEquiv S) (Equiv.prodCongr (Equiv.refl _) (Equiv.prodCongr (Equiv.refl _)
    (Equiv.prodCongr (Equiv.refl _) (Equiv.prodCongr (yEquiv S) (Equiv.prodCongr (colsEquiv S low c r hn)
      (Equiv.prodCongr (columnsEquiv saltBits low S c r hn) (bitsEquiv saltBits)))))))).trans
    SimRepetition.equiv.symm

end rep

/-! ## The simulator's window from the core's randomness -/

section split
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

local notation "𝒯" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

/-- What the simulator's window holds that the core's simulator never reads: the dummy tape's pads, each
    repetition's covered numbers at the triple's slots, and its columns at the positions it does not show. -/
abbrev SimExtra :=
  (Fin 2 → PadsWindow F (padCount S) saltBits) × (Fin 2 → Fin 4 → F) ×
    (Fin 2 → Fin (2 ^ innerDepth (padCount S) - innerQueries) → F)

/-- What the core's simulator randomness holds that the simulator never reads: the dummy run's free pads, its pads'
    paddings and mask, and the ideal seeds. -/
abbrev SimUnread :=
  (Fin 2 → (Fin (exposedCount S) → F) × F × F) ×
    ((Fin 2 → Fin innerPadding → F) × (Fin 2 → Fin innerPadding → F) ×
      (Fin 2 → FlockSoundness.ZK.PadIdx (exposedCount S) → F)) × Unread leaf saltBits low S c M

/-- The draw the simulator's window reads, from the core's simulator randomness and hidden salts and what the core's
    simulator never reads beside them. -/
abbrev SimSorted :=
  (((Level0Draw (F := F) saltBits low S sl c) × (Fin 2 → PadsWindow F (padCount S) saltBits)) ×
    (Fin 2 → SimRepDraw (F := F) S saltBits)) × SimUnread leaf saltBits low S c M

/-- The core's simulator randomness and hidden salts, what the core's simulator never reads beside them, sorted by
    where the simulator's window reads them. -/
def simSortFun (y : ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S) :
    SimSorted leaf saltBits low S sl c M :=
  let σ := y.1.1
  let ys := y.1.2
  let s := σ.2.2.2.1.2.2.2
  ((((((s.1, fun q => ys (.inl q)), s.2.2.2.2.2.2.2.2), σ.1.1, σ.2.1.2.1, (σ.2.1.1, σ.2.1.2.2)), y.2.1),
    fun r => (((σ.2.2.1.2 r).1, y.2.2.1 r), quadEquiv.symm σ.1.2 r, (σ.2.2.1.2 r).2.1, (σ.2.2.1.2 r).2.2,
      (σ.2.2.2.2.2.2 r, σ.2.2.2.2.2.1 r), (σ.2.2.2.2.1 r, y.2.2.2 r), (s.2.2.2.1 r, fun k => ys (.inr (r, k))),
      s.2.2.2.2.2.2.1 r)),
    (σ.2.2.1.1, (σ.2.2.2.1.1, σ.2.2.2.1.2.1, σ.2.2.2.1.2.2.1),
      (s.2.1, s.2.2.1, s.2.2.2.2.1, s.2.2.2.2.2.1, s.2.2.2.2.2.2.2.1)))

/-- Its inverse. -/
def simSortInv (x : SimSorted leaf saltBits low S sl c M) :
    ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S :=
  let L := x.1.1.1
  let d := x.1.2
  let U := x.2
  ((((L.2.1, quadEquiv fun r => (d r).2.1), (L.2.2.2.1, L.2.2.1, L.2.2.2.2),
      (U.1, fun r => ((d r).1.1, (d r).2.2.1, (d r).2.2.2.1)),
      ((U.2.1.1, U.2.1.2.1, U.2.1.2.2, (L.1.1.1, U.2.2.1, U.2.2.2.1, fun r => (d r).2.2.2.2.2.2.1.1, U.2.2.2.2.1,
        U.2.2.2.2.2.1, fun r => (d r).2.2.2.2.2.2.2, U.2.2.2.2.2.2, L.1.2)),
        fun r => (d r).2.2.2.2.2.1.1, fun r => (d r).2.2.2.2.1.2, fun r => (d r).2.2.2.2.1.1)),
    fun h => match h with
      | .inl q => L.1.1.2 q
      | .inr (r, k) => (d r).2.2.2.2.2.2.1.2 k),
    (x.1.1.2, fun r => (d r).1.2, fun r => (d r).2.2.2.2.2.1.2))

omit [DecidableEq F] in
theorem simSort_left (y : ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S) :
    simSortInv lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
      (simSortFun lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M y) = y := by
  obtain ⟨⟨σ, ys⟩, ex⟩ := y
  refine Prod.ext (Prod.ext (Prod.ext (Prod.ext rfl (quadEquiv.apply_symm_apply σ.1.2)) rfl) ?_) rfl
  funext h
  rcases h with q | ⟨r, k⟩ <;> rfl

omit [DecidableEq F] in
theorem simSort_right (x : SimSorted leaf saltBits low S sl c M) :
    simSortFun lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
      (simSortInv lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M x) = x := by
  obtain ⟨⟨⟨L, P⟩, d⟩, U⟩ := x
  refine Prod.ext (Prod.ext rfl ?_) rfl
  funext r
  exact Prod.ext rfl (Prod.ext (congrFun (quadEquiv.symm_apply_apply fun r => (d r).2.1) r) rfl)

/-- **The sorting as a bijection.** -/
def simSort : ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S ≃
    SimSorted leaf saltBits low S sl c M where
  toFun := simSortFun lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
  invFun := simSortInv lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
  left_inv := simSort_left lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
  right_inv := simSort_right lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

/-- **The simulator's window from the core's simulator randomness**, given the hidden salts and what the core's
    simulator never reads; with them, what the simulator never reads. -/
def simSplit (al : sl.Aligned S) (hc : c.Fit) :
    ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S ≃
      SimWindow F S sl saltBits × SimUnread leaf saltBits low S c M :=
  (simSort lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).trans
    (Equiv.prodCongr ((Equiv.prodCongr (windowOf saltBits low S sl c al (Equiv.refl _))
      (Equiv.piCongrRight fun r => simRepEquiv S saltBits low c r (padsShown_fit low S c hc r))).trans
        SimWindow.equiv.symm) (Equiv.refl _))

omit [DecidableEq F] in
/-- **On the window from the core's simulator randomness, the simulator's tape agrees with it** where the simulator
    reads it. -/
theorem simSplit_reads (al : sl.Aligned S) (hc : c.Fit)
    (y : ((𝒯).SimRand × ((𝒯).Hid → SaltBits saltBits)) × SimExtra (F := F) saltBits S) :
    SimReads lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M y.1.1 y.1.2
      (simWindow saltBits (simSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        al hc y).1) := by
  obtain ⟨⟨σ, ys⟩, ex⟩ := y
  refine ⟨saltsEquiv_ofFn saltBits low S c _ _ _, maskEquiv_bits S sl al _, rfl, fun r =>
    ⟨fun q hq => coveredEquiv_exposed S _ _ q hq, fun _ _ => rfl, rfl, rfl, yEquiv_ofFn S _ _,
      fun q => colsEquiv_shown S low c r _ _ _ q, columnsEquiv_salts saltBits low S c r _ _ _, rfl⟩⟩

end split

section link
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

/-- **Link 2 holds** (`SimAssembled`). -/
theorem sim_assembled : SimAssembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D
    commit constraints slot := by
  intro M s c cov hc _ Ev
  let e := simSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
    c M cov.2.1 hc
  have : Nonempty (SimExtra (F := F) saltBits (constraints s)) :=
    ⟨(fun _ => ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ _ => false, fun _ => false⟩, fun _ _ => 0,
      fun _ _ => 0)⟩
  let : Fintype (Fin 2 → (Fin (exposedCount (constraints s)) → F) × F × F) := inferInstance
  let : Fintype ((Fin 2 → Fin innerPadding → F) × (Fin 2 → Fin innerPadding → F) ×
      (Fin 2 → FlockSoundness.ZK.PadIdx (exposedCount (constraints s)) → F)) := inferInstance
  let : Fintype (Unread leaf saltBits low (constraints s) c M) := inferInstance
  have : Nonempty (SimUnread leaf saltBits low (constraints s) c M) :=
    ⟨(fun _ => (fun _ => 0, 0, 0), (fun _ _ => 0, fun _ _ => 0, fun _ _ => 0), Classical.ofNonempty)⟩
  refine prCoin_relabel e.symm _ _ (fun x => ?_) Ev
  obtain ⟨y, rfl⟩ := e.surjective x
  rw [Equiv.symm_apply_apply]
  exact sim_pointwise lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
    slot M s c cov hc y.1.1 y.1.2 _ (simSplit_reads lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low (constraints s) (slot s) c M cov.2.1 hc y)

end link

end Constructions.FlockTyped
