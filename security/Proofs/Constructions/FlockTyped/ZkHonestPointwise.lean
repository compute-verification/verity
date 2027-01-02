module

public import Proofs.Constructions.FlockTyped.ZkHonestLink

/-! Link 1a (`honest_pointwise`): on the honest tape, the masked prover's answer is `assemble` of the core's real view,
repetition by repetition (`honest_rep`): level 0's tree and openings from its rows, salts and leaves by position, the
pads' tree from its columns, the covered messages (`messages_view`), the levels above level 0 (`above_eq`) and the
inner argument's answer (`replay_view`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security Common

/-! ## Blocks of a flattened list, and leaves by position -/

theorem length_flatMap_blocks {α : Type} (σ : ℕ → List α) (k : ℕ) :
    ∀ N, (∀ q < N, (σ q).length = k) → ((List.range N).flatMap σ).length = N * k
  | 0, _ => by simp
  | N + 1, h => by
    rw [List.range_succ, List.flatMap_append, List.length_append,
      length_flatMap_blocks σ k N fun q hq => h q (by omega)]
    simp [h N (by omega), Nat.succ_mul]

/-- Block p of a flattening of blocks of k entries each. -/
theorem block_flatMap {α : Type} (σ : ℕ → List α) (k : ℕ) :
    ∀ N, (∀ q < N, (σ q).length = k) → ∀ p < N, (((List.range N).flatMap σ).drop (p * k)).take k = σ p
  | 0, _, p, hp => absurd hp (by omega)
  | N + 1, h, p, hp => by
    have hA := length_flatMap_blocks σ k N fun q hq => h q (by omega)
    rw [List.range_succ, List.flatMap_append]
    rcases Nat.lt_succ_iff_lt_or_eq.mp hp with hp | rfl
    · have le : (p + 1) * k ≤ N * k := Nat.mul_le_mul_right _ hp
      rw [List.drop_append_of_le_length (by rw [hA]; nlinarith),
        List.take_append_of_le_length (by rw [List.length_drop, hA, Nat.add_mul] at *; omega)]
      exact block_flatMap σ k N (fun q hq => h q (by omega)) p hp
    · rw [List.drop_left' hA]
      simp [List.take_of_length_le (h p (by omega)).le]

/-- Level zero consumes exactly its own salt blocks, independently of
all randomness reserved for later levels. -/
theorem saltsAt_blocks (saltBits : ℕ) (S : Constraints) (σ : ℕ → List Bool)
    (hl : ∀ q < 2 ^ (hiddenLevel0 S.m).d, (σ q).length = saltBits)
    (X : List Bool) (p : ℕ) (hp : p < 2 ^ (hiddenLevel0 S.m).d) :
    (saltsAt saltBits (hiddenSchedule S.m)
      ((List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap σ ++ X) 0).getD p [] = σ p := by
  have hA := length_flatMap_blocks _ saltBits _ hl
  have le : (p + 1) * saltBits ≤ 2 ^ (hiddenLevel0 S.m).d * saltBits := Nat.mul_le_mul_right _ hp
  have e : ∀ t : List Bool,
      (saltsAt saltBits (hiddenSchedule S.m) t 0).getD p [] = (t.drop (p * saltBits)).take saltBits :=
    fun t => by
      rw [saltsAt_eq]
      rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by exact hp)]
      simp
  rw [e, List.drop_append_of_le_length (by rw [hA, Nat.add_mul] at *; omega),
    List.take_append_of_le_length (by rw [List.length_drop, hA, Nat.add_mul] at *; omega)]
  exact block_flatMap _ saltBits _ hl p hp

section positions
variable {α : Type} [Inhabited α] {n n' : ℕ} (d : ℕ) (opened : List ℕ) (a : Fin n → α) (b : Fin n' → α)

/-- An opened leaf is read where it is listed. -/
theorem byPosition_opened (hn : opened.length = n) (nd : opened.Nodup) (k : Fin n) (hid : List ℕ) :
    byPosition opened hid a b (opened.getD k.val 0) = a k := by
  have hk : k.val < opened.length := hn ▸ k.isLt
  have e : opened.getD k.val 0 = opened[k.val] := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; rfl
  have hidx : opened.idxOf opened[k.val] = k.val := by simpa using List.get_idxOf nd ⟨k.val, hk⟩
  rw [e]
  simp only [byPosition, List.contains_iff_mem, List.getElem_mem, ↓reduceIte, atIdx, hidx, k.isLt, ↓reduceDIte]

/-- Another leaf is read where it is listed. -/
theorem byPosition_others (hn' : (others d opened).length = n') (k : Fin n') :
    byPosition opened (others d opened) a b ((others d opened).getD k.val 0) = b k := by
  have hk : k.val < (others d opened).length := hn' ▸ k.isLt
  have e : (others d opened).getD k.val 0 = (others d opened)[k.val] := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; rfl
  have nm : (others d opened)[k.val] ∉ opened := (mem_others.mp (List.getElem_mem hk)).2
  have hidx : (others d opened).idxOf (others d opened)[k.val] = k.val := by
    simpa using List.get_idxOf (others_nodup d opened) ⟨k.val, hk⟩
  rw [e]
  simp only [byPosition, List.contains_iff_mem, nm, ↓reduceIte, atIdx, hidx, k.isLt, ↓reduceDIte]

/-- Every position below 2^d is read from one of the two lists. -/
theorem byPosition_prop (hn : opened.length = n) (hn' : (others d opened).length = n') (P : α → Prop)
    (ha : ∀ k, P (a k)) (hb : ∀ k, P (b k)) (j : ℕ) (hj : j < 2 ^ d) :
    P (byPosition opened (others d opened) a b j) := by
  unfold byPosition
  by_cases h : j ∈ opened
  · have hi : opened.idxOf j < n := hn ▸ List.idxOf_lt_length_iff.mpr h
    simp only [List.contains_iff_mem, h, ↓reduceIte, atIdx, hi, ↓reduceDIte]
    exact ha _
  · have m : j ∈ others d opened := mem_others.mpr ⟨hj, h⟩
    have hi : (others d opened).idxOf j < n' := hn' ▸ List.idxOf_lt_length_iff.mpr m
    simp only [List.contains_iff_mem, h, ↓reduceIte, atIdx, hi, ↓reduceDIte]
    exact hb _

/-- A listed position's index is its place in the list. -/
theorem getD_idxOf (l : List ℕ) (p : ℕ) (hp : p ∈ l) : l.getD (l.idxOf p) 0 = p := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (List.idxOf_lt_length_iff.mpr hp)]
  simp

end positions

section honest
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

/-! ### The honest tape's salts -/

omit [DecidableEq F] in
theorem honestSalts0_length
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (p : ℕ) (hp : p < 2 ^ (hiddenLevel0 S.m).d) :
    (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys p).length =
      saltBits := by
  unfold honestSalts0
  exact byPosition_prop (hiddenLevel0 S.m).d (c.opened0 low) _ _ rfl rfl (fun l : List Bool => l.length = saltBits)
    (fun _ => List.length_ofFn) (fun _ => List.length_ofFn) p hp

omit [DecidableEq F] in
/-- **Level 0's salts on a tape that starts with the honest ones** are the honest ones, by position. -/
theorem saltsAt_honest
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (X : List Bool) (p : ℕ) (hp : p < 2 ^ (hiddenLevel0 S.m).d) :
    (saltsAt saltBits (hiddenSchedule S.m) ((List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
        (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys) ++ X)
        0).getD p [] =
      honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys p := by
  have hl := honestSalts0_length lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys
  exact saltsAt_blocks saltBits S _ hl X p hp

omit [DecidableEq F] in
/-- **Repetition r's tape on the honest one**: level 0's salts, then its own salts above level 0. -/
theorem honest_repetition (z : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (r : Fin 2) :
    ((⟨z, (honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ
        ys).salts⟩ : Witness S).repetition saltBits r.val).tape =
      (List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
          (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys) ++
        (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ r ++
          if r = 0 then
            honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ 1
          else []) := by
  have hA := length_flatMap_blocks _ saltBits _ (honestSalts0_length lagrange skip pinned packing ω padding node leaf
    tauLeaf saltBits point low S sl c M κ ys)
  have hB : ∀ r, (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ
      r).length = ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
        ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).headD 0 := fun _ => List.length_ofFn
  simp only [Witness.repetition, repetitionTape, saltOffset, Nat.zero_mul, Nat.add_zero, honestTape, schedule_headD, List.append_assoc]
  rw [List.take_left' hA]
  fin_cases r
  · simp only [Fin.zero_eta, Fin.isValue, zero_mul, add_zero, ↓reduceIte]
    rw [List.drop_left' hA]
  · simp only [Fin.mk_one, Fin.isValue, one_mul, one_ne_zero, ↓reduceIte, List.append_nil]
    rw [← List.append_assoc, List.drop_left' (by rw [List.length_append, hA, hB, schedule_headD])]

omit [DecidableEq F] in
/-- Each repetition's tape on the honest one holds its salts. -/
theorem honest_salted (z : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (r : Fin 2) :
    ((⟨z, (honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ
        ys).salts⟩ : Witness S).repetition saltBits r.val).Salted saltBits := by
  have hA := length_flatMap_blocks _ saltBits _ (honestSalts0_length lagrange skip pinned packing ω padding node leaf
    tauLeaf saltBits point low S sl c M κ ys)
  have hB : ∀ r, (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ
      r).length = ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
        ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).headD 0 := fun _ => List.length_ofFn
  have hle : ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).headD 0 ≤
      ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum := by
    cases (schedule S.m).map fun lv => 2 ^ lv.d * saltBits <;> simp
  rw [Witness.Salted, honest_repetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
    c M z κ ys r]
  simp only [List.length_append, hA, hB]
  rw [schedule_headD] at hle ⊢
  split <;> simp only [List.length_nil, hB] <;> omega

/-! ### Level 0 -/

omit [DecidableEq F] in
/-- **Level 0's tree on the honest tape is `assemble`'s**: on a tape that starts with the honest salts. -/
theorem layers0_honest (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (X : List Bool) :
    (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S ⟨filledAt S sl w κ.1,
        (List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
          (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys) ++ X⟩
        (blindsAt S κ.2.1)).1.layers =
      assembleLayers0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys) := by
  have := level0_leaves ω padding packing S leaf (packed packing.pack (⟨filledAt S sl w κ.1, []⟩ : Witness S)) κ.2.1
    (c.opened0 low) rfl rfl _ _
    (saltsAt_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys X)
    ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys).leaves0.1
    ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys).leaves0.2
    (fun k => by
      simp only [honestSalts0]
      rw [byPosition_opened (c.opened0 low) (fun q => (κ.2.2.2.2.2.2.1 q).bits) (fun q => (ys (.inl q)).bits) rfl
        (List.nodup_dedup _) k]
      rfl)
    (fun k => by
      simp only [honestSalts0, MaskedSessionCoins.hidden0]
      rw [byPosition_others (hiddenLevel0 S.m).d (c.opened0 low) (fun q => (κ.2.2.2.2.2.2.1 q).bits)
        (fun q => (ys (.inl q)).bits) rfl k, M.leaf_eq]
      rfl)
  rw [hiddenCommit_eq]
  simp only [commitRows, Common.Merkle.publish, List.length_map, List.length_range]
  exact congrArg (layersUp node _) this

/-! ### The openings -/

omit [CharP F 2] [DecidableEq F] in
/-- **The masked opening's first answer is level 0's**: at its query coins, on its hidden commitment. -/
theorem openHidden_head (W : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S) (k : MaskedCoins F S)
    (hfit : k.Fit) :
    (openHidden ω padding node leaf low saltBits packing.pack packing.bit S W bl rep b k.opening).1 =
      (ask ω low (hiddenLevel0 S.m) (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S W bl).1
        k.query0).2 ::
        (openHidden ω padding node leaf low saltBits packing.pack packing.bit S W bl rep b k.opening).1.tail := by
  obtain ⟨-, hlen, -⟩ := hfit.1
  have hl : (hiddenSchedule S.m).length = levelsAt S.m := by simp [hiddenSchedule, schedule]
  obtain ⟨f0, fs, hfs⟩ : ∃ f0 fs, k.plain.opening.folds = f0 :: fs := by
    cases e : k.plain.opening.folds with
    | nil => rw [e, hl] at hlen; simp at hlen; unfold levelsAt at hlen; split_ifs at hlen
    | cons f fs => exact ⟨_, _, rfl⟩
  have hn : (hiddenSchedule S.m).length - 1 = (levelsAt S.m - 2) + 1 := by
    rw [hl]; unfold levelsAt; split_ifs <;> omega
  obtain ⟨f, hf⟩ : ∃ f, f = (hiddenRounds (hiddenLevel0 S.m) bl rep (firstFront S (packed packing.pack W) b
      k.plain.opening).1 k.plain.opening.lanes0 k.pair).1 := ⟨_, rfl⟩
  set cm := (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S W bl).1
  obtain ⟨o, ho⟩ : ∃ o, (openHidden ω padding node leaf low saltBits packing.pack packing.bit S W bl rep b
      k.opening).1 = (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) W.tape f cm
        (k.plain.opening.folds.modifyHead fun fc => { fc with rounds := [] })).2.2.2 ++ [o] :=
    ⟨_, by rw [openHidden_eq, hf]; rfl⟩
  rw [hfs, List.modifyHead_cons] at ho
  have e5 := (levelsFrom_cm ω node leaf low saltBits packing.bit (hiddenSchedule S.m) W.tape f cm cm
    { f0 with rounds := [] } fs _ hn).2.2.2.2
  rw [ho, e5, List.cons_append, List.tail_cons]
  simp only [MaskedCoins.query0, hfs, List.headD_cons]
  rfl

theorem atD_val {α : Type} {n : ℕ} (d : α) (f : Fin n → α) (q : Fin n) : atD d f q.val = f q := by
  simp [atD]

omit [DecidableEq F] in
/-- An opened row of the core's view is level 0's row there. -/
theorem row_view (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits)
    (q : Fin (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nS) :
    let v := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys
    (v.rows q, v.xrows q) = rowValues ω padding S (packed packing.pack (⟨filledAt S sl w κ.1, []⟩ : Witness S)) κ.2.1
      ((c.opened0 low).getD q.val 0) := by
  refine Prod.ext (funext fun l => ?_) (funext fun r => funext fun i => ?_)
  · show (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).rows w κ.1
      κ.2.1.1 q l = _
    simp only [FlockSoundness.ZK.Table.rows, rowValues]
    rfl
  · show (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).xrows κ.2.1.2.1
      κ.2.1.2.2 q r i = _
    simp only [FlockSoundness.ZK.Table.xrows, rowValues]
    rfl

omit [DecidableEq F] in
/-- **Level 0's answer on the honest tape is `assemble`'s**: the opened rows, their salts and paths, on a tape that
    starts with the honest salts. -/
theorem query0_honest (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (X : List Bool) (r : Fin 2) :
    (assembleRep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys)
        r).1.table =
      (ask ω low (hiddenLevel0 S.m) (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S
        ⟨filledAt S sl w κ.1, (List.range (2 ^ (hiddenLevel0 S.m).d)).flatMap
          (honestSalts0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys) ++ X⟩
        (blindsAt S κ.2.1)).1 (c.rep r).query0).2 ::
        (((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ
          ys).lig r).openings := by
  have mem : ∀ p ∈ (c.rep r).rows0 low, p ∈ c.opened0 low := fun p hp => by
    simp only [MaskedSessionCoins.opened0, List.mem_dedup, List.mem_append]
    fin_cases r
    · exact Or.inl hp
    · exact Or.inr hp
  have lt : ∀ p ∈ (c.rep r).rows0 low, p < 2 ^ (hiddenLevel0 S.m).d := positions_lt low _ _
  have at0 : ∀ p ∈ (c.rep r).rows0 low, ∃ q : Fin
      (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nS,
      (c.opened0 low).getD q.val 0 = p ∧
      (c.opened0 low).idxOf p = q.val := fun p hp =>
    ⟨⟨_, List.idxOf_lt_length_iff.mpr (mem p hp)⟩, getD_idxOf _ p (mem p hp), rfl⟩
  rw [hiddenCommit_eq]
  rw [ask_eq]
  show List.cons _ _ = List.cons _ _
  refine congrArg₂ List.cons ?_ rfl
  show Queried.mk _ _ _ = Queried.mk _ _ _
  refine congr (congr (congrArg Queried.mk ?_) ?_) ?_
  · refine List.map_congr_left fun p hp => ?_
    obtain ⟨q, hq, hi⟩ := at0 p hp
    show _ = ((List.range (2 ^ (hiddenLevel0 S.m).d)).map (hiddenRow ω padding packing.bit (hiddenLevel0 S.m)
      (blindsAt S κ.2.1) (packed packing.pack (⟨filledAt S sl w κ.1, []⟩ : Witness S)))).getD p []
    beta_reduce
    rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (lt p hp), Option.map_some,
      Option.getD_some, hi, atD_val, atD_val]
    exact (congrArg (column0 packing) (row_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point
      low S sl c M w κ ys q)).trans ((hiddenRow_core ω padding packing S _ κ.2.1 _).symm.trans
        (congrArg (hiddenRow ω padding packing.bit (hiddenLevel0 S.m) (blindsAt S κ.2.1)
          (packed packing.pack (⟨filledAt S sl w κ.1, []⟩ : Witness S))) hq))
  · refine List.map_congr_left fun p hp => ?_
    obtain ⟨q, hq, hi⟩ := at0 p hp
    show _ = (saltsAt saltBits (hiddenSchedule S.m) _ 0).getD p []
    beta_reduce
    rw [saltsAt_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys X p
      (lt p hp), hi, atD_val, ← hq]
    exact (byPosition_opened (c.opened0 low) (fun q => (κ.2.2.2.2.2.2.1 q).bits) (fun q => (ys (.inl q)).bits) rfl
      (List.nodup_dedup _) q _).symm
  · rw [← hiddenCommit_eq,
      layers0_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w κ ys X]
    rfl

/-! ### The pads -/

omit [DecidableEq F] in
/-- A shown column of the core's view is the honest pads' code there. -/
theorem shown_code (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (r : Fin 2)
    (k : Fin (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nQ)
    (j : ℕ)
    (hj : (c.shown low r).getD k.val 0 = j) :
    let v := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys
    let x := point j
    v.ch r k = codeAt (withPadding (closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r)
        (κ.2.2.2.2.2.1 r)).h) (κ.2.2.2.1 r)) x ∧
      v.cm r k = codeAt (withPadding (fun i => κ.2.2.2.2.2.1 r (toPadIdx S i)) (κ.2.2.2.2.1 r)) x := by
  intro v x
  subst hj
  have cl := closePads_padsAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)
  exact ⟨(codeAt_core S _ _ x _ cl).symm, (codeAt_core S _ _ x (κ.2.2.2.2.2.1 r) fun _ => rfl).symm⟩

omit [DecidableEq F] in
/-- A hidden pads leaf of the core's real view is the honest pads' column leaf there. -/
theorem unshown_leaf (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (r : Fin 2)
    (k : Fin (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nPU) :
    let v := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys
    let x := point ((c.unshown low r).getD k.val 0)
    (v.leavesP r).2 k = leaf [packing.bit (codeAt (withPadding (closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r)
        (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h) (κ.2.2.2.1 r)) x),
      packing.bit (codeAt (withPadding (fun i => κ.2.2.2.2.2.1 r (toPadIdx S i)) (κ.2.2.2.2.1 r)) x)]
        (ys (.inr (r, k))).bits := by
  intro v x
  have cl := closePads_padsAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)
  exact (M.leaf_eq _ _).symm.trans (congrArg₂ (fun a b => leaf [packing.bit a, packing.bit b] (ys (.inr (r, k))).bits)
    (codeAt_core S _ _ x _ cl).symm (codeAt_core S _ _ x (κ.2.2.2.2.2.1 r) fun _ => rfl).symm)

omit [DecidableEq F] in
/-- **The honest pads' tree is `assemble`'s**: its columns' leaves rebuilt by position, at column coins of the
    deployed length. -/
theorem padsLayers_honest (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) (r : Fin 2) (hcol : (c.rep r).inner.columns.length = innerQueries) :
    let P := (honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys).pads r
    let v := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys
    padsLayers node leaf packing.bit point { P with h := closePads S P.h } =
      layersUp node (innerDepth (padCount S)) ((List.range (2 ^ innerDepth (padCount S))).map
        (byPosition (c.shown low r) (c.unshown low r) (v.leavesP r).1 (v.leavesP r).2)) := by
  intro P v
  have hn := padsShown_length low (padCount S) _ hcol
  have hn' : (others (innerDepth (padCount S)) (c.shown low r)).length = 2 ^ innerDepth (padCount S) - innerQueries := by
    exact (others_length _ (c.shown low r) (padsShown_nodup low _ _) (padsShown_lt low _ _)).trans (congrArg _ hn)
  have cl := closePads_padsAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)
  refine congrArg (layersUp node _) (List.map_congr_left fun j hj => (byPosition_eq
    (n := (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nQ)
    (n' := (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nPU)
    _ (c.shown low r) hn
    hn' _ _
    (columnLeaf leaf packing.bit point { P with h := closePads S P.h }) (fun k => ?_) (fun k => ?_) j
    (List.mem_range.mp hj)).symm)
  · obtain ⟨e1, e2⟩ := shown_code lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
      w κ ys r k _ rfl
    show leaf [packing.bit (v.ch r k), packing.bit (v.cm r k)] (κ.2.2.2.2.2.2.2.2.2.1 r k).bits =
      leaf [_, _] (byPosition (c.shown low r) (c.unshown low r) (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits)
        (fun k => (ys (.inr (r, k))).bits) ((c.shown low r).getD k.val 0))
    rw [e1, e2, byPosition_opened (c.shown low r) (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits)
      (fun k => (ys (.inr (r, k))).bits) hn (padsShown_nodup low _ _) k]
    rfl
  · rw [unshown_leaf lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w κ ys r k]
    show _ = leaf [_, _] (byPosition (c.shown low r) (others _ (c.shown low r))
      (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits) (fun k => (ys (.inr (r, k))).bits)
      ((others (innerDepth (padCount S)) (c.shown low r)).getD k.val 0))
    rw [byPosition_others _ (c.shown low r) (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits)
      (fun k => (ys (.inr (r, k))).bits) hn' k]
    rfl

/-! ### One repetition -/

/-- **The rebuilt messages are the honest prover's on its tape**: where the tape's salts past level 0's are the core's,
    `messagesAt` of the core's view is the honest prover's covered messages. -/
theorem messages_honest (r : Fin 2) (w : Table S)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand) (t : List Bool)
    (htape : (t.drop (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
          (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (κ.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r i = 1))
    (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hz : RegionsPublic S w) (hfit : (c.rep r).Fit) :
    let z := filledAt S sl w κ.1
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S κ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2
    let p := closePads S (padsAt S (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)).h
    messagesAt lagrange skip pinned packing S sl c r
        ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).view w κ).pre =
      cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2, o⟩ := by
  intro z fr o p
  obtain ⟨ea, ef, el, ew, -⟩ := above_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
    sl c M r w κ.1 κ.2.1 t _ htape hfit h1 h2
  rw [messages_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ t whole
    al unread h1 h2 hz hfit]
  have e : ∀ (a : Said F) (f : List (Fold Digest F)) (l : List (Said F)) (wd : List F), a = o.after →
      f = o.folds → l = o.last → wd = o.word →
      ({ o with after := a, folds := f, last := l, word := wd } : HiddenResponse Digest F F) = o := by
    rintro _ _ _ _ rfl rfl rfl rfl
    rfl
  exact congrArg (fun x => cover p ⟨fr.1.2, fr.2.1.2, fr.2.2.2, x⟩) (e _ _ _ _ ea.symm ef.symm el.symm ew.symm)


/-- **Repetition r on the honest tape is `assemble`'s**: at a table with public regions whose regions are of whole words, on an
    aligned slot they do not read, and coins of the deployed lengths. -/
theorem honest_rep (w : Table S) (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m)
    (h2 : S.m ≤ 35) (hz : RegionsPublic S w) (r : Fin 2) (hfit : (c.rep r).Fit)
    (κ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Rand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hid →
      SaltBits saltBits) :
    let tape := honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys
    (repetitionResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
        ((⟨filledAt S sl w κ.1, tape.salts⟩ : Witness S).repetition saltBits r.val) tape.blinds r.val (link S c.points)
        (tape.pads r) (c.rep r)).1 =
      assembleRep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).viewR w κ ys) r := by
  intro tape
  have htape := honest_repetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (filledAt S sl w κ.1) κ ys r
  have hab : (((⟨filledAt S sl w κ.1, tape.salts⟩ : Witness S).repetition saltBits r.val).tape.drop
      (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
      (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
        (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (κ.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r i = 1) := by
    rw [htape, hiddenAbove, hiddenFirst, List.drop_left' (length_flatMap_blocks _ saltBits _
      (honestSalts0_length lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys)),
      List.take_left' (l₁ := honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
        c M κ r) List.length_ofFn]
    rfl
  have eo := (above_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ.1 κ.2.1
    _ _ hab hfit h1 h2).2.2.2.2
  have hm := messages_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ _
    hab whole al unread h1 h2 hz hfit
  have hrv := replay_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ
    ((⟨filledAt S sl w κ.1, tape.salts⟩ : Witness S).repetition saltBits r.val).tape whole al unread h1 h2 hz hfit
  have hrep := repeated_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ
  have hinn := innerMsg_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w κ
  have hP := padsLayers_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w κ ys
    r hfit.2.2
  have hq := query0_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w κ ys
    (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ r ++
      if r = 0 then honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ 1
      else []) r
  rw [← htape] at hq
  have cl := closePads_padsAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (κ.2.2.1 r) (κ.2.2.2.1 r) (κ.2.2.2.2.1 r) (κ.2.2.2.2.2.1 r)
  have hτ := (congrArg (fun l : Affine F (padCount S) =>
      padDot l.coeff (List.ofFn fun j => κ.2.2.2.2.2.1 r (toPadIdx S j)))
    hrv.symm).trans (padDot_core S _ _)
  have hn := padsShown_length low (padCount S) _ hfit.2.2
  have hjs : ∀ j ∈ columnsAt (k := padCount S) low (c.rep r).inner.columns, j ∈ c.shown low r := fun j hj => by
    have hlt : j < 2 ^ innerDepth (padCount S) := by
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp hj
      exact Nat.mod_lt _ (by positivity)
    simp only [MaskedSessionCoins.shown]
    rw [padsShown_eq]
    exact List.mem_append_left _ (List.mem_filter.mpr ⟨List.mem_range.mpr hlt, List.contains_iff_mem.mpr hj⟩)
  have atP : ∀ j ∈ columnsAt (k := padCount S) low (c.rep r).inner.columns, ∃ q : Fin
      (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).nQ,
      (c.shown low r).getD q.val 0 = j ∧ (c.shown low r).idxOf j = q.val := fun j hj =>
    ⟨⟨_, lt_of_lt_of_eq (List.idxOf_lt_length_iff.mpr (hjs j hj)) hn⟩, getD_idxOf _ j (hjs j hj), rfl⟩
  refine Prod.ext ?_ ?_
  · unfold repetitionResponse maskedRepetitionResponse
    rw [Wide.tabulate_id]
    show MaskedOpenings.mk _ _ = MaskedOpenings.mk _ _
    refine congr (congrArg MaskedOpenings.mk ?_) ?_
    · exact (openHidden_head packing ω padding node leaf saltBits low S _ (blindsAt S κ.2.1) r.val _ (c.rep r)
        hfit).trans
        ((congrArg (List.cons _) eo).trans hq.symm)
    · show InnerOpenings.mk _ _ _ _ _ = InnerOpenings.mk _ _ _ _ _
      refine congr (congr (congr (congr (congrArg InnerOpenings.mk ?_) rfl) ?_) ?_) ?_
      · exact hτ
      · refine List.map_congr_left fun j hj => ?_
        obtain ⟨q, hq', hi⟩ := atP j hj
        obtain ⟨e1, e2⟩ := shown_code lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c
          M w κ ys r q j hq'
        beta_reduce
        rw [hi, atD_val, atD_val]
        exact (Prod.ext e1 e2).symm
      · refine List.map_congr_left fun j hj => ?_
        obtain ⟨q, hq', hi⟩ := atP j hj
        beta_reduce
        rw [hi, atD_val]
        exact (congrArg (byPosition (c.shown low r) (c.unshown low r) (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits)
          (fun k => (ys (.inr (r, k))).bits)) hq'.symm).trans (byPosition_opened (c.shown low r)
            (fun k => (κ.2.2.2.2.2.2.2.2.2.1 r k).bits) (fun k => (ys (.inr (r, k))).bits) hn (padsShown_nodup low _ _)
            q _)
      · exact congrArg (fun L => List.map (siblings L (innerDepth (padCount S)))
          (columnsAt (k := padCount S) low (c.rep r).inner.columns)) hP
  · have hI : (repetitionResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
        ((⟨filledAt S sl w κ.1, tape.salts⟩ : Witness S).repetition saltBits r.val) tape.blinds r.val (link S c.points)
        (tape.pads r) (c.rep r)).1.2 =
        let W := (⟨filledAt S sl w κ.1, tape.salts⟩ : Witness S).repetition saltBits r.val
        let fr := frontPhases lagrange skip pinned packing S c r (filledAt S sl w κ.1)
        let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S W tape.blinds r.val fr.2.2.1
          (c.rep r).opening).2
        let p : Pads F (padCount S) := { tape.pads r with h := closePads S (tape.pads r).h }
        let m := cover p.h ⟨fr.1.2, fr.2.1.2, fr.2.2.2, o⟩
        let mf := maskedFront lagrange skip pinned packing S (link S c.points) m (fr.1.1.c + p.h (Slot.c : Slot S).index)
          (c.rep r).plain
        let hand := handOver (laneClaim mf.1.total (read m).opening (c.rep r).plain.opening) (read m).opening.handOver
          (c.rep r).pair
        ⟨padsRoot node leaf packing.bit point p, m,
          (innerResponse node leaf tauLeaf packing.bit point low p fr.1.1.c (mf.2.2 ++ hand) (c.rep r).inner).2⟩ := by
      unfold repetitionResponse maskedRepetitionResponse
      rw [Wide.tabulate_id]
      rfl
    rw [hI]
    show MaskedResponse.mk _ _ _ = MaskedResponse.mk _ _ _
    refine congr (congr (congrArg MaskedResponse.mk ?_) ?_) ?_
    · exact congrArg (fun L : List (List Digest) => (L.getLastD []).getD 0 default) hP
    · exact hm.symm
    · dsimp only [innerResponse, innerBatch, assembleRep]
      refine congr (congr (congr (congr (congrArg InnerResponse.mk ?_) ?_) ?_) ?_) ?_
      · exact hrep.symm
      · exact (congrArg Prod.fst hinn).symm
      · exact (congrArg Prod.snd hinn).symm
      · exact congrArg (fun x => tauLeaf (packing.bit x) (κ.2.2.2.2.2.2.2.2.2.2.2.2.1 r).bits) hτ
      · refine (zipWith_core S _ _ _ _ _).trans (congrArg₂ (· ++ ·) (congrArg List.ofFn (funext fun i => ?_)) rfl)
        exact congrArg (· + _) (cl i)

end honest

section session
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

omit [Fintype F] in
/-- **Link 1a holds** (`HonestPointwise`). -/
theorem honest_pointwise : HonestPointwise lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D
    commit constraints encode slot := by
  intro M s a c cov hz hc κ ys
  obtain ⟨whole, al, unread, h1, h2⟩ := cov
  have r0 := honest_rep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
    (slot s) c M (encode s a) whole al unread h1 h2 hz 0 hc.1 κ ys
  have r1 := honest_rep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
    (slot s) c M (encode s a) whole al unread h1 h2 hz 1 hc.2 κ ys
  have root := layers0_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
    (slot s) c M (encode s a) κ ys
    (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M κ 0 ++ honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M κ 1)
  simp only [← List.append_assoc] at root
  dsimp only at r0 r1
  rw [repetitionResponse, hiddenCommit_repetition ω padding node leaf saltBits packing.pack packing.bit _ _ _ _
    (honest_salted lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
      c M _ κ ys 0)] at r0
  rw [repetitionResponse, hiddenCommit_repetition ω padding node leaf saltBits packing.pack packing.bit _ _ _ _
    (honest_salted lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
      c M _ κ ys 1)] at r1
  refine (congrArg₂ (fun L (X : (MaskedOpenings Digest F × MaskedResponse Digest F (constraints s)) ×
      (MaskedOpenings Digest F × MaskedResponse Digest F (constraints s))) =>
    (⟨L.getLastD [], X.1.2, X.2.2, (X.1.1, X.2.1)⟩ : MaskedSessionResponse Digest F (constraints s))) root
    (congrArg₂ Prod.mk r0 r1)).trans rfl

end session

end Constructions.FlockTyped
