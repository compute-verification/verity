module

public import Proofs.Constructions.FlockTyped.OpeningRounds

/-! A level's commitment and queries' law, at a field of characteristic 2 (`ask_correct`, the library's `AskCorrect`):
the answers open to the cap, the asked weight is the consistency weight, and the rows' sum is the next table's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-! ## The positions -/

theorem strataOf_le (d : ℕ) : ∀ fuel rem, ∀ c ∈ strataOf d fuel rem, c ≤ d
  | 0, _ => by simp [strataOf]
  | fuel + 1, rem => by
    intro c hc
    simp only [strataOf] at hc
    split_ifs at hc
    · simp at hc
    · rcases List.mem_cons.mp hc with rfl | hc
      · exact min_le_right _ _
      · exact strataOf_le d fuel _ c hc

theorem positions_lt {E : Type} (low : E → ℕ) (lv : Level) (coins : List E) :
    ∀ p ∈ positions low lv coins, p < 2 ^ lv.d := by
  intro p hp
  simp only [positions, List.mem_map] at hp
  obtain ⟨⟨⟨c, s⟩, coin⟩, hm, rfl⟩ := hp
  have hcs := (List.of_mem_zip hm).1
  simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hcs
  obtain ⟨c', hc', s', hs', he⟩ := hcs
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
  have hcd : c' ≤ lv.d := strataOf_le _ _ _ c' hc'
  apply Nat.or_lt_two_pow
  · rw [Nat.shiftLeft_eq]
    calc s' * 2 ^ (lv.d - c') < 2 ^ c' * 2 ^ (lv.d - c') := Nat.mul_lt_mul_of_pos_right hs' (by positivity)
      _ = 2 ^ lv.d := by rw [← pow_add, show c' + (lv.d - c') = lv.d by omega]
  · exact lt_of_lt_of_le (Nat.mod_lt _ (by positivity)) (Nat.pow_le_pow_right two_pos (Nat.sub_le _ _))

/-! ## Sums -/

theorem range_zipIdx {α : Type} (N : ℕ) (f : ℕ → α) :
    ((List.range N).map f).zipIdx = (List.range N).map fun l => (f l, l) := by
  apply List.ext_getElem <;> simp [List.getElem_zipIdx]

theorem list_finset_comm {R α β : Type} [AddCommMonoid R] (s : Finset β) (f : α → β → R) (l : List α) :
    (l.map fun x => ∑ c ∈ s, f x c).sum = ∑ c ∈ s, (l.map fun x => f x c).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp [ih, Finset.sum_add_distrib]

theorem zip_maps {α β γ δ : Type} (l : List α) (f : α → β) (g : α → γ) (h : α → δ) :
    l.zip ((l.map f).zip ((l.map g).zip (l.map h))) = l.map fun p => (p, f p, g p, h p) := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [ih]

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

omit [CharP F 2] in
theorem eqList_getD (fold : List (Wide F)) {k : ℕ} (hk : fold.length = k) (l : ℕ) :
    eqList fold l = eqAt (n := k) (fun i => fold.getD i.val 0) l := by
  subst hk
  simp only [eqList]
  congr 1
  funext j
  simp [List.getD_eq_getElem?_getD, j.isLt]

omit [CharP F 2] in
/-- **The answers open**: for rows of `width` words, every query of a level's commitment opens to its cap. -/
theorem rows_paths [DecidableEq Digest] (lv : Level) (row : ℕ → List Word) (ss : List (List Bool)) (q : QueryCoins F) (width : ℕ)
    (hcap : lv.cap ≤ lv.d) (hss : ss.length = 2 ^ lv.d) (hsalt : ∀ s ∈ ss, s.length = saltBits)
    (hrow : ∀ p < 2 ^ lv.d, (row p).length = width) :
    pathsAt node leaf saltBits width lv (commitRows node leaf lv row ss).2 (positions low lv q.queries)
      (ask ω low lv (commitRows node leaf lv row ss).1 q).2 = true := by
  have pos_lt := positions_lt low lv q.queries
  simp only [pathsAt, ask_eq, commitRows, zip_maps, List.length_map, Bool.and_eq_true, beq_iff_eq,
    List.all_map, List.all_eq_true, Function.comp]
  set rows := (List.range (2 ^ lv.d)).map row
  set bottom := (List.range (2 ^ lv.d)).map fun p => leaf (rows.getD p []) (ss.getD p [])
  have hb : bottom.length = 2 ^ lv.d := by simp [bottom]
  have hrow' : ∀ p < 2 ^ lv.d, (rows.getD p []).length = width := fun p hp => by
    simp [rows, List.getD_eq_getElem?_getD, hp, hrow p hp]
  have hleaf : ∀ p < 2 ^ lv.d, bottom.getD p default = leaf (rows.getD p []) (ss.getD p []) := fun p hp => by
    simp [bottom, List.getD_eq_getElem?_getD, hp]
  refine ⟨⟨⟨⟨?_, trivial⟩, trivial⟩, trivial⟩, fun p hp => ?_⟩
  · rw [Common.Merkle.cap_length node (Nat.sub_le lv.d lv.cap) hb, show lv.d - (lv.d - lv.cap) = lv.cap by omega]
  have hp' := pos_lt p hp
  rw [opens_eq, ← hleaf p hp', Common.Merkle.opensAt_siblings node (Nat.sub_le lv.d lv.cap) hb hp']
  simp only [Bool.and_eq_true, beq_iff_eq, and_true]
  refine ⟨hrow' p hp', hsalt _ ?_⟩
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show p < ss.length by omega), Option.getD_some]
  exact List.getElem_mem _

/-- **A level's commitment and queries' law** (`AskCorrect`). -/
theorem ask_correct [DecidableEq Digest] : AskCorrect node leaf saltBits ω low pack unpack := by
  intro lv g ss fold c hcap hss hsalt hfold hpack
  have pos_lt := positions_lt low lv c.queries
  refine ⟨rows_paths ω node leaf saltBits low lv (codeRow ω unpack lv g) ss c _ hcap hss hsalt fun p _ => by simp [codeRow_eq],
    consistencyTable_fn ω lv _ _, ?_⟩
  · -- the rows' sum
    simp only [enforced]
    set pos := positions low lv c.queries
    set X := fun p cc => xhat ω (svTable ω (lv.cols + 1)) lv.cols p cc
    have hrows : pos.map (fun p => ((List.range (2 ^ lv.d)).map (codeRow ω unpack lv g)).getD p []) =
        pos.map (codeRow ω unpack lv g) :=
      List.map_congr_left fun p hp => by simp [List.getD_eq_getElem?_getD, pos_lt p hp]
    have hrow : ∀ p, ((codeRow ω unpack lv g p).zipIdx.foldl
        (fun acc x => acc + eqList fold x.2 * pack x.1) 0) =
        ∑ l ∈ range (2 ^ lv.lanes), ∑ cc ∈ range (2 ^ lv.cols),
          eqAt (n := lv.lanes) (fun i => fold.getD i.val 0) l * Wide.ofE (g (cc * 2 ^ lv.lanes + l)) *
            Wide.ofE (X p cc) := fun p => by
      rw [codeRow_eq, range_zipIdx, foldl_sum, zero_add, List.map_map, range_sum]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [Function.comp, hpack, foldl_range, smul_ofE, ofE_sum, ofE_mul, Finset.mul_sum, eqList_getD fold hfold]
      exact Finset.sum_congr rfl fun cc _ => by ring
    have hlift : ∀ a : Wide F, Wide.lift (A := F) a = a := fun a => by ext <;> simp [Wide.lift, Sent.zero]
    rw [hlift, hrows, foldl_sum, zero_add, List.zipIdx_map, List.map_map, inner_eq, consistencyTable_fn, pow_succ',
      sum_pairs]
    have hsplit : ∀ cc, Wide.ofE (splitOf (foldLow lv.lanes (fun i => fold.getD i.val 0) fun x => Wide.ofE (g x)) (2 * cc)) *
          consistency ω lv pos c.alpha (2 * cc) +
        Wide.ofE (splitOf (foldLow lv.lanes (fun i => fold.getD i.val 0) fun x => Wide.ofE (g x)) (2 * cc + 1)) *
          consistency ω lv pos c.alpha (2 * cc + 1) =
        ∑ l ∈ range (2 ^ lv.lanes), (pos.zipIdx.map fun x =>
          eqAt (n := lv.lanes) (fun i => fold.getD i.val 0) l * Wide.ofE (g (cc * 2 ^ lv.lanes + l)) *
            Wide.ofE (X x.1 cc) * Wide.ofE (eqList c.alpha x.2)).sum := fun cc => by
      have h0 : 2 * cc % 2 = 0 := by omega
      have h1 : (2 * cc + 1) % 2 = 1 := by omega
      have d0 : 2 * cc / 2 = cc := by omega
      have d1 : (2 * cc + 1) / 2 = cc := by omega
      simp only [splitOf, consistency, h0, h1, d0, d1, ↓reduceIte, one_ne_zero]
      rw [← mul_assoc, show ∀ (a b : F) (w : Wide F), Wide.ofE a * w + Wide.ofE b * Wide.u * w = (Wide.ofE a + Wide.ofE b * Wide.u) * w
        from fun a b w => by ring, ← wide_eta, foldLow_eq, foldl_sum, zero_add, ofE_list_sum,
        Finset.sum_mul]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [List.map_map, ← List.sum_map_mul_left]
      refine congrArg List.sum (List.map_congr_left fun x _ => ?_)
      simp only [Function.comp, ofE_mul, X, show l + 2 ^ lv.lanes * cc = cc * 2 ^ lv.lanes + l by ring]
      ring
    simp only [Function.comp_def, Prod.map_fst, Prod.map_snd, id_eq, hrow, hsplit]
    simp only [Finset.sum_mul, smul_ofE]
    simp only [list_finset_comm]
    conv_rhs => rw [Finset.sum_comm]

end Constructions.FlockTyped
