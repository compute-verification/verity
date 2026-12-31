module

public import Proofs.Constructions.FlockTyped.OpeningWeight

/-! The check's last weight, piece by piece: `residual`'s basis, out-of-domain and query terms, each the honest weight
of that piece carried through the levels that remain (`pipe`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F)

/-! ## `residual`'s pieces, as it writes them -/

/-- The splits' weights from level a + 1 on. -/
def resProdFrom (levels : List (List (Wide F))) (a : ℕ) : Wide F :=
  ((levels.map (·.headD 0)).drop a).foldl (fun acc c => acc * cff c) (1 : Wide F)

/-- An out-of-domain sample's term. -/
def resOod (ext : ℕ) (initial : List (Wide F)) (levels : List (List (Wide F))) (y : ℕ) (o : Sample F) : Wide F :=
  let (fixed, scale) := match o.split with
    | none => ((levels.foldl (fun acc (l : List (Wide F)) => acc ++ l.tail) initial), resProdFrom levels 0)
    | some s => ((levels.drop s).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) [], resProdFrom levels (s + 1))
  let head := (List.range fixed.length).foldl (fun acc t =>
    acc * (1 + Wide.ofE (o.point.getD t 0) + fixed.getD t 0)) (1 : Wide F)
  let tail := (List.range ext).foldl (fun acc j =>
    let zj := o.point.getD (fixed.length + j) 0
    acc * (if (y >>> j) % 2 = 1 then zj else 1 + zj)) (1 : F)
  head * scale * o.β * tail

/-- A level's queries' term. -/
def resQuery (n ext : ℕ) (levels : List (List (Wide F))) (y : ℕ) (cs : Consistency F) : Wide F :=
  let fixed := (levels.drop cs.start).foldl (fun acc l => acc ++ l.tail) []
  let add := cs.positions.zipIdx.foldl (fun acc (p, j) =>
    let wh := whats ω (svTable ω (n + 1)) p cs.cols
    let pj := (List.range fixed.length).foldl (fun acc i =>
      acc * (1 + fixed.getD i 0 * Wide.ofE (1 + wh.getD i 0))) (1 : Wide F)
    let tj := (List.range ext).foldl (fun acc i =>
      if (y >>> i) % 2 = 1 then acc * wh.getD (fixed.length + i) 0 else acc) (1 : F)
    acc + pj * eqList cs.alpha j * tj) (0 : Wide F)
  add * resProdFrom levels cs.start * cs.β

theorem residual_eq (n ext : ℕ) (b : ℕ → F) (initial : List (Wide F)) (levels : List (List (Wide F)))
    (samples : List (Sample F)) (cons : List (Consistency F)) (y : ℕ) :
    residual ω n ext b initial levels samples cons y =
      basisAt n b ((levels.foldl (fun acc (l : List (Wide F)) => acc ++ l.tail) initial) ++ ((List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0)) * resProdFrom levels 0 +
        (samples.map (resOod ext initial levels y)).sum + (cons.map (resQuery ω n ext levels y)).sum := by
  rw [← foldl_sum, ← foldl_sum]
  simp only [residual, ResidualParts.at, residualParts, List.foldl_map]
  rfl

theorem resProdFrom_eq (levels : List (List (Wide F))) (a : ℕ) :
    resProdFrom levels a = ((levels.drop a).map fun l => cff (l.headD 0)).prod := by
  rw [resProdFrom, foldl_mul_eq, one_mul, ← List.map_drop, List.map_map]
  rfl

/-- eq at a point's factors. -/
def eqFactor (z : List F) (t : ℕ) (b : Bool) : Wide F :=
  if b then Wide.ofE (z.getD t 0) else 1 + Wide.ofE (z.getD t 0)

theorem eqList_prodF (z : List F) : (fun x => Wide.ofE (eqList z x)) = prodF (eqFactor z) z.length := by
  funext x
  rw [eqList, eqAt_prod]
  have h : ∀ j : Fin z.length, ofERing (if x.testBit j then z.get j else 1 + z.get j) = eqFactor z j (x.testBit j) := by
    intro j
    have : z.getD j 0 = z.get j := by simp [List.getD_eq_getElem?_getD]
    simp only [eqFactor, this]
    split_ifs
    · rfl
    · exact ofE_add 1 _
  show ofERing _ = _
  rw [map_prod]
  simp_rw [h]
  exact Fin.prod_univ_eq_prod_range (fun j => eqFactor z j (x.testBit j)) _

/-- A query's factors: Ŵ_i at bit i. -/
def whFactor (wh : List F) (i : ℕ) (b : Bool) : Wide F := if b then Wide.ofE (wh.getD i 0) else 1

theorem xhat_prodF (sv : List F) (N p : ℕ) :
    (fun c => Wide.ofE (xhat ω sv N p c)) = prodF (whFactor (whats ω sv p N)) N := by
  funext c
  rw [xhat, xhatFrom, foldl_range_if, ofE_prod, prodF]
  refine prod_congr rfl fun i _ => ?_
  simp only [whFactor]
  split_ifs <;> rfl

omit [CharP F 2] [Extension F] in
theorem whatsGo_congr (sv₁ sv₂ : List F) : ∀ (fuel i : ℕ) (s : F) (out : List F),
    (∀ k, i ≤ k → k < i + fuel → sv₁.getD k 0 = sv₂.getD k 0) → whatsGo sv₁ fuel i s out = whatsGo sv₂ fuel i s out
  | 0, _, _, _, _ => rfl
  | fuel + 1, i, s, out, h => by
    simp only [whatsGo, h i le_rfl (by omega)]
    exact whatsGo_congr sv₁ sv₂ fuel (i + 1) _ _ fun k hk hk' => h k (by omega) (by omega)

omit [CharP F 2] [Extension F] in
theorem svTable_length (k : ℕ) : (svTable ω k).length = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [svTable, ih]

omit [CharP F 2] [Extension F] in
/-- The normalisers are prefix-stable. -/
theorem svTable_getD (a : ℕ) : ∀ (d i : ℕ), i < a → (svTable ω (a + d)).getD i 0 = (svTable ω a).getD i 0
  | 0, _, _ => rfl
  | d + 1, i, hi => by
    rw [← svTable_getD a d i hi, show a + (d + 1) = a + d + 1 by omega, svTable]
    have : i < (svTable ω (a + d)).length := by rw [svTable_length]; omega
    simp [List.getD_eq_getElem?_getD, List.getElem?_append_left this]

omit [CharP F 2] [Extension F] in
theorem whats_svTable (p N a b : ℕ) (ha : N ≤ a) (hb : a ≤ b) :
    whats ω (svTable ω a) p N = whats ω (svTable ω b) p N := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hb
  exact whatsGo_congr _ _ _ _ _ _ fun k _ hk => (svTable_getD ω a d k (by omega)).symm

/-! ## The folds of a sample's and of a query's weight -/

theorem bit_if {R : Type} (y j : ℕ) (a b : R) :
    (if (y >>> j) % 2 = 1 then a else b) = if y.testBit j then a else b := by
  simp only [shift_bit]

/-- **A sample's weight folded**: each coin with its coordinate, the rest eq at y. -/
theorem foldList_eqSample (fixed : List (Wide F)) (z : List F) (ext : ℕ) (hz : z.length = fixed.length + ext) (y : ℕ) :
    foldList fixed (fun i => Wide.ofE (eqList z i)) y =
      (∏ t ∈ range fixed.length, (1 + Wide.ofE (z.getD t 0) + fixed.getD t 0)) *
        Wide.ofE (∏ j ∈ range ext, if y.testBit j then z.getD (fixed.length + j) 0 else 1 + z.getD (fixed.length + j) 0) := by
  rw [eqList_prodF, foldList_prodF _ _ _ (by omega)]
  simp only [prodF, hz, Nat.add_sub_cancel_left, ofE_prod]
  congr 1
  · refine prod_congr rfl fun t _ => ?_
    simp only [foldFactor, eqFactor, ↓reduceIte, Bool.false_eq_true]
    linear_combination fixed.getD t 0 * Wide.ofE (z.getD t 0) * wide_two (F := F)
  · refine prod_congr rfl fun j _ => ?_
    simp only [eqFactor]
    split_ifs
    · rfl
    · exact (ofE_add 1 _).symm

/-- **A query's weight folded**: each coin with its Ŵ, the rest X̂ at y. -/
theorem fold_query (fixed : List (Wide F)) (sv : List F) (cols ext : ℕ) (hc : fixed.length + ext = cols)
    (pos : List ℕ) (alpha : List F) (y : ℕ) :
    foldList fixed (fun c => Wide.ofE ((pos.zipIdx.map fun x => eqList alpha x.2 * xhat ω sv cols x.1 c).sum)) y =
      (pos.zipIdx.map fun x =>
        (∏ i ∈ range fixed.length, (1 + fixed.getD i 0 * Wide.ofE (1 + (whats ω sv x.1 cols).getD i 0))) *
          Wide.ofE (eqList alpha x.2) *
          Wide.ofE (∏ i ∈ range ext, if y.testBit i then (whats ω sv x.1 cols).getD (fixed.length + i) 0 else 1)).sum := by
  simp only [ofE_list_sum, List.map_map, Function.comp_def, ofE_mul]
  rw [foldList_sum]
  simp only
  congr 1
  refine List.map_congr_left fun x _ => ?_
  have h := foldList_smul fixed (Wide.ofE (eqList alpha x.2)) (fun c => Wide.ofE (xhat ω sv cols x.1 c))
  rw [h, xhat_prodF, foldList_prodF _ _ _ (by omega)]
  simp only [prodF, ← hc, Nat.add_sub_cancel_left, ofE_prod]
  rw [mul_comm (Wide.ofE (eqList alpha x.2)), mul_assoc, mul_assoc]
  congr 1
  · refine prod_congr rfl fun t _ => ?_
    simp only [foldFactor, whFactor, ↓reduceIte, Bool.false_eq_true, ofE_add, show Wide.ofE (1 : F) = 1 from rfl]
    ring
  · rw [mul_comm]
    congr 1
    refine prod_congr rfl fun j _ => ?_
    simp only [whFactor]
    split_ifs <;> rfl

/-! ## Each piece is its weight through the levels that remain -/

omit [Field F] [CharP F 2] [Extension F] in
theorem tails_length {α : Type} (L : List (List α)) (h : ∀ l ∈ L, l.length = 4) :
    (L.map List.tail).flatten.length = 3 * L.length := by
  induction L with
  | nil => rfl
  | cons l L ih => simp [h l (by simp), ih fun l hl => h l (by simp [hl])]; ring

theorem basisAt_eq (n : ℕ) (b : ℕ → F) (p : List (Wide F)) (hp : p.length = n) :
    basisAt n b p = foldList p (fun x => Wide.ofE (b x)) 0 := by
  rw [basisAt_sum, foldl_range, foldList_eq, foldLow_eq, hp]
  refine sum_congr rfl fun u _ => ?_
  rw [eqList_getD p hp, smul_ofE, mul_zero, add_zero]

theorem ood_parts (ext : ℕ) (fixed : List (Wide F)) (z : List F) (β : F) (scale : Wide F) (hz : z.length = fixed.length + ext)
    (y : ℕ) :
    (List.range fixed.length).foldl (fun acc t => acc * (1 + Wide.ofE (z.getD t 0) + fixed.getD t 0)) (1 : Wide F) *
        scale * β * (List.range ext).foldl (fun acc j =>
          acc * (if (y >>> j) % 2 = 1 then z.getD (fixed.length + j) 0 else 1 + z.getD (fixed.length + j) 0)) (1 : F) =
      scale * foldList fixed (fun i => Wide.ofE (eqList z i) * β) y := by
  have hw : (fun i => Wide.ofE (eqList z i) * β) = fun i => Wide.ofE β * Wide.ofE (eqList z i) :=
    funext fun i => by rw [smul_ofE, mul_comm]
  rw [hw, foldList_smul]
  simp only
  rw [foldList_eqSample fixed z ext hz, foldl_range_mul, foldl_range_mul, smul_ofE, smul_ofE]
  simp only [bit_if]
  ring

variable (ext : ℕ) (initial : List (Wide F)) (levels : List (List (Wide F))) (hlv : ∀ l ∈ levels, l.length = 4)
include hlv

omit [Field F] [CharP F 2] [Extension F] in
theorem levels_ne : ∀ l ∈ levels, l ≠ [] := fun l hl h => by simpa [h] using hlv l hl

theorem piece_basis (n : ℕ) (b : ℕ → F) (hn : initial.length + 3 * levels.length + ext = n) (y : ℕ) (hy : y < 2 ^ ext) :
    basisAt n b ((levels.foldl (fun acc (l : List (Wide F)) => acc ++ l.tail) initial) ++ ((List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0)) * resProdFrom levels 0 =
      pipe (initial :: levels) (fun i => Wide.ofE (b i)) y := by
  rw [pipe_closed _ (levels_ne levels hlv), resProdFrom_eq, List.drop_zero, mul_comm, foldl_tails,
    basisAt_eq _ _ _ (by simp [tails_length levels hlv]; omega), foldList_append, foldList_bits _ _ _ hy]

theorem piece_ood_none (z : List F) (β : F) (hz : z.length = initial.length + 3 * levels.length + ext) (y : ℕ) :
    resOod ext initial levels y ⟨z, β, none⟩ = pipe (initial :: levels) (fun i => Wide.ofE (eqList z i) * β) y := by
  have hl : ((levels.foldl (fun acc (l : List (Wide F)) => acc ++ l.tail) initial)).length = initial.length + 3 * levels.length := by
    rw [foldl_tails, List.length_append, tails_length levels hlv]
  rw [resOod]
  simp only
  rw [ood_parts ext _ z β _ (by omega), pipe_closed _ (levels_ne levels hlv), resProdFrom_eq, List.drop_zero,
    foldl_tails]

theorem piece_ood_some (z : List F) (β : F) (s : ℕ) (hs : s < levels.length)
    (hz : z.length = 4 + 3 * (levels.length - s - 1) + ext) (y : ℕ) :
    resOod ext initial levels y ⟨z, β, some s⟩ = pipe (levels.drop s) (fun i => Wide.ofE (eqList z i) * β) y := by
  have hd := List.drop_eq_getElem_cons hs
  have h4 := hlv _ (List.getElem_mem hs)
  have hl : (levels[s] ++ ((levels.drop (s + 1)).map List.tail).flatten).length = 4 + 3 * (levels.length - s - 1) := by
    rw [List.length_append, h4, tails_length _ fun l hl => hlv l (List.mem_of_mem_drop hl), List.length_drop]; omega
  rw [resOod]
  simp only
  rw [hd, foldl_cat _ (by intro h; simp [h] at h4), ood_parts ext _ z β _ (by omega),
    pipe_closed _ fun l hl => levels_ne levels hlv l (List.mem_of_mem_drop hl), resProdFrom_eq]

omit hlv in
theorem consistency_eq (lv : Level) (pos : List ℕ) (alpha : List F) (β : F) :
    (fun i => consistency ω lv pos alpha i * β) = fun i => Wide.ofE β * splitW (fun c => Wide.ofE
      ((pos.zipIdx.map fun x => eqList alpha x.2 * xhat ω (svTable ω (lv.cols + 1)) lv.cols x.1 c).sum)) i := by
  funext i
  simp only [consistency, splitW, foldl_sum, zero_add]
  split_ifs <;> rw [smul_ofE] <;> ring

omit hlv in
theorem query_add (n : ℕ) (fixed : List (Wide F)) (cols : ℕ) (hn : cols ≤ n)
    (pos : List ℕ) (alpha : List F) (y : ℕ) :
    pos.zipIdx.foldl (fun acc (p, j) =>
      let wh := whats ω (svTable ω (n + 1)) p cols
      let pj := (List.range fixed.length).foldl (fun acc i =>
        acc * (1 + fixed.getD i 0 * Wide.ofE (1 + wh.getD i 0))) (1 : Wide F)
      let tj := (List.range ext).foldl (fun acc i =>
        if (y >>> i) % 2 = 1 then acc * wh.getD (fixed.length + i) 0 else acc) (1 : F)
      acc + pj * eqList alpha j * tj) (0 : Wide F) =
    (pos.zipIdx.map fun x =>
        (∏ i ∈ range fixed.length, (1 + fixed.getD i 0 * Wide.ofE (1 + (whats ω (svTable ω (cols + 1)) x.1 cols).getD i 0))) *
          Wide.ofE (eqList alpha x.2) *
          Wide.ofE (∏ i ∈ range ext, if y.testBit i then
            (whats ω (svTable ω (cols + 1)) x.1 cols).getD (fixed.length + i) 0 else 1)).sum := by
  have hw : ∀ p, whats ω (svTable ω (n + 1)) p cols = whats ω (svTable ω (cols + 1)) p cols :=
    fun p => (whats_svTable ω p cols (cols + 1) (n + 1) (by omega) (by omega)).symm
  rw [foldl_sum, zero_add]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  simp only [hw, foldl_range_mul, foldl_range_if, bit_if, smul_ofE]

/-- **A level's queries**: their term is their consistency weight through the levels from theirs. -/
theorem piece_query (n : ℕ) (lv : Level) (pos : List ℕ) (alpha : List F) (β : F) (l : ℕ) (hl : l < levels.length)
    (hcols : 3 * (levels.length - l) + ext = lv.cols) (hn : lv.cols ≤ n) (y : ℕ) :
    resQuery ω n ext levels y ⟨lv.cols, pos, alpha, β, l⟩ =
      pipe (levels.drop l) (fun i => consistency ω lv pos alpha i * β) y := by
  have hd := List.drop_eq_getElem_cons hl
  have h4 := hlv _ (List.getElem_mem hl)
  obtain ⟨h, t, ht⟩ := List.exists_cons_of_ne_nil (levels_ne levels hlv _ (List.getElem_mem hl))
  have hrest : ∀ l' ∈ levels.drop (l + 1), l'.length = 4 := fun l' hl' => hlv l' (List.mem_of_mem_drop hl')
  have hfix : (t ++ ((levels.drop (l + 1)).map List.tail).flatten).length = 3 * (levels.length - l) := by
    rw [List.length_append, tails_length _ hrest, List.length_drop]
    rw [ht] at h4; simp at h4; omega
  rw [consistency_eq, pipe_smul, resQuery]
  simp only
  rw [hd, ht, pipe_closed _ fun l' hl' => levels_ne _ hrest l' hl', List.cons_append, foldList, halve_splitW,
    foldList_smul, foldl_tails, List.nil_append, List.map_cons, List.tail_cons, List.flatten_cons,
    query_add ω ext n _ lv.cols hn]
  beta_reduce
  rw [fold_query ω _ _ lv.cols ext (by omega), resProdFrom_eq, hd, ht]
  simp only [List.map_cons, List.headD_cons, List.prod_cons, smul_ofE]
  ring

omit hlv in
/-- **The last level's queries**: their term is their consistency weight on the last word. -/
theorem piece_last (n : ℕ) (lv : Level) (pos : List ℕ) (alpha : List F) (β : F) (hcols : lv.cols = ext)
    (hn : lv.cols ≤ n) (y : ℕ) :
    resQuery ω n ext levels y ⟨lv.cols, pos, alpha, β, levels.length⟩ = consistency ω lv pos alpha (2 * y) * β := by
  have h := congrFun (consistency_eq ω lv pos alpha β) (2 * y)
  rw [h, resQuery]
  simp only
  rw [List.drop_length, List.foldl_nil, query_add ω ext n [] lv.cols hn, resProdFrom_eq, List.drop_length]
  have hf := fold_query ω [] (svTable ω (lv.cols + 1)) lv.cols ext (by simp [hcols]) pos alpha y
  simp only [foldList] at hf
  rw [← hf]
  simp only [splitW, show 2 * y % 2 = 0 by omega, show 2 * y / 2 = y by omega, ↓reduceIte, List.map_nil, List.prod_nil,
    mul_one, smul_ofE]
  ring

end Constructions.FlockTyped
