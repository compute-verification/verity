module

public import Proofs.Constructions.FlockTyped.PadsLaw
public import Proofs.Constructions.FlockTyped.OpeningAsk
public import constructions.FlockTyped.Inner

/-! The inner argument's law, at a field of characteristic 2: on closed pads, rows that hold and β not zero, the inner
check accepts the inner argument's honest output. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- What a part of a form that respects + and scaling is on the batched row. -/
theorem batchRows_part {F : Type} [Field F] {k : ℕ} (part : Affine F k → F)
    (add : ∀ a b, part (a + b) = part a + part b) (mul : ∀ a (g : F), part (a * g) = part a * g) :
    ∀ (rows : List (Equation (Affine F k))) (γ : List F) (acc : Affine F k), γ.length = rows.length →
    part ((rows.zip γ).foldl (fun acc (e, g) => acc + (e.1 + e.2) * g) acc) =
      part acc + ∑ i : Fin rows.length, part (rows[i].1 + rows[i].2) * γ.getD i 0
  | [], _, _, _ => by simp
  | e :: rows, g :: γ, acc, h => by
    rw [List.zip_cons_cons, List.foldl_cons, batchRows_part part add mul rows γ _ (by simpa using h), add, mul,
      add_assoc]
    exact congrArg _ (Fin.sum_univ_succ fun i : Fin (rows.length + 1) =>
      part ((e :: rows)[i].1 + (e :: rows)[i].2) * (g :: γ).getD i 0).symm

variable {F : Type} [Field F] [CharP F 2] {k : ℕ}

omit [Field F] [CharP F 2] in
theorem withPadding_get {F : Type} (v : Fin k → F) (pad : Fin innerPadding → F) (i : Fin k) :
    (withPadding v pad)[(i : ℕ)]? = some (v i) := by
  simp [withPadding, List.getElem?_append_left (show (i : ℕ) < (List.ofFn v).length by simp)]

omit [CharP F 2] in
/-- Y's entry at a pad: the pad plus β times the mask's. -/
theorem combined_getD (β : F) (p : Pads F k) (i : Fin k) :
    (List.zipWith (fun u v => u + β * v) (withPadding p.h p.hPad) (withPadding p.μ p.μPad)).getD i 0 =
      p.h i + β * p.μ i := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_zipWith, withPadding_get, withPadding_get]
  rfl

omit [Field F] [CharP F 2] in
theorem withPadding_length {F : Type} (v : Fin k → F) (pad : Fin innerPadding → F) :
    (withPadding v pad).length = k + innerPadding := by
  simp [withPadding]

omit [CharP F 2] in
/-- The code is linear: code(u + β·v) = code(u) + β·code(v). -/
theorem codeAt_zipWith (β x : F) : ∀ (u v : List F), u.length = v.length →
    codeAt (List.zipWith (fun a b => a + β * b) u v) x = codeAt u x + β * codeAt v x
  | [], [], _ => by simp [codeAt]
  | a :: u, b :: v, e => by
    have ih := codeAt_zipWith β x u v (by simpa using e)
    simp only [codeAt, List.zipWith_cons_cons, List.foldr_cons] at ih ⊢
    rw [ih]; ring

omit [CharP F 2] in
theorem eval_pad {S : Constraints} (s : Slot S) (h : Fin (padCount S) → F) : (s.pad : Affine F (padCount S)).eval h =
    h s.index := by
  simp [Slot.pad, eval_received]

omit [CharP F 2] in
theorem eval_clear (y : F) (h : Fin k → F) : (Affine.clear y : Affine F k).eval h = y := by
  simp [eval_sum, Affine.clear]

/-- A batch of rows that all hold is zero at the pads. -/
theorem batchRows_zero (h : Fin k → F) : ∀ (rows : List (Equation (Affine F k))) (γ : List F) (acc : Affine F k),
    (∀ e ∈ rows, e.1.eval h = e.2.eval h) →
    ((rows.zip γ).foldl (fun acc (e, g) => acc + (e.1 + e.2) * g) acc).eval h = acc.eval h
  | [], _, _, _ => by simp
  | _ :: _, [], _, _ => by simp
  | e :: rows, g :: γ, acc, hold => by
    rw [List.zip_cons_cons, List.foldl_cons, batchRows_zero h rows γ _ fun e m => hold e (by simp [m]),
      eval_add, eval_mul, eval_add, hold e (by simp), CharTwo.add_self_eq_zero, zero_mul, add_zero]

/-- Exact condition on the three equations, including the zero challenge. -/
theorem sacrifice_iff {S : Constraints} (h : Fin (padCount S) → F) (ε ρ σ : F) :
    (∀ e ∈ tripleRows (S := S) ε ρ σ, e.1.eval h = e.2.eval h) ↔
      h (Slot.a : Slot S).index * ε + h (Slot.x : Slot S).index = ρ ∧
      h (Slot.b : Slot S).index + h (Slot.y : Slot S).index = σ ∧
      (h (Slot.product : Slot S).index - h (Slot.a : Slot S).index * h (Slot.b : Slot S).index) * ε +
        (h (Slot.w : Slot S).index - h (Slot.x : Slot S).index * h (Slot.y : Slot S).index) = 0 := by
  simp only [tripleRows, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq,
    eval_add, eval_mul, eval_pad, eval_clear]
  refine and_congr_right fun r => and_congr_right fun s => ?_
  subst ρ σ
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  rw [← sub_eq_zero]
  apply iff_of_eq; congr 1
  linear_combination (h (Slot.x : Slot S).index * h (Slot.y : Slot S).index) * two

/-- **The triple's rows hold** at pads with h_ab = h_a·h_b and w = x·y, at the honest openings ρ, σ. -/
theorem triple_holds {S : Constraints} (h : Fin (padCount S) → F) (ε : F)
    (hab : h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index)
    (hw : h (Slot.w : Slot S).index = h (Slot.x : Slot S).index * h (Slot.y : Slot S).index) :
    ∀ e ∈ tripleRows (S := S) ε (ε * h (Slot.a : Slot S).index + h (Slot.x : Slot S).index)
      (h (Slot.b : Slot S).index + h (Slot.y : Slot S).index), e.1.eval h = e.2.eval h := by
  rw [sacrifice_iff]
  simp [hab, hw, mul_comm]

/-- For a response consistent with the two pad vectors, the dot product
check is exactly an affine equation in β. Only the first k entries matter. -/
theorem padDot_iff (l : Affine F k) (h μ : Fin k → F) (β τ : F) (y : List F)
    (consistent : ∀ i : Fin k, y.getD i 0 = h i + β * μ i) :
    padDot l.coeff y = l.const + β * τ ↔
      (padDot l.coeff (List.ofFn μ) - τ) * β + l.eval h = 0 := by
  simp only [padDot, foldr_finRange, consistent, eval_sum]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, Fin.is_lt, dite_true, Option.getD_some, Fin.eta]
  simp_rw [mul_add, mul_left_comm _ β, Finset.sum_add_distrib, ← Finset.mul_sum]
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  rw [← sub_eq_zero]
  apply iff_of_eq; congr 1
  linear_combination -l.const * two

section law
variable [DecidableEq F] {S : Constraints} {Digest : Type} [DecidableEq Digest] [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word)
  (point : ℕ → F) (low : F → ℕ)

omit [CharP F 2] [DecidableEq F] [DecidableEq Digest] in
/-- **A column's leaf and its path climb to the pads' root.** -/
theorem padsRoot_climb (p : Pads F k) {j : ℕ} (lt : j < 2 ^ innerDepth k) :
    climb node (columnLeaf leaf unpack point p j) j (siblings (padsLayers node leaf unpack point p) (innerDepth k) j) =
      padsRoot node leaf unpack point p := by
  have hb : ((List.range (2 ^ innerDepth k)).map (columnLeaf leaf unpack point p)).length = 2 ^ innerDepth k := by simp
  have up := Common.Merkle.climb_siblings node le_rfl hb lt
  have leafAt : ((List.range (2 ^ innerDepth k)).map (columnLeaf leaf unpack point p)).getD j default =
      columnLeaf leaf unpack point p j := by simp [List.getD_eq_getElem?_getD, lt]
  rw [leafAt, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt lt] at up
  rw [padsRoot, padsLayers, List.getD_eq_getElem?_getD, up, Option.getD_some]

/-- **The inner argument's law.** On closed pads whose salts have `saltBits` bits, rows that all hold at the pads, and
    coins of the deployed counts with β not zero, the inner argument answers, and the inner check accepts its answer
    against the pads' root: every equation holds and the bit is true. -/
theorem inner_correct (g : Fin (padCount S) → F) (p : Pads F (padCount S)) (closed : p.h = closePads S g) (c : F)
    (rows : List (Equation (Affine F (padCount S)))) (hold : ∀ e ∈ rows, e.1.eval p.h = e.2.eval p.h)
    (coins : InnerCoins F) (batch : coins.batch.length = rows.length + 3)
    (columns : coins.columns.length = innerQueries) (β : coins.β ≠ 0) (salted : p.Salted saltBits) :
    ∃ o r, innerProof (S := S) node leaf tauLeaf unpack point low p c rows coins = some (o, r) ∧
      Hold (checkInner (S := S) node leaf tauLeaf saltBits unpack point low (padsRoot node leaf unpack point p) rows r
        coins o).1 ∧
      (checkInner (S := S) node leaf tauLeaf saltBits unpack point low (padsRoot node leaf unpack point p) rows r
        coins o).2 = true := by
  obtain ⟨hab, hw⟩ := closePads_closed (S := S) g
  rw [← closed] at hab hw
  set ρ := coins.sacrifice * p.h (Slot.a : Slot S).index + p.h (Slot.x : Slot S).index
  set σ := p.h (Slot.b : Slot S).index + p.h (Slot.y : Slot S).index
  set l := batchRows (rows ++ tripleRows (S := S) coins.sacrifice ρ σ) coins.batch
  have all : ∀ e ∈ rows ++ tripleRows (S := S) coins.sacrifice ρ σ, e.1.eval p.h = e.2.eval p.h := fun e m => by
    rcases List.mem_append.mp m with m | m
    · exact hold e m
    · exact triple_holds p.h coins.sacrifice hab hw e m
  have zero : l.eval p.h = 0 := (batchRows_zero p.h _ _ 0 all).trans (eval_zero p.h)
  have zm : ∀ {β : Type} (f : ℕ → β) (l : List ℕ), l.zip (l.map f) = l.map fun a => (a, f a) := fun f l => by
    simpa using List.zip_map' (f := id) (g := f) (l := l)
  have fails : innerFails p rows coins = false := by
    simp only [innerFails, Bool.not_eq_false', decide_eq_true_eq]
    exact zero
  refine ⟨_, _, by
    unfold innerProof
    rw [fails, Bool.false_or, decide_eq_false β]
    rfl, ?_, ?_⟩
  · unfold checkInner Polynomial.sides
    dsimp only
    intro e he
    rcases List.mem_cons.mp he with rfl | he
    · change padDot l.coeff _ = l.const + coins.β * padDot l.coeff (List.ofFn p.μ)
      rw [padDot_iff l p.h p.μ coins.β _ _ (combined_getD coins.β p), zero, sub_self, zero_mul, add_zero]
    · rw [zm, List.map_map] at he
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp he
      exact codeAt_zipWith _ _ _ _ (by rw [withPadding_length, withPadding_length])
  · unfold checkInner
    dsimp only
    have len : ∀ {β : Type} (f : ℕ → β), ((columnsAt (k := padCount S) low coins.columns).map f).length =
        innerQueries := fun f => by simp [columnsAt, columns]
    rw [List.zip_map', List.zip_map', zm]
    simp only [len, List.length_append, batch, List.length_zipWith, withPadding_length, Nat.min_self, columns,
      beq_self_eq_true, β, salted.1, decide_false, Bool.not_false, Bool.and_true, Bool.true_and, List.all_map,
      List.all_eq_true, tripleRows, List.length_cons, List.length_nil]
    intro j hj
    obtain ⟨w, _, rfl⟩ := List.mem_map.mp hj
    have lt : low w % 2 ^ innerDepth (padCount S) < 2 ^ innerDepth (padCount S) := Nat.mod_lt _ (Nat.two_pow_pos _)
    have up := padsRoot_climb node leaf unpack point p lt
    have long : (siblings (padsLayers node leaf unpack point p) (innerDepth (padCount S))
        (low w % 2 ^ innerDepth (padCount S))).length = innerDepth (padCount S) := by simp [siblings]
    have top : (low w % 2 ^ innerDepth (padCount S)) >>> innerDepth (padCount S) = 0 := by
      rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt lt]
    simp only [Function.comp_apply, opens, List.length_cons, List.length_nil, salted.2 _ lt, long, Nat.sub_zero,
      beq_self_eq_true, Bool.true_and, top, List.getElem?_cons_zero, decide_eq_true_eq]
    exact up

end law

end Constructions.FlockTyped
