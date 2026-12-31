module

public import Proofs.Constructions.FlockTyped.ZerocheckLaw
public import constructions.FlockTyped.Masked

/-! Behind the pads, at a field of characteristic 2: the updates are affine in the claim and the message, so the
claim a round leaves, evaluated at the true pads, is the round's on the messages in the clear, and so is the lincheck's
check. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] {k n : ℕ}

/-! ## A form's value -/

theorem eval_sum (a : Affine F k) (h : Fin k → F) : a.eval h = a.const + ∑ j, a.coeff j * h j := by
  rw [Affine.eval, foldr_finRange]

theorem eval_zero (h : Fin k → F) : (0 : Affine F k).eval h = 0 := by
  rw [eval_sum]
  change (0 : F) + ∑ j : Fin k, (0 : F) * h j = 0
  simp

theorem eval_add (a b : Affine F k) (h : Fin k → F) : (a + b).eval h = a.eval h + b.eval h := by
  simp only [eval_sum]
  change a.const + b.const + ∑ j, (a.coeff j + b.coeff j) * h j = _
  simp only [add_mul, Finset.sum_add_distrib]
  ring

theorem eval_hadd (a : Affine F k) (e : F) (h : Fin k → F) : (a + e).eval h = a.eval h + e := by
  simp only [eval_sum]
  change a.const + e + ∑ j, a.coeff j * h j = _
  ring

theorem eval_mul (a : Affine F k) (e : F) (h : Fin k → F) : (a * e).eval h = a.eval h * e := by
  simp only [eval_sum]
  change a.const * e + ∑ j, a.coeff j * e * h j = _
  rw [add_mul, Finset.sum_mul]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

theorem eval_received (y : F) (j : Fin k) (h : Fin k → F) : (Affine.received y j).eval h = y + h j := by
  simp [eval_sum, Affine.received]

/-- A fold evaluated at the pads is the fold of the evaluated steps. -/
theorem eval_foldl (h : Fin k → F) (f : Affine F k → Fin n → Affine F k) (g : F → Fin n → F)
    (step : ∀ c i, (f c i).eval h = g (c.eval h) i) (c : Affine F k) :
    (Fin.foldl n f c).eval h = Fin.foldl n g (c.eval h) := by
  rw [Fin.foldl_eq_finRange_foldl, Fin.foldl_eq_finRange_foldl]
  exact (List.foldl_hom (Affine.eval · h) fun c i => (step c i).symm).symm

/-! ## The lincheck's check behind the pads -/

theorem eval_update (c : Affine F k) (q : Affine F k × Affine F k) (r : F) (h : Fin k → F) :
    (update c q r).eval h = update (c.eval h) (q.1.eval h, q.2.eval h) r := by
  simp only [update, eval_add, eval_mul]

theorem eval_zerocheckRound (x : F) (c : Affine F k) (g : Affine F k × Affine F k) (r : F) (h : Fin k → F) :
    (zerocheckRound x c g r).eval h = zerocheckRound x (c.eval h) (g.1.eval h, g.2.eval h) r := by
  simp only [zerocheckRound, eval_add, eval_mul]

theorem eval_dot (u : Fin 64 → Affine F k) (v : ℕ → F) (h : Fin k → F) :
    (dot u v).eval h = dot (fun s => (u s).eval h) v := by
  unfold dot
  induction List.finRange 64 with
  | nil => exact eval_zero h
  | cons s l ih => rw [List.foldr_cons, List.foldr_cons, eval_add, eval_mul, ih]

theorem eval_rounds (q : Fin n → Affine F k × Affine F k) (r : Fin n → F) (c : Affine F k) (h : Fin k → F) :
    (lincheckRounds r c q).eval h = lincheckRounds r (c.eval h) fun i => ((q i).1.eval h, (q i).2.eval h) :=
  eval_foldl h _ (fun c i => update c ((q i).1.eval h, (q i).2.eval h) (r i)) (fun c i => eval_update c (q i) (r i) h) c

/-- **The lincheck's check behind the pads.** Run on the forms in the pads, its claim and its equation, at the pads,
    are those of the same check run on the numbers they stand for. -/
theorem masked_checkLincheck (lagrange : F → Fin 64 → F) (S : Constraints) (ev : Evaluations F (Affine F k) S)
    (m : LincheckResponse (Affine F k) S) (c : LincheckCoins F S) (h : Fin k → F) :
    let r := checkLincheck lagrange S ev m c
    let r' := checkLincheck lagrange S ⟨ev.z, ev.ρ, ev.outer, ev.a.eval h, ev.b.eval h, ev.c.eval h⟩
      ⟨fun i => ((m.rounds i).1.eval h, (m.rounds i).2.eval h), fun s => (m.row s).eval h⟩ c
    r.1.value.eval h = r'.1.value ∧ r.1.skip = r'.1.skip ∧ r.1.point = r'.1.point ∧
      r.2.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2 := by
  refine ⟨eval_dot _ _ h, rfl, rfl, ?_⟩
  simp only [checkLincheck, List.map_cons, List.map_nil, eval_dot, eval_rounds, eval_hadd, eval_add, eval_mul]

end Constructions.FlockTyped
