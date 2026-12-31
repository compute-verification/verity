module

public import Proofs.Constructions.FlockTyped.MaskedFrontLaw

/-! Recover the plain front from arbitrary masked messages at fixed pads.
The repeated opening of c is unrestricted. Its two rows force agreement. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {Digest F : Type} [Field F] [CharP F 2] {S : Constraints}

theorem cover_cover (h : Fin (padCount S) → F) (m : MaskedMessages Digest F F S) :
    cover h (cover h m) = m := by
  unfold cover
  rw [MaskedMessages.over_over]
  convert MaskedMessages.over_id m using 2
  funext t x
  simp only [Function.comp_apply, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  rfl

private theorem hold_of_three {A B : Type} (v : A → B) (es : List (Equation A)) (d : Equation A)
    (first : v (es.getD 0 d).1 = v (es.getD 0 d).2)
    (second : v (es.getD 1 d).1 = v (es.getD 1 d).2)
    (third : v (es.getD 2 d).1 = v (es.getD 2 d).2)
    (rest : Hold ((es.map fun e => (v e.1, v e.2)).drop 3)) :
    Hold (es.map fun e => (v e.1, v e.2)) := by
  match es with
  | [] | [_] | [_, _] | _ :: _ :: _ :: _ =>
    simp only [Hold, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq] at *
    all_goals first | exact ⟨first, second, third, rest⟩ | exact ⟨first, second⟩ | exact first | simp

/-- The five masked rows and the clear link equations suffice for all
plain front checks whenever the product pad is correct. -/
theorem maskedFront_sound (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S) (h : Fin (padCount S) → F)
    (m : MaskedMessages Digest F F S) (c' : F) (c : RepetitionCoins F S)
    (closed : h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index) :
    let u := cover h m
    let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) u.zerocheck u.lincheck u.ringSwitch c
    let front := maskedFront lagrange skip pinned packing S links m c' c
    Hold front.2.1 → (∀ e ∈ front.2.2, e.1.eval h = e.2.eval h) →
      front.1.total.eval h = f.1.total ∧ front.1.basis = f.1.basis ∧ f.2.2.Holds ∧ Hold f.2.1 := by
  intro u f front clear rows
  have read_eq := read_checkFront lagrange skip pinned packing links h u c
  rw [show cover h u = m from cover_cover h m] at read_eq
  obtain ⟨total, basis, equations, claim, a, b⟩ := read_eq
  have tail : front.2.1 = f.2.1.drop 3 := by
    simp only [front, maskedFront_eq]
    exact (congrArg (List.drop 3) (checkFront_equations lagrange skip pinned packing S (fun i => (links i).lift)
      u.zerocheck u.lincheck u.ringSwitch c)).symm
  rw [tail] at clear
  set es := (checkFront lagrange skip pinned packing S (fun i => (links i).lift) (read m).zerocheck
    (read m).lincheck (read m).ringSwitch c).2.1 with hes
  simp only [front, maskedFront, ← hes, List.mem_cons, List.not_mem_nil, or_false,
    forall_eq_or_imp, forall_eq] at rows
  obtain ⟨left, product, first, second, right⟩ := rows
  refine ⟨total, basis, ?_, ?_⟩
  · exact claim.symm.trans (((row_holds _ _ _ _ _ _ h closed).mp product).trans (congrArg₂ (· * ·) a b))
  · have third := ((through_holds (·.eval h) (Affine.received c' (Slot.c : Slot S).index)
      (es.getD 2 (0, 0))).mp ⟨left, right⟩).1
    change _ = f.2.1 at equations
    rw [← equations] at clear ⊢
    exact hold_of_three (·.eval h) es (0, 0) first second third clear

end Constructions.FlockTyped
