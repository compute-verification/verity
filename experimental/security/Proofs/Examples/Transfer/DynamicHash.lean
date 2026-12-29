module

public import security.Proofs.Transfer.Dataflow
public import security.Proofs.Examples.Transfer.OuterExample

/-! The same task and ideal check as the outer-product experiment.
Permit a Core dataflow program to change which operations and wires
run. Failed executions cannot pass, and remain in the denominator. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Example
open Verity Program FullHash Outer
abbrev InPort := Input rows side dataBits

theorem dynamic_hash {Z : Type} {s : Nat} {xs : List InputData}
    (data : Uniform xs) (zs : List Z) {us : List Challenge} (fresh : Uniform us)
    (tags : Z → Challenge) (reply : Z → InputData → Challenge)
    (P : Z → Description) (ports : Z → List InPort)
    (C : Z → InputData → Verity.Transfer.Dataflow.Run) (ok : Z → InputData → Prop)
    (pin : Z → Verity.Transfer.Dataflow.Read Queries)
    (read : Z → Verity.Transfer.Dataflow.Read (Fin groups))
    (query : Z → InputData → Queries → Bool) (y : Z → InputData → Bits groups)
    (ran : ∀ z w, ok z w → (P z).unroll ((ports z).map (X w)) = some (C z w))
    (tests : ∀ z w, ok z w → (C z w).choices.length ≤ s)
    (fits : ∀ z w, ok z w → (C z w).circuit.computedGates.length ≤ cap)
    (checked : ∀ z w, ok z w → Verity.Transfer.Dataflow.observed (pin z) (C z w) (query z w))
    (output : ∀ z w, ok z w → Verity.Transfer.Dataflow.observed (read z) (C z w) (y z w)) :
    Task.Joint (pairs xs (pairs zs us)) Prod.fst
      (fun p => let (w,z,u) := p
                ok z w ∧ verified (query z w) (T w) (tags z) u (reply z w))
      (fun p => y p.2.1 p.1) Q (2^s * 2^128 + 2^64) (2^64 * 2^128) := by
  let accept (w : InputData) (p : Z × Challenge) :=
    ok p.1 w ∧ verified (query p.1 w) (T w) (tags p.1) p.2 (reply p.1 w)
  let E (z : Z) (w : InputData) := ok z w ∧ query z w = T w
  have error : 2^128 * hits (pairs xs (pairs zs us)) (fun p =>
      accept p.1 p.2 ∧ ¬ E p.2.1 p.1) ≤ 1 * (pairs xs (pairs zs us)).length := by
    rw [Nat.one_mul]
    refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ ?_))
      (interactive_error xs T zs fresh tags query reply)
    exact fun _ hit => ⟨hit.1.2,fun eq => hit.2 ⟨hit.1.1,eq⟩⟩
  let bit (i : Bool) : InPort := .inl (.inr i)
  have pos := List.length_pos_of_mem (data.full ((fun _ => false),fun _ _ => false))
  have result := Verity.Transfer.Dataflow.by_unrolling (ws := xs) (hs := pairs zs us) (view := fun _ p => p.1) (accept := accept) (X := X) (T := T) (C := C) (E := E) (y := y)
    (task := id) (G := cap) (α := 1) (b := budget) (s := s) P (fun z w => (ports z).map (X w)) (bit false)
    (fun z => bit false :: bit true :: ports z) pin read (fun _ _ => rfl)
    (fun z w e => ran z w e.1) (fun z w e => tests z w e.1)
    (fun z w e => e.2 ▸ checked z w e.1) (fun z w e => output z w e.1)
    ⟨Prod.fst,fun _ _ => rfl⟩ error
    (fun z w e => fits z w e.1)
    (fun d f r _ size agree large =>
      ((outer_reuse rows side dataBits).transfer (C := d) (feed := f) (b := budget)
        (B := remainder) (hardness_at data threshold) agree large
        (outer_simple pos (Nat.le_refl _) (Nat.le_refl _))
        (Nat.le_trans (Nat.le_of_eq (Nat.add_zero _)) (Nat.le_trans size (by decide)))
        (by decide) (by decide) (by decide) (by decide)).select r)
    (prohibited data)
  simp only [Nat.max_self,Nat.one_mul,Nat.mul_one,accept,id_eq] at result
  exact result

end Verity.Transfer.Example
