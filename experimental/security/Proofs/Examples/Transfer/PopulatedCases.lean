import security.Proofs.Examples.Transfer.OuterExample
import security.Proofs.Examples.Transfer.SaltedExample

/-! Non-vacuity. No enumeration of the ideal hash tables is needed. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical

namespace Example

theorem populated :
    ∃ (xs : List InputData) (zs us : List Challenge),
      Uniform xs ∧ Uniform zs ∧ Uniform us ∧ 0 < (pairs xs (pairs zs us)).length := by
  obtain ⟨xs,ux⟩ := exists_uniform InputData
  obtain ⟨us,uu⟩ := exists_uniform Challenge
  let x : InputData := (fun _ => false,fun _ _ => false)
  let u : Challenge := fun _ _ => false
  exact ⟨xs,us,us,ux,uu,uu,List.length_pos_of_mem (pairs_mem.mpr
    ⟨ux.full x,pairs_mem.mpr ⟨uu.full u,uu.full u⟩⟩)⟩

theorem honest_accepts :
    ∃ C : CircuitDescription BitOp, C.computedGates.length ≤ cap ∧
    ∃ (feed : C.Gate → Outer.Input rows side dataBits) (pin : Queries → C.Gate),
      ∀ (w : InputData) (d u : Challenge),
        verified (trace C feed Outer.X w ∘ pin) (Outer.T w) d u d := by
  obtain ⟨C,size,f,p,ok⟩ := honest_fits
  refine ⟨C,size,f,p,?_⟩
  intro w d u j
  have e : trace C f Outer.X w ∘ p = Outer.T w := ok w trivial
  simp only [e,ite_true]

end Example

namespace SaltedExample

theorem populated :
    ∃ (xs : List (Bits n)) (rs : List Tape') (hs : List Hash),
      Uniform xs ∧ Uniform rs ∧ Uniform hs ∧ 0 < (pairs (pairs xs rs) hs).length := by
  obtain ⟨xs,ux⟩ := exists_uniform (Bits n)
  obtain ⟨rs,ur⟩ := exists_uniform Tape'
  obtain ⟨hs,uh⟩ := exists_uniform Hash
  exact ⟨xs,rs,hs,ux,ur,uh,List.length_pos_of_mem (pairs_mem.mpr
    ⟨pairs_mem.mpr ⟨ux.full (fun _ => false),ur.full (fun _ _ => false)⟩,uh.full (fun _ _ => false)⟩)⟩

theorem honest_accepts (row : Row tiles n) :
    ∃ C : CircuitDescription BitOp, C.computedGates.length ≤ cap ∧
    ∃ P : Prover C tiles columns n, ∀ (w : Salted.Draw tiles columns n) (H : Hash),
      H (P.answer w.1 w.2) = H (Salted.T row w) := by
  obtain ⟨C,P,size,ok⟩ := honest tiles columns n row
  exact ⟨C,Nat.le_trans size (by decide),P,fun w H => congrArg H (ok w.1 w.2)⟩

end SaltedExample
end Verity.Transfer
