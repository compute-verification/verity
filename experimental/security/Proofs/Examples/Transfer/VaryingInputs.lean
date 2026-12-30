module

public import security.Proofs.Transfer.Varying
public import security.Proofs.Examples.Transfer.EdgeProducts

/-! Exchange which input varies. A gate that needs two varying parents
    with x held fixed cannot read x directly with the coins held fixed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity Classical
open FullHash (raw)
variable {V Z : Type} {n L s : Nat} {C : CircuitDescription BitOp}
  {feed : C.Gate → Ports V n} {xs : List (Bits n)} {rs : List (V → Bool)} {b : Cost}

theorem of_varying (x : Bits n) (coins : Z → V → Bool)
    (many : L ≤ (varying C feed (fun z => X (x,coins z))).length)
    (pos : 0 < (pairs xs rs).length)
    (room : C.computedGates.length ≤ L+s)
    (lc : L+s ≤ b.cLoc) (lk : 2*s ≤ b.kLoc)
    (gc : L+s ≤ b.cTot) (gk : 2*s ≤ b.kTot) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw b (fun _ => True)
      (trace C feed X) := by
  refine ⟨_,rs,fun r x => (x,r),?_,?_,?_⟩
  · rwa [pairs_length,Nat.mul_comm,← pairs_length]
  · intro E
    rw [swap rs xs _]
    simp [Nat.mul_comm]
  intro r
  let layout : Ports V n → Fin n ⊕ Bool := Sum.elim id (fun v => .inr (r v))
  have split (p : Ports V n) : (∀ z w, X (x,coins z) p = X (x,coins w) p) ∨
      (∀ a d, raw a (layout p) = raw d (layout p)) := by
    cases p
    · exact .inl (fun _ _ => rfl)
    exact .inr (fun _ _ => rfl)
  have low := varying.whole (C := C) (feed := feed) raw layout split
    (Nat.le_trans room (Nat.add_le_add_right many s)) room lc lk gk
  refine ⟨fun _ => rfl,_,⟨_,_,gc,Nat.le_refl _,low⟩,?_⟩
  intro a _
  have eq : raw a ∘ layout = X (a,r) := by funext p; cases p <;> rfl
  exact congrArg (C.evaluate BitOp.eval) (congrArg (· ∘ feed) eq)

end Verity.Transfer.EdgeProducts
