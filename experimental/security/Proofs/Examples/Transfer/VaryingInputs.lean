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

theorem of_varying {q : Nat} (read : Fin q → C.Gate) (x : Bits n) (coins : Z → V → Bool)
    (many : L ≤ (varying C feed (fun z => X (x,coins z))).length)
    (pos : 0 < (pairs xs rs).length)
    (room : C.computedGates.length ≤ L+s)
    (lc : L+s ≤ b.cLoc) (lk : min (2*s) (s+q) ≤ b.kLoc)
    (gc : L+s ≤ b.cTot) (gk : min (2*s) (s+q) ≤ b.kTot) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw b (fun _ => True)
      (fun w => trace C feed X w ∘ read) := by
  refine ⟨_,rs,fun r x => (x,r),?_,?_,?_⟩
  · rwa [pairs_length,Nat.mul_comm,← pairs_length]
  · intro E
    rw [swap rs xs _]
    simp [Nat.mul_comm]
  intro r
  have slack := Nat.le_trans room (Nat.add_le_add_right many s)
  by_cases narrow : s+q ≤ 2*s
  · rw [Nat.min_eq_right narrow] at lk gk
    obtain ⟨inputs,len,stable⟩ := varying.selected (C := C) (layout := feed)
      (raw x) coins slack read (List.finRange q) List.mem_finRange
    rw [List.length_finRange] at len
    refine ⟨fun _ => rfl,_,cone_replay (X := raw) (C := C) Sum.inr (fun _ _ => rfl)
      feed read inputs r (stable r) (Nat.le_trans room lc) (Nat.le_trans room gc)
      (Nat.le_trans len lk) (Nat.le_trans len gk),fun _ _ => rfl⟩
  rw [Nat.min_eq_left (Nat.le_of_not_ge narrow)] at lk gk
  let layout : Ports V n → Fin n ⊕ Bool := Sum.elim id (fun v => .inr (r v))
  have split (p : Ports V n) : (∀ z w, X (x,coins z) p = X (x,coins w) p) ∨
      (∀ a d, raw a (layout p) = raw d (layout p)) := by
    cases p
    · exact .inl (fun _ _ => rfl)
    exact .inr (fun _ _ => rfl)
  have low := varying.whole (C := C) (feed := feed) raw layout split
    slack room lc lk gk
  refine ⟨fun _ => rfl,_,⟨_,_,gc,Nat.le_refl _,low.select read⟩,?_⟩
  intro a _
  have eq : raw a ∘ layout = X (a,r) := by funext p; cases p <;> rfl
  exact congrArg (· ∘ read) (congrArg (C.evaluate BitOp.eval) (congrArg (· ∘ feed) eq))

end Verity.Transfer.EdgeProducts
