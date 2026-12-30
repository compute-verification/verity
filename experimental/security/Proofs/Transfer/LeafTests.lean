module

public import security.Proofs.Transfer.Cone
public import security.Proofs.Transfer.Sensitivity
public import security.Proofs.Transfer.FixedOutputs

/-! Transfer from input sensitivity. Only one output wire per
    evaluation is designated. An independent random subset is checked.
    The private answer may be taken from any q wires chosen as a
    function of the verifier's coins. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical InputComplexity

variable {C : CircuitDescription BitOp} {W I J V Y A H : Type}

namespace Sensitivity
variable {rs : List (Draw I J H)} {xs : List A} {a δ D q : Nat}

def input (test : J → Bool → J → Bool) (z : Draw I J H) (p : I × J) :=
  test (z p.1).1.1 (z p.1).1.2 p.2

def check (test : J → Bool → J → Bool) (F : (J → Bool) → Bool) (h₀ : H)
    (z : Draw I J H) (answer : I → Bool) :=
  ∀ i, (z i).2 = h₀ → answer i = F (test (z i).1.1 (z i).1.2)

/-- Row i receives only its test string as challenge inputs. The
    target may depend on all task data. For each chosen leaf the
    two endpoints must demand different answers. -/
theorem transfer (test : J → Bool → J → Bool) (F : (J → Bool) → Bool)
    (stable : ∀ j b c k, k ≠ j → test j b k = test j c k)
    (sensitive : ∀ j b c, F (test j b) = F (test j c) → b = c)
    (is : List I) (js : List J) (all : ∀ i, i ∈ is) (nd : is.Nodup) (nj : js.Nodup)
    (h₀ : H) {symbols : List ((J × Bool) × H)} (full : ∀ s, s ∈ symbols)
    (pos : 0 < symbols.length) (coins : Uniform rs) (rate : D + symbols.length*a ≤ is.length*js.length)
    (x : V → Bool) (feed : C.Gate → V ⊕ (I × J)) (pin : I → C.Gate)
    (out : Fin q → C.Gate) {E : Draw I J H → Prop}
    (ok : ∀ z, E z → check test F h₀ z
      (C.evaluate BitOp.eval (Sum.elim x (input test z) ∘ feed) ∘ pin))
    (high : rs.length < 2^a * hits rs E) :
    ∃ bs : List V, D + bs.length ≤ C.computedGates.length + is.length + q ∧
      ∀ (u v : V → Bool) (r : I × J → Bool), (∀ i ∈ bs, u i = v i) →
        C.evaluate BitOp.eval (Sum.elim u r ∘ feed) ∘ out =
          C.evaluate BitOp.eval (Sum.elim v r ∘ feed) ∘ out := by
  rw [show C.computedGates.length + is.length + q =
    C.computedGates.length + is.length + (List.finRange q).length by rw [List.length_finRange]]
  refine cone_transfer (E := E) (X := fun _ => x) (R := input test)
    (check := check test F h₀) (C := C) feed pin out is all _ (List.mem_finRange) ok ?_
  intro vs small
  have bound := required coins h₀ full pos high test stable (pairs is js) vs (pairs_unique nd nj)
    (by
      intro z w hz hw same i z₀ w₀ eq
      obtain ⟨y,p,r⟩ := small z w hz hw rfl same
      have h := (p i z₀).symm.trans (r i w₀)
      rw [eq] at h
      exact sensitive _ _ _ h)
  rw [pairs_length] at bound
  omega


/-- When every x has the required pairs, joint success is at most
    the larger of the task bound and the threshold for the test.
    Fix the challenge used for the private output only after bounding
    the support with a possibly different set of challenges. -/
theorem joint (test : J → Bool → J → Bool) (F : A → (J → Bool) → Bool)
    (stable : ∀ j b c k, k ≠ j → test j b k = test j c k)
    (sensitive : ∀ x j b c, F x (test j b) = F x (test j c) → b = c)
    (is : List I) (js : List J) (all : ∀ i, i ∈ is) (nd : is.Nodup) (nj : js.Nodup)
    (h₀ : H) {symbols : List ((J × Bool) × H)} (full : ∀ s, s ∈ symbols)
    (pos : 0 < symbols.length) (coins : Uniform rs) (rate : D + symbols.length*a ≤ is.length*js.length)
    {data : A → V → Bool} (lit : Bool → V) (constant : ∀ x b, data x (lit b) = b)
    {Q : A → Bits q → Prop} {budget : Cost}
    (hard : Task.Hard xs (Comm data · budget) Q δ (2^a))
    (work : C.computedGates.length ≤ budget.cLoc) (total : C.computedGates.length ≤ budget.cTot)
    (bits : C.computedGates.length + is.length + q ≤ D + budget.kLoc)
    (sum : C.computedGates.length + is.length + q ≤ D + budget.kTot)
    (feed : C.Gate → V ⊕ (I × J)) (pin : I → C.Gate) (out : Draw I J H → Fin q → C.Gate) :
    let val := fun (p : A × Draw I J H) =>
      C.evaluate BitOp.eval (Sum.elim (data p.1) (input test p.2) ∘ feed)
    Task.Joint (pairs xs rs) Prod.fst (fun p => check test (F p.1) h₀ p.2 (val p ∘ pin))
      (fun p => val p ∘ out p.2) Q (max 1 δ) (2^a) := by
  intro val
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨⟨x,row⟩,⟨z,col⟩⟩ := two_axes high
  rw [Nat.one_mul] at row
  obtain ⟨bs,bound,agree⟩ := transfer (C := C) test (F x) stable (sensitive x) is js
    all nd nj h₀ full pos coins rate (data x) feed pin (out z) (fun _ ok => ok.1) row
  have cheap := cone_replay (C := C) (b := budget) lit constant feed (out z) bs (input test z)
    (fun u v => agree u v _) work total (by omega) (by omega)
  exact Nat.not_lt_of_ge (Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono xs
    (fun _ ok => ok.2))) (hard _ cheap)) col

end Sensitivity
end Verity.Transfer
