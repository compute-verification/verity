module

public import security.Proofs.Examples.Transfer.ChainExample

/-! The sampler's internal symbols must not be exposed as additional
    inputs. Label each pair of endpoints by their answers. This does
    not change the distribution of expanded strings. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Sensitivity
open Verity Program Classical
variable {I J H : Type}

def relabel (test : J → Bool → J → Bool) (F : (J → Bool) → Bool)
    (z : Draw I J H) : Draw I J H :=
  fun i => (((z i).1.1,F (test (z i).1.1 (z i).1.2)),(z i).2)

/-- For each j the relabeling is a permutation of two values. -/
theorem relabel_twice (test : J → Bool → J → Bool) (F : (J → Bool) → Bool)
    (sensitive : ∀ j b c, F (test j b) = F (test j c) → b = c)
    (z : Draw I J H) :
    relabel test F (relabel test F z) = z := by
  have twice (p : Bool → Bool) (inj : Function.Injective p) (b : Bool) : p (p b) = b := by
    have ne : p false ≠ p true := fun eq => Bool.noConfusion (inj eq)
    cases a : p false <;> cases c : p true <;> cases b <;> simp_all
  funext i
  refine Prod.ext (Prod.ext rfl ?_) rfl
  exact twice (fun b => F (test (z i).1.1 b)) (fun _ _ => sensitive _ _ _) _

theorem endpoint (test : J → Bool → J → Bool) (F : (J → Bool) → Bool)
    (sensitive : ∀ j b c, F (test j b) = F (test j c) → b = c)
    (z : Draw I J H) (i : I) :
    F (fun j => input test (relabel test F z) (i,j)) = (z i).1.2 :=
  congrArg (fun t : Draw I J H => (t i).1.2) (relabel_twice test F sensitive z)

end Verity.Transfer.Sensitivity

namespace Verity.Transfer.NandChain.Example
open Verity Program Classical Sensitivity

def encode : R → R := relabel test (fun u => state u d)
def expand := input test ∘ encode

theorem same_law {rs : List R} (r : Uniform rs) :
    (rs.map expand).Perm (rs.map (input test)) := by
  have perm := r.perm encode (relabel_twice test _ sensitive)
  simpa only [List.map_map,expand] using perm.map (input test)

/-- If the compact label is supplied, the answer is a wire. This
    remains true even if the verifier checks every final output. -/
theorem literal : (fun w : X × R => Sum.elim (FullHash.raw w.1) (fun i => (w.2 i).1.2))
    ⟶[BitOp.eval,fun _ => True,0] (fun w => answer (expand w.2)) := by
  have yes (z : R) (i : Fin rows) : answer (expand z) i = (z i).1.2 := by
    unfold answer expand encode
    simp only [Function.comp_apply]
    exact endpoint test (fun u => state u d) sensitive z i
  obtain ⟨C,le,f,r,ok⟩ := FullHash.wires
    (fun w : X × R => Sum.elim (FullHash.raw w.1) (fun i => (w.2 i).1.2))
    (Sum.inr (α := Fin task ⊕ Bool))
  refine ⟨C,le,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  exact funext fun i => (yes _ i).symm

end Verity.Transfer.NandChain.Example
