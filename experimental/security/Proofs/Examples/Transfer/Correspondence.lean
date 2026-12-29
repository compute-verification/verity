module

public import security.Definitions.Transfer
public import security.Proofs.Examples.Transfer.Interactive
public import security.Proofs.Examples.Transfer.Hash
public import security.Proofs.Transfer.Splice

/-! Two idealizations of hashing every value. The only restriction on
the public reply is that it cannot use the hidden table entries. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical
variable {W I J Z : Type} {C : CircuitDescription BitOp} {h : Nat}
  (ws : List W) (X : W → I → Bool) (T : W → J → Bool)

def agrees (feed : Z → C.Gate → I) (pin : Z → J → C.Gate) (z : Z) (w : W) :=
  trace C (feed z) X w ∘ pin z = T w

theorem interactive_error (zs : List Z) {us : List (Tags J h)} (fresh : Uniform us)
    (tags : Z → Tags J h) (query : Z → W → J → Bool) (reply : Z → W → Tags J h) :
    2^h * hits (pairs ws (pairs zs us)) (fun p =>
      verified (query p.2.1 p.1) (T p.1) (tags p.2.1) p.2.2 (reply p.2.1 p.1) ∧
      ¬query p.2.1 p.1 = T p.1) ≤ (pairs ws (pairs zs us)).length := by
  let bad := fun (w : W) (p : Z × Tags J h) =>
    verified (query p.1 w) (T w) (tags p.1) p.2 (reply p.1 w) ∧
    ¬query p.1 w = T w
  have each (w : W) (z : Z) : 2^h * hits us (fun u => bad w (z,u)) ≤ us.length := by
    by_cases ok : query z w = T w
    · simp [bad,ok,hits]
    · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono us (fun _ hw => hw.1)))
        (wrong_value fresh ok (tags z) (reply z w))
  have one (w : W) : 2^h * hits (pairs zs us) (bad w) ≤ (pairs zs us).length := by
    have b := bound_rows zs us (bad w) (fun _ => True) (2^h) us.length
      (fun z _ => by simpa using each w z)
    simpa [hits] using b
  have b := bound_rows ws (pairs zs us) (fun p => bad p.1 p.2) (fun _ => True)
    (2^h) (pairs zs us).length (fun w _ => by simpa using one w)
  simpa [hits,bad] using b

theorem interactive_correspondence (zs : List Z) {us : List (Tags J h)} (fresh : Uniform us)
    (tags : Z → Tags J h) (feed : Z → C.Gate → I) (pin : Z → J → C.Gate)
    (reply : Z → W → Tags J h) :
    Correspondence (C := C) ws (pairs zs us)
      (fun w p => verified (trace C (feed p.1) X w ∘ pin p.1) (T w) (tags p.1) p.2 (reply p.1 w))
      (fun _ p => p.1) (agrees (C := C) X T feed pin)
      (fun z => trace C (feed z) X) T 1 (2^h) := by
  refine ⟨fun z j _ => ⟨pin z j,trivial,fun w hw => congrFun hw j⟩,⟨Prod.fst,fun _ _ => rfl⟩,?_⟩
  simpa only [AcceptedOutside,Nat.one_mul,agrees] using interactive_error ws T zs fresh tags
    (fun z w => trace C (feed z) X w ∘ pin z) reply

/-- One query to a single ideal function on the whole vector.
The query is fixed before the returned digest becomes available. -/
theorem vector_correspondence {hs : List ((J → Bool) → Bits h)} (u : Uniform hs)
    (query : W → J → Bool) (reply : W → Bits h → Bits h)
    (feed : Bits h → C.Gate → I) (pin : Bits h → J → C.Gate)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = query w) :
    Correspondence (C := C) ws hs (fun w H => reply w (H (query w)) = H (T w))
      (fun w H => H (query w)) (fun _ w => query w = T w)
      (fun z => trace C (feed z) X) T 1 (2^h) := by
  refine ⟨fun z j _ => ⟨pin z j,trivial,fun w hw => congrFun ((before z w).trans hw) j⟩,
    ⟨fun H => H (fun _ => false),fun w B => relabel u _ _ B⟩,?_⟩
  let bad := fun p : W × ((J → Bool) → Bits h) =>
    reply p.1 (p.2 (query p.1)) = p.2 (T p.1) ∧ ¬query p.1 = T p.1
  have b := bound_rows ws hs bad (fun _ => True) (2^h) hs.length (by
    intro w _
    rw [ite_true]
    by_cases e : query w = T w
    · simp [hits,bad,e]
    · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono hs (fun _ ok => ok.1)))
        (wrong_query u e (reply w)))
  simpa [hits,bad] using b

end Verity.Transfer
