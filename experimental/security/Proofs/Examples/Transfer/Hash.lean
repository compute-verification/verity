module

public import security.Proofs.Examples.Transfer.Guess

/-! One ideal query. The prover may choose its reply arbitrarily after
seeing the digest. Its private computation may use the digest too.
Only the query itself must be determined before seeing the digest. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program Classical
variable {I W : Type} {h t m n : Nat} {C : CircuitDescription BitOp} {Y : Type}

theorem wrong_query {hs : List (I → Bits h)} (u : Uniform hs) {a b : I} (ne : a ≠ b)
    (reply : Bits h → Bits h) :
    2^h * hits hs (fun H => reply (H a) = H b) ≤ hs.length := by
  let f := fun (i : Fin h) (H : I → Bits h) (p : I) => if p = b then flip i (H p) else H p
  refine guess u (fun H => reply (H a)) (fun H => H b) f ?_ ?_ ?_
  · intro i H
    funext p
    by_cases e : p = b <;> simp [f,e,twice]
  · intro i H; simp [f,ne]
  · intro i H; simp [f]

/-- At each fixed base draw the selected table entry is uniform.
Permute addresses so the same table coordinate supplies every draw. -/
theorem relabel {hs : List (I → Bits h)} (u : Uniform hs)
    (a b : I) (Q : Bits h → Prop) :
    hits hs (fun H => Q (H a)) = hits hs (fun H => Q (H b)) := by
  let f (p : I) := if p = a then b else if p = b then a else p
  have inv (p : I) : f (f p) = p := by
    by_cases e : a = b
    · subst b; by_cases l : p = a <;> simp [f,l]
    by_cases l : p = a <;> by_cases r : p = b <;> simp_all [f,Ne.symm e]
  have law := u.perm (fun H => H ∘ f) (fun H => funext fun p => congrArg H (inv p))
  have eq := permute law (fun H => Q (H a))
  simpa [f] using eq.symm

end Verity.Transfer.FullHash
