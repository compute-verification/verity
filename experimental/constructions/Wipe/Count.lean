import constructions.Wipe.Honest
import security.Proofs.Finite

/-! The counting behind the wipe's bound, about a server that is any functions: what it holds when the
    fill ends, its answers and what it recovers. The labels' function is idealized here: a table of
    labels is one of the worlds counted, not the value of a keyed function. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Verity.Accounting Rounds

/-- A server with prior content in Z. `fill z L`: what it holds inside its boundary and what it has
    sent out when the fill of the labels L ends, together, in K. `answer κ h i`: its answer to index i
    after the indices h. `keep κ c`: what it recovers of its prior content after the reads c. -/
structure Server (Z K : Type) where
  fill : Z → List Message → K
  answer : K → List Nat → Nat → Message
  keep : K → List Nat → Z

variable {Z K R : Type} (V : Server Z K)

/-- The attester accepts: every read is answered with its label. -/
def Server.Accepted (z : Z) (L : List Message) (c : List Nat) : Prop :=
  ∀ j i, c[j]? = some i → some (V.answer (V.fill z L) (c.take j) i) = L[i]?

/-- The prior content survives the wipe. -/
def Server.Keeps (z : Z) (L : List Message) (c : List Nat) : Prop := V.keep (V.fill z L) c = z

/-- **Compression.** COUNT over the worlds (z, L), any sequence of distinct pairs of a prior content
    and a table of labels; no assumption. Fix the reads c, a history h and a set T of indices. The
    worlds in which the server keeps z and, after h, answers every label of T are at most the states
    it can hold when the fill ends times the tables off T: what it holds must tell z and the labels
    of T apart. `rest` is a table off T: with the labels of T it determines the table. -/
theorem compression (worlds : List (Z × List Message)) (unique : worlds.Nodup) (kept : List K)
    (holds : ∀ z L, V.fill z L ∈ kept) (c h T : List Nat) (rest : List Message → R) (rests : List R)
    (off : ∀ w ∈ worlds, rest w.2 ∈ rests)
    (determined : ∀ w ∈ worlds, ∀ w' ∈ worlds, (∀ i ∈ T, w.2[i]? = w'.2[i]?) → rest w.2 = rest w'.2 → w.2 = w'.2) :
    hits worlds (fun w => V.Keeps w.1 w.2 c ∧ ∀ i ∈ T, some (V.answer (V.fill w.1 w.2) h i) = w.2[i]?) ≤
      kept.length * rests.length := by
  rw [hits.restrict]
  refine possibilities.count (f := fun w => (V.fill w.1 w.2, rest w.2))
    (possibilities.pair ⟨kept,Nat.le_refl _,fun w _ => holds w.1 w.2⟩ ⟨rests,Nat.le_refl _,fun w e => off w e.1⟩)
    worlds unique ?_
  rintro ⟨z,L⟩ ⟨z',L'⟩ ⟨mem,keeps,answers⟩ ⟨mem',keeps',answers'⟩ same
  obtain ⟨held,rests⟩ := Prod.mk.inj same
  simp only at held rests keeps keeps' answers answers'
  have labels : L = L' := determined _ mem _ mem' (fun i m => by rw [← answers i m,← answers' i m,held]) rests
  subst labels
  have content : z = z' := (Eq.symm keeps).trans ((congrArg (fun κ => V.keep κ c) held).trans keeps')
  rw [content]

end Constructions.Wipe
