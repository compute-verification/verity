module

public import constructions.Wipe.Honest
public import security.Proofs.Finite

/-! The counting behind the wipe's bound, about a server that is any functions: what it holds when the
    fill ends, its answers and what it recovers. The labels' function is idealized here: a table of
    labels is one of the worlds counted, not the value of a keyed function. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Verity.Accounting Rounds

/-- The prover's hardware, a server with prior content in Z. `fill z L`: what it holds inside its boundary and what it has
    sent out when the fill of the labels L ends, together, in K. `sent κ`: how many bits of κ it has
    sent out. `answer κ h i`: its answer to index i after the indices h. `recover κ c`: what it recovers of
    its prior content after the reads c. -/
structure Device (Z K : Type) where
  fill : Z → List Message → K
  sent : K → Nat
  answer : K → List Nat → Nat → Message
  recover : K → List Nat → Z

variable {Z K R : Type} (V : Device Z K)

/-- The attester accepts: every read is answered with its label. -/
def Device.Accepted (z : Z) (L : List Message) (c : List Nat) : Prop :=
  ∀ j i, c[j]? = some i → some (V.answer (V.fill z L) (c.take j) i) = L[i]?

/-- The prior content survives the wipe. -/
def Device.Recovers (z : Z) (L : List Message) (c : List Nat) : Prop := V.recover (V.fill z L) c = z

/-- **Compression.** COUNT over the worlds (z, L), any sequence of distinct pairs of a prior content
    and a table of labels; no assumption. Fix the reads c, a history h, a set T of indices and a list
    `kept` of states. The worlds in which the server's state when the fill ends is one of `kept`, it keeps
    z and, after h, it answers every label of T are at most those states times the tables off T: what it
    holds must tell z and the labels of T apart. `rest` is a table off T: with the labels of T it determines the table. -/
theorem compression (worlds : List (Z × List Message)) (unique : worlds.Nodup) (kept : List K)
    (c h T : List Nat) (rest : List Message → R) (rests : List R)
    (off : ∀ w ∈ worlds, rest w.2 ∈ rests)
    (determined : ∀ w ∈ worlds, ∀ w' ∈ worlds, (∀ i ∈ T, w.2[i]? = w'.2[i]?) → rest w.2 = rest w'.2 → w.2 = w'.2) :
    hits worlds (fun w => V.fill w.1 w.2 ∈ kept ∧ V.Recovers w.1 w.2 c ∧ ∀ i ∈ T, some (V.answer (V.fill w.1 w.2) h i) = w.2[i]?) ≤
      kept.length * rests.length := by
  rw [hits.restrict]
  refine possibilities.count (f := fun w => (V.fill w.1 w.2, rest w.2))
    (possibilities.pair ⟨kept,Nat.le_refl _,fun w e => e.2.1⟩ ⟨rests,Nat.le_refl _,fun w e => off w e.1⟩)
    worlds unique ?_
  rintro ⟨z,L⟩ ⟨z',L'⟩ ⟨mem,-,keeps,answers⟩ ⟨mem',-,keeps',answers'⟩ same
  obtain ⟨held,rests⟩ := Prod.mk.inj same
  simp only at held rests keeps keeps' answers answers'
  have labels : L = L' := determined _ mem _ mem' (fun i m => by rw [← answers i m,← answers' i m,held]) rests
  subst labels
  have content : z = z' := (Eq.symm keeps).trans ((congrArg (fun κ => V.recover κ c) held).trans keeps')
  rw [content]

end Constructions.Wipe
