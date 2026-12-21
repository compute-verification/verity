import security.Proofs.Examples.Interactive
import verity.Semantics.RecursiveProof

/- A transparent outer argument around the interactive proof. Both replies
   and the exact challenge are checked. Unit blinds and the tag below are
   for testing the composition only. They give no cryptographic guarantee. -/
namespace Verity.Example
open Party Recursion

namespace Nested
variable {S : Type} (R : S → (Fin 6 → Opening 1) → Bool)

def inner := interactive (O := Done) R

def tag (i : Nat) {n : Nat} (m : Bits n) (_ : Unit) : Message 7 :=
  .pure (Fin.cases (i == 1) fun j : Fin 6 => if h : j.val < n then m ⟨_,h⟩ else false)

abbrev Issued := (hide 7 (inner R).order).Seen verifier
abbrev Private := (inner R).order.Messages × Blinds Unit (inner R).order

/-- The same reply, challenge, reply shape for messages, observations and blinds. -/
@[match_pattern] def rounds {A B : Type} (first : A) (coin : B) (second : A) :=
  ((first,coin),second)

def reveal (_ : S × Issued R) (v : Private R) : Message 12 :=
  let (rounds first _ second,_) := v
  .pure (Fin.addCases (m := 6) (n := 6) first.get second.get)

def decode (issued : Issued R) (b : Bits 12) : Private R :=
  let (rounds _ coin _) := issued
  (rounds (.pure (b ∘ Fin.castAdd 6)) coin (.pure (b ∘ Fin.natAdd 6)),rounds () () ())

def outer {O : Inputs} : Protocol O (Parties (S × Issued R) (Private R)) Done :=
  (Parties.publish 12 (reveal R)).conclude fun (b,x) =>
    goal tag (inner R).order (inner R).verify x (decode R x.2 b)
end Nested

open Nested
variable {O : Inputs} {S : Type} (R : S → (Fin 6 → Opening 1) → Bool)

def nested : Protocol O (Parties S (Fin 6 → Opening 1)) Done :=
  ((commitRounds tag (inner R) rfl).andThen (outer R)).mapInput
    (Parties.privateInput fun _ v => (v,rounds () () ()))

theorem nested_correct (s : S) (v : Fin 6 → Opening 1)
    (t : (nested (O := O) R).order.Tape O) :
    let p := nested (O := O) R
    p.run (Parties.inputs s v) t = R s v := by
  let tape : (inner R).order.Tape Done := rounds () t.1.1.2 ()
  let raw := (inner R).play (Parties.inputs s v) tape
  let blind := rounds () () ()
  let issued := (hide 7 (inner R).order).visible verifier
    (publish tag (inner R).order 0 raw blind)
  let b := (reveal R (s,issued) (raw,blind)).get
  change goal tag (inner R).order (inner R).verify (s,issued) (decode R issued b) = R s v
  have eq : decode R issued b = (raw,blind) := by
    have split (a c : Bits 6) :
        let all : Bits 12 := Fin.addCases (m := 6) (n := 6) a c
        all ∘ Fin.castAdd 6 = a ∧ all ∘ Fin.natAdd 6 = c := by
      constructor <;> funext i <;> simp only [Function.comp_apply,Fin.addCases_left,Fin.addCases_right]
    exact Prod.ext (Prod.ext (Prod.ext (congrArg Thunk.pure (split raw.1.1.get raw.2.get).1)
      rfl) (congrArg Thunk.pure (split raw.1.1.get raw.2.get).2)) rfl
  rw [eq]
  exact (faithful tag (inner R).order (inner R).verify s rfl raw blind).trans
    (interactive_correct (O := Done) R s v tape)

theorem nested_establishes (claim : Option S)
    (h : (nested (O := O) R).order.Seen verifier) :
    establishes (nested (O := O) R).verify (hasWitness R) claim h := by
  intro s _ ok
  let (issued,reply) := h
  exact Recursion.compose (R := hasWitness R) tag (inner R).order (inner R).verify (outer (O := O) R).verify
    s issued reply
    (fun t _ yes => ⟨decode R t.2 reply,yes⟩)
    (fun _ _ _ => interactive_establishes R _ _) ok
end Verity.Example
