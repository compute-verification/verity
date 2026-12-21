import verity.Constructions.Opening

namespace Verity.Example
open Parties
variable {n r : Nat} {S : Type} {O : Inputs}

private def reply (v : Fin n → Opening r) (coin : Bits 1) : Bits (n*r) :=
  (pack (fun i : Fin n => Vector.ofFn fun j : Fin r => (v i).blind j ^^ coin 0)).get

private def openings (values : Bits n) (coin : Bits 1) (rest : Bits (n*r)) : Fin n → Opening r :=
  fun i => ⟨values i, fun j => word rest i j ^^ coin 0⟩

/-- Transparent example. Disclose values, then disclose the blinding bits
    inverted exactly when this invocation's challenge is set. -/
def interactive (relation : S → (Fin n → Opening r) → Bool) :
    Protocol O (Parties S (Fin n → Opening r)) Done :=
  (publish n (fun _ v => .pure (Opening.value ∘ v))).andThen (random 1)
    |>.andThen (publish (n*r) (fun (coin,_) v => .pure (reply v coin)))
    |>.conclude fun (rest,coin,values,s) => relation s (openings values coin rest)

theorem interactive_correct (relation : S → (Fin n → Opening r) → Bool)
    (s : S) (v : Fin n → Opening r) (t : (interactive (O := O) relation).order.Tape O) :
    let p := interactive (O := O) relation
    p.run (Parties.inputs s v) t = relation s v := by
  let coin : Bits 1 := t.1.2
  change relation s (openings (Opening.value ∘ v) coin (reply v coin)) = relation s v
  apply congrArg (relation s)
  funext i
  simp [openings,reply,get_ofFn]

theorem interactive_establishes (relation : S → (Fin n → Opening r) → Bool)
    (claim : Option S) (h : (interactive (O := O) relation).order.Seen .verifier) :
    establishes (interactive (O := O) relation).verify (hasWitness relation) claim h := by
  let ((values,coin),rest) := h
  exact fun _ _ ok => ⟨openings values coin rest,ok⟩

def withChallenge {w : Nat} (coins : Bits w) (b : Bool) : Bits (w+1) :=
  Fin.addCases coins (fun _ => b)

end Verity.Example
