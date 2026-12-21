import verity.Semantics.Parties

namespace Verity.Flock
open Party Parties
variable {O Y : Inputs} {S W : Type}

/-- Read the original statement and exactly the messages visible to this
    verifier. Retain every check made by the rounds themselves. -/
def protocol (rounds : Protocol O (Parties S W) Y)
    (check : S → rounds.order.Seen verifier → Bool) : Protocol O (Parties S W) Done :=
  ⟨rounds.order, rounds.sends, fun _ _ _ => (),
    fun s h => rounds.verify s h && check s h⟩

/-- Final two proof replies of the plain construction, in repetition order. -/
def proofs (n : Nat) (check : S → Bits n × Bits n → Bool) :
    Protocol O (Parties S (Fin 2 → Bits n)) Done :=
  let first := publish (D := S) (O := O) n fun _ (w : Fin 2 → Bits n) => .pure (w 0)
  protocol (first.andThen (publish n fun _ w => .pure (w 1))) check

end Verity.Flock
