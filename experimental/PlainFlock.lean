import Parties
namespace Verity.Flock
open Parties

/-- The verifier and prover share the history of this invocation only.
    Each entry carries its width. File, row and proof encodings belong to
    the concrete construction. -/
abbrev History := Array (Σ n, Bits n)
abbrev Round (O : Inputs) (S W : Type) :=
  Protocol O (Parties (S × History) W) (Parties (S × History) W)

variable {O : Inputs} {S W : Type}

private def append {n : Nat} (x : Bits n × S × History) :=
  let (m,s,h) := x
  (s,h.push ⟨n,m⟩)

def challenge (n : Nat) : Round O S W :=
  mapShared (random n) append

def reply (n : Nat) (f : S → W → History → Bits n) : Round O S W :=
  mapShared (publish n (fun (s,h) w => .read (f s w h))) append

/-- Specialize the list before interaction. No separate Flock scheduler. -/
def exchange (rounds : List (Round O S W)) :
    Protocol O (Parties S W) (Parties (S × History) W) :=
  (Protocol.sequence rounds).mapInput (shared fun s => (s,#[]))

def protocol (rounds : List (Round O S W)) (verify : S → History → Bool) :
    Protocol O (Parties S W) Done :=
  -- Rounds supply the history. Only the parent supplies the statement.
  ((exchange rounds).mapWithInput (Z := fun _ => Bool) fun
    | .verifier, s, (_,h) => verify s h
    | _, _, _ => true).conclude id

theorem challenge_agree (n : Nat) :
    Parties.agree (challenge (S := S) (O := O) (W := W) n) := fun _ _ _ => rfl

theorem reply_agree (n : Nat) (f : S → W → History → Bits n) :
    Parties.agree (reply (O := O) n f) := fun _ _ _ => rfl

theorem history (rounds : List (Round O S W)) (ok : ∀ p ∈ rounds, Parties.agree p) :
    Parties.agree (exchange rounds) :=
  fun s w h => Parties.agree.sequence rounds ok (s,#[]) w h

end Verity.Flock
