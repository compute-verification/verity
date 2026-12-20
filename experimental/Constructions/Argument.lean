import security.Protocols.Flock
import RecursiveProof

/- Transparent reference arguments. Both disclose the witness. They exercise
   the Flock round scheduler and the recursion transform without assuming a
   cryptographic commitment or a soundness theorem for a Flock backend. -/
namespace Verity.Argument
open Party Recursion
variable {O : Inputs} {S : Type} {n : Nat}

private def resize {k : Nat} (n : Nat) (b : Bits k) : Bits n :=
  if h : k = n then h ▸ b else fun _ => false

private def read (n : Nat) (h : Flock.History) (i : Nat) : Bits n :=
  match h[i]? with
  | some ⟨_,b⟩ => resize n b
  | none => fun _ => false

private def answer (w : Bits n) (coin : Bits 1) : Bits n :=
  fun i => w i ^^ coin 0

variable (relation : S → Bits n → Bool)

/-- The challenge selects whether the reply must repeat the first word
    or complement every bit. Only the scheduled challenge enters the reply. -/
def plain : Protocol O (Parties S (Bits n)) Done :=
  Flock.protocol [
    Flock.reply n (fun _ w _ => w),
    Flock.challenge 1,
    Flock.reply n (fun _ w h => answer w (read 1 h 1))]
    fun s h =>
      let w := read n h 0
      (List.ofFn (read n h 2) == List.ofFn (answer w (read 1 h 1))) && relation s w

private theorem plain_verify (s : S) (w z : Bits n) (c : Bits 1) :
    (plain (O := O) relation).verify s ((w,c),z) =
      ((List.ofFn z == List.ofFn (answer w c)) && relation s w) := by
  change ((List.ofFn (resize n z) == List.ofFn (answer (resize n w) c)) &&
    relation s (resize n w)) = _
  simp [resize]

theorem plain_correct (s : S) (w : Bits n)
    (t : (plain (O := O) relation).order.Tape O) :
    let p := plain (O := O) relation
    p.run (Parties.inputs s w) t = relation s w := by
  change (plain (O := O) relation).verify s ((w,t.1.2),answer w t.1.2) = _
  exact (plain_verify (O := O) relation s w _ _).trans (by simp)

theorem plain_establishes (claim : Option S)
    (h : (plain (O := O) relation).order.Seen verifier) :
    establishes (plain (O := O) relation).verify (hasWitness relation) claim h := by
  apply Flock.establishes_claim
  intro s _ ok
  exact ⟨_,(Bool.and_eq_true_iff.mp ok).2⟩

/-- A transparent slot tag, followed by the entire message. Both prover
    sends in this fixed schedule have width n. -/
private def tag (n i : Nat) {k : Nat} (b : Bits k) (_ : Unit) : Message (n+1) :=
  .data (Vector.ofFn fun j => if h : j.val = 0 then i == 1 else resize n b ⟨j.val-1,by omega⟩)

private abbrev inner := plain (O := Done) relation
private abbrev Issued := (hide (n+1) (inner relation).order).Seen verifier
private abbrev Private := (inner relation).order.Messages × Blinds Unit (inner relation).order

/-- One disclosed word suffices to open both replies. Reconstruct the
    second with the actual public coin and check both issued tags. -/
private def decode (issued : Issued relation) (w : Bits n) : Private relation :=
  let ((_,c),_) := issued
  (((.read w,c),.read (answer w c)),(((),()),()))

private def outer : Protocol O (Parties (S × Issued relation) (Private relation)) Done :=
  (Parties.publish n (fun _ raw => raw.1.1.1)).conclude fun (w,x) =>
    goal (tag n) (inner relation).order (inner relation).verify x (decode relation x.2 w)

def recursive : Protocol O (Parties S (Bits n)) Done :=
  ((commitRounds (tag n) (inner relation) rfl).andThen (outer relation)).mapInput
    (Parties.privateInput fun _ w => (w,(((),()),())))

theorem recursive_correct (s : S) (w : Bits n)
    (t : (recursive (O := O) relation).order.Tape O) :
    let p := recursive (O := O) relation
    p.run (Parties.inputs s w) t = relation s w := by
  let tape := coins (O := O) (n+1) (inner relation).order t.1
  let raw := (inner relation).play (Parties.inputs s w) tape
  exact (faithful (tag n) (inner relation).order (inner relation).verify s rfl raw
    (((),()),())).trans (plain_correct (O := Done) relation s w tape)

theorem recursive_establishes (claim : Option S)
    (h : (recursive (O := O) relation).order.Seen verifier) :
    establishes (recursive (O := O) relation).verify (hasWitness relation) claim h := by
  intro s _ ok
  exact Recursion.compose (R := hasWitness relation) (tag n) (inner relation).order
    (inner relation).verify (outer (O := O) relation).verify s h.1 h.2
    (fun x _ yes => ⟨decode relation x.2 h.2,yes⟩)
    (fun m _ _ => plain_establishes (O := Done) relation (some s)
      ((inner relation).order.visible verifier m)) ok

end Verity.Argument
