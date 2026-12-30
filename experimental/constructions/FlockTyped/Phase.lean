import constructions.FlockTyped.Turns

/-! A phase of a conversation as one value: its moves in order, and at each the format of what is written there. From it
come the turns, the messages of a response and the draws of the coins, and the two readers that read them back. It is a
description of format and order alone; its turns go to `converse`, on Common's chain. Used by Flock only; a candidate
for the shared kit once a second construction needs it. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- **A phase**, of response R and coins C. The messages are read back from a response that is `shaped`, the draws from
coins that are `fits`: of the lengths the readers expect. -/
structure Phase (R C : Type) where
  turns : List Move
  messages : R → List Message
  draws : C → List Message
  reply : Replies R
  coins : Draws C
  shaped : R → Prop
  fits : C → Prop

namespace Phase
variable {R C R' C' : Type}

/-- The prover's message, one value. -/
def send (f : Format R) : Phase R Unit where
  turns := [.send]
  messages r := [f.write r]
  draws _ := []
  reply := Replies.next f
  coins := pure ()
  shaped _ := True
  fits _ := True

/-- The verifier's draw of this many bits, one value. -/
def draw (bits : Nat) (f : Format C) : Phase Unit C where
  turns := [.draw bits]
  messages _ := []
  draws c := [f.write c]
  reply := pure ()
  coins := Draws.next f
  shaped _ := True
  fits _ := True

/-- One phase, then another. -/
def append (p : Phase R C) (q : Phase R' C') : Phase (R × R') (C × C') where
  turns := p.turns ++ q.turns
  messages r := p.messages r.1 ++ q.messages r.2
  draws c := p.draws c.1 ++ q.draws c.2
  reply := do
    let r ← p.reply
    let r' ← q.reply
    pure (r, r')
  coins := do
    let c ← p.coins
    let c' ← q.coins
    pure (c, c')
  shaped r := p.shaped r.1 ∧ q.shaped r.2
  fits c := p.fits c.1 ∧ q.fits c.2

/-- A phase n times over, a value each time. -/
def each (n : Nat) (p : Phase R C) : Phase (Fin n → R) (Fin n → C) where
  turns := (List.replicate n p.turns).flatten
  messages r := (List.ofFn fun i => p.messages (r i)).flatten
  draws c := (List.ofFn fun i => p.draws (c i)).flatten
  reply := vectorM p.reply n
  coins := vectorM p.coins n
  shaped r := ∀ i, p.shaped (r i)
  fits c := ∀ i, p.fits (c i)

/-- The same phase, its response and its coins under the caller's own fields: it carries the nested pairs `append`
leaves to them by `r` and `c`, and back by `r'` and `c'`. -/
def via (p : Phase R C) (r : R → R') (r' : R' → R) (c : C → C') (c' : C' → C) : Phase R' C' where
  turns := p.turns
  messages x := p.messages (r' x)
  draws x := p.draws (c' x)
  reply := do
    let x ← p.reply
    pure (r x)
  coins := do
    let x ← p.coins
    pure (c x)
  shaped x := p.shaped (r' x) ∧ r (r' x) = x
  fits x := p.fits (c' x) ∧ c (c' x) = x

/-- A sumcheck's rounds: n times the prover's message, then the verifier's coin of this many bits. -/
def rounds (n : Nat) (f : Format R) (bits : Nat) (g : Format C) : Phase (Fin n → R) (Fin n → C) :=
  ((send f).append (draw bits g)).via Prod.fst (·, ()) Prod.snd ((), ·) |>.each n

end Phase

end Constructions.FlockTyped
