module

public import constructions.FlockTyped.Turns

/-! Format and order in the whole-message security experiment.
The live verifiers derive communication from the projected programs. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- **A phase**, of response R and coins C: the prover's message, one value; the verifier's draw of this many bits, one
value; one phase, then another; a phase n times over, a value each time; a phase for each x of a list, one after
another, their values a list; or a phase under the caller's own fields, its response and coins carried to them by `r`
and `c` and back by `r'` and `c'`. -/
inductive Phase : Type → Type → Type 1 where
  | send {R : Type} (f : Format R) : Phase R Unit
  | draw {C : Type} (bits : Nat) (f : Format C) : Phase Unit C
  | append {R C R' C' : Type} (p : Phase R C) (q : Phase R' C') : Phase (R × R') (C × C')
  | each {R C : Type} (n : Nat) (p : Phase R C) : Phase (Fin n → R) (Fin n → C)
  | list {X R C : Type} (xs : List X) (p : X → Phase R C) : Phase (List R) (List C)
  | via {R C R' C' : Type} (p : Phase R C) (r : R → R') (r' : R' → R) (c : C → C') (c' : C' → C)
      (reply : ∀ x, r' (r x) = x := by exact fun _ => rfl) (coins : ∀ x, c' (c x) = x := by exact fun _ => rfl) :
      Phase R' C'

namespace Phase

/-- A sumcheck's rounds: n times the prover's message, then the verifier's coin of this many bits. -/
def rounds {R C : Type} (n : Nat) (f : Format R) (bits : Nat) (g : Format C) : Phase (Fin n → R) (Fin n → C) :=
  .each n (.via (.append (.send f) (.draw bits g)) Prod.fst (·, ()) Prod.snd ((), ·))

/-- The phase's moves, put onto ts. -/
def onto {R C : Type} : Phase R C → List Move → List Move
  | .send _, ts => .send :: ts
  | .draw bits _, ts => .draw bits :: ts
  | .append p q, ts => p.onto (q.onto ts)
  | .each n p, ts => (List.replicate n (p.onto [])).flatten ++ ts
  | .list xs p, ts => (xs.flatMap fun x => (p x).onto []) ++ ts
  | .via p .., ts => p.onto ts

def turns {R C : Type} (p : Phase R C) : List Move := p.onto []

private theorem onto_eq {R C : Type} (p : Phase R C) : ∀ ts, p.onto ts = p.turns ++ ts := by
  induction p with
  | send | draw => exact fun _ => rfl
  | append p q hp hq => intro ts; simp only [turns, onto]; rw [hp, hp (q.onto []), hq, List.append_assoc]; rfl
  | each | list => exact fun _ => by simp [turns, onto]
  | via _ _ _ _ _ _ _ h => exact h

theorem turns_append {R C R' C' : Type} (p : Phase R C) (q : Phase R' C') : (append p q).turns = p.turns ++ q.turns :=
  p.onto_eq _

/-- The response's messages, one a send. -/
def messages {R C : Type} : Phase R C → R → List Message
  | .send f, r => [f.write r]
  | .draw .., _ => []
  | .append p q, r => p.messages r.1 ++ q.messages r.2
  | .each _ p, r => (List.ofFn fun i => p.messages (r i)).flatten
  | .list xs p, r => (xs.zip r).flatMap fun y => (p y.1).messages y.2
  | .via p _ r' .., r => p.messages (r' r)

/-- The coins' messages, one a draw. -/
def draws {R C : Type} : Phase R C → C → List Message
  | .send _, _ => []
  | .draw _ f, c => [f.write c]
  | .append p q, c => p.draws c.1 ++ q.draws c.2
  | .each _ p, c => (List.ofFn fun i => p.draws (c i)).flatten
  | .list xs p, c => (xs.zip c).flatMap fun y => (p y.1).draws y.2
  | .via p _ _ _ c' .., c => p.draws (c' c)

/-- The response read from its messages. -/
def reply {R C : Type} : Phase R C → Replies R
  | .send f => Replies.next f
  | .draw .. => pure ()
  | .append p q => do pure (← p.reply, ← q.reply)
  | .each n p => vectorM p.reply n
  | .list xs p => xs.mapM fun x => (p x).reply
  | .via p r .. => do pure (r (← p.reply))

/-- The coins read from everything drawn. -/
def coins {R C : Type} : Phase R C → Draws C
  | .send _ => pure ()
  | .draw _ f => Draws.next f
  | .append p q => do pure (← p.coins, ← q.coins)
  | .each n p => vectorM p.coins n
  | .list xs p => xs.mapM fun x => (p x).coins
  | .via p _ _ c .. => do pure (c (← p.coins))

/-- The responses whose fields hold what the phase's do, no more: those read back. -/
def Shaped {R C : Type} : Phase R C → R → Prop
  | .send _, _ | .draw .., _ => True
  | .append p q, r => p.Shaped r.1 ∧ q.Shaped r.2
  | .each _ p, r => ∀ i, p.Shaped (r i)
  | .list xs p, r => r.length = xs.length ∧ ∀ y ∈ xs.zip r, (p y.1).Shaped y.2
  | .via p r r' .., x => p.Shaped (r' x) ∧ r (r' x) = x

/-- The coins read back. -/
def Fits {R C : Type} : Phase R C → C → Prop
  | .send _, _ | .draw .., _ => True
  | .append p q, c => p.Fits c.1 ∧ q.Fits c.2
  | .each _ p, c => ∀ i, p.Fits (c i)
  | .list xs p, c => c.length = xs.length ∧ ∀ y ∈ xs.zip c, (p y.1).Fits y.2
  | .via p _ _ c c' .., x => p.Fits (c' x) ∧ c (c' x) = x

end Phase

end Constructions.FlockTyped
