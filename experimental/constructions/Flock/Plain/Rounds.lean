module

public import constructions.Flock.Plain.Program
public import constructions.FlockTyped.Lincheck

@[expose] public section

/- A table shrinks by a factor of two. Recursion is over the public
   dimension, so the type of each intermediate table has its actual size. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow Party FlockTyped
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

abbrev Row (E : Type) := Fin 64 → E
abbrev Block (E : Type) (n : Nat) := Fin (64 * 2 ^ n) → E
abbrev Inputs (E : Type) (n : Nat) := Block E n × Block E n × E × (Fin n → E)

namespace Linear
variable {E : Type} {n : Nat}
def restrict (n : Nat) (v : Nat → E) : Block E n := fun i => v i.val

variable [Zero E]
def extend (v : Block E n) : Nat → E :=
  fun i => if h : i < 64 * 2 ^ n then v ⟨i,h⟩ else 0

variable [Add E] [Mul E]
def message (n : Nat) (t : Block E (n+1) × Block E (n+1)) : E × E :=
  lincheckMessage (64 * 2 ^ n) (extend t.1) (extend t.2)

def halve (n : Nat) (v : Block E (n+1)) (r : E) : Block E n :=
  restrict n (lincheckHalve n r (extend v))

def foldBoth (n : Nat) (x : Block E (n+1) × Block E (n+1) × E) : Block E n × Block E n × E :=
  let c := Vector.ofFn (halve n x.1 x.2.2)
  let z := Vector.ofFn (halve n x.2.1 x.2.2)
  (entry c, entry z, x.2.2)

def advance (x : E × (E × E) × E) : E × E :=
  (update x.1 x.2.1 x.2.2, x.2.2)

variable [Layout E]
def split (n : Nat) : (Fin (n+1) → E) ⟶ (E × (Fin n → E)) :=
  .ret (Sum.elim (fun b => (0,b)) (fun (i,b) => (i.succ,b)))

abbrev Result (E : Type) (n : Nat) := Row E × (Fin n → E) × E

/-- Reuse the copy of each challenge already delivered to the prover.
    Reusing the verifier's input here would deliver every challenge twice. -/
def collect (n : Nat) : (E × Result E n) ⟶ Result E (n+1) :=
  .ret (Sum.elim (fun i => .inr (.inl i)) (Sum.elim
    (fun (i,b) => Fin.cases (.inl b) (fun j => .inr (.inr (.inl (j,b)))) i)
    (fun i => .inr (.inr (.inr i)))))

/-- Only the output of the verifier update releases r. The terminal row
    remains with the prover until the final verifier check. -/
def rounds : (n : Nat) → Inputs E n ⟶ Result E n
  | 0 => .ret (Sum.elim (fun i => .inr (.inl i)) (Sum.elim
      (fun i => Fin.elim0 i.1) (fun i => .inr (.inr (.inl i)))))
  | n+1 =>
    named "round" <|
    program (c, z, claim, challenges) do
      let (fresh, rest) ← split (E := E) n challenges
      let q ← atParty prover (named "message" (compute (message (E := E) n))) (c, z)
      let (next, r) ← atParty verifier (named "update" (compute (advance (E := E)))) (claim, q, fresh)
      let (left, right, received) ← atParty prover (named "foldBoth" (compute (foldBoth (E := E) n))) (c, z, r)
      let result ← rounds n (left, right, next, rest)
      let out ← collect (E := E) n (received, result)
      return out
end Linear
end Constructions.Flock.Plain
