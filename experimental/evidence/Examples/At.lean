import verity.protocols.Composition

/- One period. A local expression is available to a particular party from
   a particular round onward. Only communications enter the schedule. -/
set_option autoImplicit false
namespace Exchange.Examples
open Verity (Bits Message)

structure At (p : Party) (α : Type) where
  private mk ::
  ready : Nat
  private body : Expr α

variable {p : Party} {I : Inputs} {α β : Type} {n : Nat}

instance : Applicative (At p) where
  pure x := ⟨0, pure x⟩
  map f x := ⟨x.ready, f <$> x.body⟩
  seq f x :=
    let a := x ()
    ⟨max f.ready a.ready, f.body <*> a.body⟩

/-- Wait for the indicated round without reading the preceding payload. -/
def At.after (x : At p α) (prior : At p β) : At p α :=
  ⟨max x.ready prior.ready, x.body⟩

private def schedule (t : Nat) (emit : Script I (Expr (Bits n))) : Script I (Expr (Bits n)) := do
  let stop := (← get).rounds
  modify fun s => {s with rounds := t}
  let x ← emit
  modify fun s => {s with rounds := max stop s.rounds}
  return x

/-- The sender supplies its local input at the time of sending. -/
def send? (q : Party) (f : At p (I p → Option (Bits n))) : Script I (At q (Bits n)) := do
  let x ← schedule f.ready (message? p [q] f.body)
  return ⟨f.ready + 1, x⟩

def send (q : Party) (f : At p (I p → Message n)) : Script I (At q (Bits n)) :=
  send? q ((fun g x => some (g x).get) <$> f)

/-- The runtime supplies a fresh input for each such send. Both parties
    can refer to that message once the round has closed. -/
def sendFresh (q : Party) (n : Nat) (after : At p α) :
    Script I (At p (Bits n) × At q (Bits n)) := do
  let x ← schedule after.ready (challenge p [q] n)
  return (⟨after.ready + 1, x⟩, ⟨after.ready + 1, x⟩)

def compile (protocol : Script I (At verifier Bool)) : Protocol I verifier :=
  build do
    let verdict ← protocol
    check ((fun b _ => b) <$> verdict.body)

/-- A protocol starting with a deterministic, fixed-width message from
    the prover to the verifier. Any blinding coins are explicit inputs. -/
structure FirstMessage (I : Inputs) (n : Nat) where
  emit : I prover → Message n
  rest : At verifier (Bits n) → Script I (At verifier Bool)

def FirstMessage.run (a : FirstMessage I n) : Script I (At verifier Bool) := do
  a.rest (← send (p := prover) verifier (pure a.emit))

def both (a b : Script I (At verifier Bool)) : Script I (At verifier Bool) := do
  let x ← a
  let y ← b
  return (· && ·) <$> x <*> y

/-- Lean looks for a proof at the call site. Compare the two expressions
    without unfolding arithmetic. Keep both sends if no proof is found. -/
def shareFirst (a b : FirstMessage I n)
    (same : Option (PLift (a.emit = b.emit)) := by
      first
      | refine some ⟨?_⟩
        with_reducible rfl
      | exact none) : Script I (At verifier Bool) :=
  match same with
  | none => both a.run b.run
  | some _ => do
    let x ← send (p := prover) verifier (pure a.emit)
    both (a.rest x) (b.rest x)

namespace Composition
variable {S : Type} {m : Nat}

def spot (firstBits secondBits : Nat) (roots : At verifier α)
    (commit : Bits firstBits → I prover → Message m)
    (select : α → Bits firstBits → Bits m → Bits secondBits → S)
    (base : At verifier S → At prover (Bits firstBits) → At prover (Bits secondBits) →
      Script I (At verifier Bool)) : Script I (At verifier Bool) := do
  let (i, stageOne) ← sendFresh prover firstBits roots
  let middle ← send verifier (commit <$> stageOne)
  let (j, stageTwo) ← sendFresh prover secondBits middle
  base (select <$> roots <*> i <*> middle <*> j) stageOne stageTwo

def pouw (saltBits sampleBits : Nat) (roots : At verifier α)
    (commit : Bits saltBits → I prover → Message m)
    (reveal : Bits saltBits → Bits sampleBits → I prover → Message n)
    (verify : α → Bits saltBits → Bits m → Bits sampleBits → Bits n → Bool) :
    Script I (At verifier Bool) := do
  let (s, salt) ← sendFresh prover saltBits roots
  let products ← send verifier (commit <$> salt)
  let (i, sample) ← sendFresh prover sampleBits products
  let opening ← send verifier (reveal <$> salt <*> sample)
  return verify <$> roots <*> s <*> products <*> i <*> opening

end Composition
end Exchange.Examples
