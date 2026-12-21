import security.Proofs.Examples.Outcome

namespace Verity.Example
open Party Protocol

variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)

namespace Chain

/-- The verifier receives one initial commitment. Only the memory
    attester receives the registered store. New private inputs can vary
    with the period. Clocks and network observations arrive at sends. -/
def inputs (r k : Nat) : Inputs
  | verifier => Option (Bits k)
  | .prover => Option (Bits k) × (Nat → Witness r × Memory.Store)
  | attester 0 => Memory.Store × (Nat → Memory.Audit)
  | attester (_+1) => Unit

def supply (i : Nat) : Local (inputs r k)
    (Both (Parties (Option (Bits k)) (Witness r)) Memory.Dev)
  | verifier, root => (root,())
  | .prover, (root,f) => ((root,(f i).1),(f i).2)
  | attester 0, (registered,f) => ((),registered,f i)
  | attester (_+1), _ => ((),())

private def advance (j : Fin 4) : ∀ p, inputs r k p →
    Parties (Option (Declaration k)) Unit p → inputs r k p
  | verifier, _, d => d.map (resultCommitment ·.sent j)
  | .prover, (_,f), (d,_) => (d.map (resultCommitment ·.sent j),f)
  | attester _, x, _ => x

/-- Each invocation changes only the input commitment. It comes from
    the output named by the link, never from a new party input. -/
def compose : List (Fin 4) → Protocol (Obs k) (inputs r k) (Parties (Option (Declaration k)) Unit)
  | [] => (system commit child 2).mapInput (supply 0)
  | j::past =>
    ((compose past).mapWithInput (advance j)).andThen
      ((system commit child 2).mapInput (supply (past.length+1)))

/-- For every common transcript, agreement on the initial commitment
    propagates all the way to the final declaration. No party needs
    the other party's private inputs or the other checks' messages. -/
theorem agreement (links : List (Fin 4)) (reg : Option (Bits k))
    (w : Nat → Witness r × Memory.Store)
    (m : (compose commit child links).order.Messages) :
    let p := compose commit child links
    (p.result .prover (reg,w) (p.order.visible .prover m)).1 =
      p.result verifier reg (p.order.visible verifier m) := by
  induction links with
  | nil => rfl
  | cons j past ih =>
    let q := system commit child 2
    let next := fun d : Option (Declaration k) => q.result verifier (d.map (resultCommitment ·.sent j),())
      (q.order.visible verifier m.2)
    exact congrArg next (ih m.1)

/-- Both memory checks get the same registration in the first period
    and every later one. The attester uses that period's own requests,
    independently of all earlier messages. -/
theorem memory (registered : Memory.Store) (requests : Nat → Memory.Audit) :
    let send := fun i => (system commit child 2).sends (attester 0) ((),registered,requests i)
    let history := fun links => (compose commit child links).sends (attester 0) (registered,requests)
    history [] = send 0 ∧ ∀ j past, (history (j::past)).2 = fun _ => send (past.length+1) :=
  ⟨rfl,fun _ _ => rfl⟩

end Chain

def linked (j : Fin 4) := Chain.compose commit child [j]

theorem linked_iff (j : Fin 4) (reg : Option (Bits k))
    (first second : (system commit child 2).order.Seen verifier) :
    let p := system commit child 2
    (linked commit child j).verify reg (first,second) = true ↔
    p.verify (reg,()) first = true ∧
    p.verify ((p.result verifier (reg,()) first).map (resultCommitment ·.sent j),()) second = true :=
  Bool.and_eq_true_iff

/-- When the earlier product was actually sampled, the two opened values
    agree under a binding hypothesis for just this output. -/
theorem reuse (d : Declaration k) (a b : Bits 1) (m : Bits (2*k)) (v : Fin 6 → Opening r)
    (u : Opening r) (first : selected commit d a m b v)
    (second : (commit u).get = resultCommitment d.sent (index (a 0) (b 0)))
    (binding : Opening.fixes commit (commit u).get u.value) :
    u.value = ((v 0).value && (v 1).value) := by
  obtain ⟨s,hs,h⟩ := first
  obtain ⟨opens,eq⟩ := checked commit s v h
  cases Option.some.inj hs
  have out := opens 5
  exact (binding _ (out.trans second.symm)).symm.trans eq.product

def twoInputs (reg : Option (Bits k)) (w w' : Witness r) : ∀ p, Chain.inputs r k p
  | verifier => reg
  | .prover => (reg, fun i => (if i == 0 then w else w', Memory.data))
  | attester 0 => (Memory.data, fun _ => Memory.audit)
  | attester (_+1) => ()

/-- Run the two periods with independent observations. The caller only
    supplies an initial registration and a public choice of output. -/
def runLinked (j : Fin 4) (reg : Option (Bits k))
    (w w' : Witness r) (s s' : Bits (Schedule.challengeBits (system commit child 2).order)) (f f' : Bits (13*k)) (t t' : Memory.Clocks) : Bool :=
  let p := linked commit child j
  let period := (system commit child 2).order
  p.run (twoInputs reg w w') (Memory.tape f t period s,Memory.tape f' t' period s')

/-- The composed run obtains the next input commitment from the first
    period's actual result, including the case of a missing input. -/
theorem runLinked_play (j : Fin 4) (reg : Option (Bits k))
    (w w' : Witness r) (s s' : Bits (Schedule.challengeBits (system commit child 2).order))
    (f f' : Bits (13*k)) (t t' : Memory.Clocks) :
    let first := observe commit child (senders commit child reg w) s f t
    let next := ((system commit child 2).result verifier (reg,()) first).map (resultCommitment ·.sent j)
    let second := observe commit child (senders commit child next w') s' f' t'
    runLinked commit child j reg w w' s s' f f' t t' =
      (linked commit child j).verify reg (first,second) := by
  intro first next second
  let p := system commit child 2
  let x := twoInputs reg w w'
  let send := fun i => (linked commit child j).sends i (x i)
  let before := fun i => (send i).1
  let after := fun (m : p.order.Messages) i => (send i).2 (p.order.visible i m)
  let play := fun g => p.order.play g (Memory.tape f t p.order s)
  have init : before = senders commit child reg w := by
    funext i
    cases i with
    | attester n => cases n <;> rfl
    | _ => rfl
  have step : after (play (senders commit child reg w)) = senders commit child next w' := by
    funext i
    cases i with
    | attester n => cases n <;> rfl
    | _ => rfl
  change (linked commit child j).verify reg
    (observe commit child before s f t, observe commit child (after (play before)) s' f' t') = _
  rw [init,step]
end Verity.Example
