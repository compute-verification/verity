module

public import Proofs.Properties.Spec.ListPerm

/-!
# A list's soundness from an entry's where entries have attesters: the simulation

The simulation of `AllSim` for a list whose entries have attesters. A prover against the list gives a prover against
its entry `k` (`AllWith.proverOf`) that runs the list's run beside the entry's: it plays the list prover and every
honest party of the list (`honest`) outside entry `k` itself, each on its own device, and an attester on what the list
prover names it observes. It spends a turn on the list prover's move inside entry `k` (`Kind.forward`), on a message
to no one ahead of every move (`Kind.junk`) where some move outside entry `k` comes first, and on a wait (`Kind.low`)
where a move inside entry `k` may.

The bytes each honest party flips outside entry `k`, and those the list prover asks for, are flipped for it in one coin,
side by side in the order of `honest` (`randOf`). What it has of the list's run is the list's run but for the messages
inside entry `k` that the prover neither sends nor receives (`Hidden`) and for what entry `k`'s honest parties' devices
store under the ids entry `k` uses (`Agree`).
-/

@[expose] public section

namespace Core.Spec.AllWith

open Verity AllSim

/-- Party `q`'s algorithm in the entry `E`, where an attester observes what `o` names. -/
def honestAlg (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) : Party → Algorithm
  | .verifier => build E.1 E.2.1 .verifier E.2.2 ()
  | .attester n => build E.1 E.2.1 (.attester n) E.2.2 (o n)
  | .prover => fun _ _ => .done none

/-- The move of party `q`'s walk in the entry `E` at place `j`, on what `q` holds of the list's run. -/
def entryMoveOf (q : Party) (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) (j : Nat) (held : Log)
    (d : Capabilities) : Move :=
  if E.1.parties.contains q then honestAlg E o q (held.inside j) d else .done none

/-- The list's honest parties: its parties but the prover, none twice. -/
def honest (specs : List Spec) : List Party := (Spec.all specs).parties.filter (· != .prover)

/-- A message inside entry `k` that the prover against entry `k` does not hold: the prover neither sends nor receives
it. -/
def Hidden (k : Nat) (e : Entry) : Prop := e.run.head? = some k ∧ e.sender ≠ .prover ∧ Party.prover ∉ e.receivers

/-- The randomness of each party of `qs`, where `need q` bytes of `coins` from `off` on are `q`'s, side by side in the
order of `qs`; none for a party not in `qs`. -/
def randOf (need : Party → Nat) (coins : ByteArray) : List Party → Nat → Party → Nat → Option ByteArray
  | [], _ => fun _ _ => none
  | q :: qs, off => fun p n =>
    if p = q then (if n = need q then some (back coins off (need q)) else none)
    else randOf need coins qs (off + need q) p n

section Sim

variable (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (k : Nat)
  (device : Party → Nat → Capabilities) (P : Prover)

/-- The moves of party `q`'s walk in each entry at `σ`, where an attester observes `o`, with the randomness `r`, and
where entry `k`'s is `mk`. -/
def movesOf (q : Party) (σ : State) (o : String → ByteArray) (r : Nat → Option ByteArray) (mk : Move) :
    List (Nat × Move) :=
  (entries specs pp x).zipIdx.map fun (E, j) =>
    (j, if j = k then mk else entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r))

/-- Party `q`'s move in the list at `σ`, where entry `k`'s is `mk`: the first entry's that its walk does not go on
past, and else a wait. -/
def partyMove (q : Party) (σ : State) (o : String → ByteArray) (r : Nat → Option ByteArray) (mk : Move) : Move :=
  (ahead (movesOf specs pp x k device q σ o r mk)).getD (.wait (some 0) [])

/-- Party `q` moves in an entry before `k` at `σ`. -/
def belowOf (q : Party) (σ : State) (o : String → ByteArray) : Bool :=
  match firstAt (movesOf specs pp x k device q σ o (fun _ => none) (.wait none [])) with
  | some (j, _) => decide (j < k)
  | none => false

/-- How many bytes party `q` flips outside entry `k` at `σ`. -/
def needOf (σ : State) (o : String → ByteArray) (q : Party) : Nat :=
  match partyMove specs pp x k device q σ o (fun _ => none) (.wait none []) with
  | .flip n => n
  | _ => 0

/-- What the prover against entry `k` does at a turn of the list's run: the list prover's turn, how it spends the
turn, and how many bytes each honest party flips outside entry `k` there. -/
structure Plan where
  turn : Turn
  kind : Kind
  need : Party → Nat

/-- The plan's turn and kind as `entryStep` reads them. -/
def Plan.toAllSim (p : Plan) : AllSim.Plan := ⟨p.turn, p.kind, 0⟩

/-- How many bytes every honest party flips outside entry `k` where its plan is `p`. -/
def Plan.needs (p : Plan) : Nat := ((honest specs).map p.need).sum

/-- The prover against entry `k`'s plan at the list's state `σ`. -/
def plan (σ : State) : Plan :=
  let turn := P (seenAt device σ :: σ.seen)
  let m := turn.move
  let early := (honest specs).any fun q => belowOf specs pp x k device q σ turn.observed
  let kind :=
    if real m && inEntry k m && (turn.first || !early) then Kind.forward
    else if early || (real m && (turn.first || beats k m)) then Kind.junk
    else Kind.low
  ⟨turn, kind, needOf specs pp x k device σ turn.observed⟩

/-- The turn the prover against entry `k` sends where its plan is `p`. -/
def turnOf (p : Plan) : Turn where
  move := match p.kind with
    | .forward => strip p.turn.move
    | .junk => junk
    | .low => .wait (some 0) []
  first := match p.kind with
    | .forward => p.turn.first
    | .junk => true
    | .low => false
  flip := p.needs specs + p.turn.flip
  arrival := p.turn.arrival
  observed := p.turn.observed
  program := p.turn.program

/-- The list's step at `σ` as the prover against entry `k` has it, where no move inside entry `k` is made and each
honest party's randomness is `r`. -/
def allStep (σ : State) (turn : Turn) (r : Party → Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σ turn) turn.first
    ((honest specs).map (fun q => (q, partyMove specs pp x k device q σ turn.observed (r q) (.wait none []))) ++
      [(.prover, turn.move)]) σ.run

/-- **The list's state after a step**, as the prover against entry `k` has it: from `σ` and its plan `p` there, where
it had `prev` of the entry's run at the step and has `now` after it. Where its turn was its own message to no one or
the entry's run waited, the list's step is the one `allStep` makes; else it is the entry's message (`entryStep`). -/
def advance (σ : State) (p : Plan) (prev now : Seen) : State :=
  let r := randOf p.need now.coins (honest specs) 0
  let ran := now.messages = prev.messages + 1 ∧ p.kind ≠ .junk
  let run := if ran then entryStep k σ p.toAllSim prev now
    else match allStep specs pp x k device σ p.turn r with
      | .inl run | .inr run => run
  { run
    arrival := fun t q => if t = σ.run.log.size + σ.run.waits then p.turn.arrival q else σ.arrival t q
    seen := seenAt device σ :: σ.seen
    coins := back now.coins (p.needs specs) p.turn.flip }

/-- The list's state the prover against entry `k` has from what it had of the entry's run at each of its turns, the
newest first. -/
def replay : List Seen → State
  | [] | [_] => {}
  | now :: prev :: rest =>
    let σ := replay (prev :: rest)
    advance specs pp x k device σ (plan specs pp x k device P σ) prev now

/-- **The prover against entry `k`** that a list prover `P` gives. -/
def proverOf : Prover := fun seen => turnOf specs (plan specs pp x k device P (replay specs pp x k device P seen))

end Sim

/-- Two states of the list's game agree but for what the prover against entry `k` is not shown: the bytes, run, place,
sender and receivers of the messages inside entry `k` that the prover neither sends nor receives, and what the
devices of the parties `inK` store under an id entry `k` uses (`uses`). -/
structure Agree (k : Nat) (inK : Party → Prop) (uses : String → Prop) (σ τ : State) : Prop where
  log : List.Forall₂ (fun e e' => e = e' ∨ (Hidden k e ∧ Hidden k e' ∧ e.time = e'.time)) σ.run.log.toList
    τ.run.log.toList
  waits : σ.run.waits = τ.run.waits
  kept : ∀ p id, ¬ (inK p ∧ uses id) → lookup σ.run.kept p id = lookup τ.run.kept p id
  arrival : σ.arrival = τ.arrival
  seen : σ.seen = τ.seen
  coins : σ.coins = τ.coins

/-- **The simulation that far**: the list's state `σL` and the entry's `σS`, where entry `k` is `S`. The entry's run is
entry `k`'s of the list's but for messages the prover sends to no other party; the two have had as many messages and
waits; each honest party of `S` stores the same under each id `S` uses, and gets the prover's messages when the list's
does; and what the prover against entry `k` has of the entry's run gives a state that agrees with the list's. -/
structure Rel (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (k : Nat)
    (S : Spec) (uses : String → Prop) (device : Party → Nat → Capabilities) (P : Prover) (σL σS : State) : Prop where
  shared : shared σS.run.log = shared (σL.run.log.inside k)
  count : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits
  kept : ∀ q ∈ S.parties, q ≠ .prover → ∀ id, uses id → lookup σS.run.kept q id = lookup σL.run.kept q id
  arrival : ∀ q ∈ S.parties, q ≠ .prover → ∀ t, σS.arrival t q = σL.arrival t q
  replay : Agree k (fun q => q ∈ S.parties ∧ q ≠ .prover) uses
    (replay specs pp x k device P (seenAt device σS :: σS.seen)) σL

end Core.Spec.AllWith
