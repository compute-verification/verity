module

public import Proofs.Properties.Spec.Sound
public import Proofs.Core.Game.InterleaveBridge

/-!
# A list's soundness from an entry's: the simulation

A prover against the list (`Spec.list`) gives a prover against its entry `k` (`ListSim.proverOf`) that runs the list's
run step for step beside the entry's: it plays the list prover and the list verifier's other entries itself, and it
spends every step the entry's verifier does not move in on a message to no one (`Kind.junk`) or a wait (`Kind.low`),
so that the entry's count of messages and waits is the list's at every step and the same devices serve both. The
bytes the list verifier flips for another entry, and those the list prover asks for, are flipped for it, side by side
in one coin (`Flip.split`).

What it has of the list's run is the list's run but for the bytes, run and place of the messages entry `k`'s verifier
sends to no party but itself (`Hidden`), and for what the list verifier's device stores under the ids entry `k` uses
(`Agree`). `Rel` relates a state of the list's game to one of the entry's at which the simulation is that far.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Verity
open scoped ENNReal

/-- A coin of `a + b` bytes is a coin of `a` bytes and an independent one of `b` bytes: the first `a` and the rest. -/
def Flip.split (a b : Nat) : Flip (a + b) ≃ Flip a × Flip b :=
  (Equiv.arrowCongr finSumFinEquiv (Equiv.refl _)).symm.trans (Equiv.sumArrowEquivProdArrow _ _ _)

/-- The first `a` bytes of `bytes`, zero past its end. -/
def front (bytes : ByteArray) (a : Nat) : ByteArray := ⟨Array.ofFn fun i : Fin a => bytes.data[i.val]?.getD 0⟩

/-- The `b` bytes of `bytes` after its first `a`, zero past its end. -/
def back (bytes : ByteArray) (a b : Nat) : ByteArray := ⟨Array.ofFn fun i : Fin b => bytes.data[a + i.val]?.getD 0⟩

/-- **A coin of `a + b` bytes is the product** of a coin of `a` bytes and an independent one of `b` bytes. -/
theorem avg_flip_add (a b : Nat) (f : Flip (a + b) → ℝ≥0∞) :
    Game.avg f = Game.avg fun c₁ : Flip a => Game.avg fun c₂ : Flip b => f ((Flip.split a b).symm (c₁, c₂)) := by
  rw [← Game.avg_prod (fun q : Flip a × Flip b => f ((Flip.split a b).symm q)), Game.avg_equiv]

theorem front_bytes (a b : Nat) (c : Flip (a + b)) : front c.bytes a = ((Flip.split a b) c).1.bytes := by
  simp only [front, Flip.bytes, Flip.split]
  congr 1
  ext i hi₁ hi₂
  · simp
  · have hi : i < a := by simpa using hi₁
    simp [Equiv.sumArrowEquivProdArrow, Equiv.arrowCongr, finSumFinEquiv, show i < a + b by omega]

theorem back_bytes (a b : Nat) (c : Flip (a + b)) : back c.bytes a b = ((Flip.split a b) c).2.bytes := by
  simp only [back, Flip.bytes, Flip.split]
  congr 1
  ext i hi₁ hi₂
  · simp
  · simp [Equiv.sumArrowEquivProdArrow, Equiv.arrowCongr, finSumFinEquiv]

/-- Each entry of a list at its parameters and statement, in order. -/
def entries : (specs : List Spec) → Specs.Params specs → Specs.Statement specs →
    List ((S : Spec) × S.Params × S.Statement)
  | [], _, _ => []
  | S :: rest, (pp, pps), (x, xs) => ⟨S, pp, x⟩ :: entries rest pps xs

/-- The move of the list verifier's walk in the entry `E` at place `j`, on what the verifier holds of the list's run. -/
def entryMove (E : (S : Spec) × S.Params × S.Statement) (j : Nat) (held : Log) (d : Device) : Move :=
  if E.1.parties.contains .verifier then build E.1 E.2.1 .verifier E.2.2 () (held.inside j) d else .done none

/-- The walk goes on past an entry whose move is this. -/
def passes : Move → Bool
  | .done _ | .wait _ _ => true
  | _ => false

/-- A move that the step can make: a message, a bit or an abort. -/
def real : Move → Bool
  | .send .. | .output .. | .abort .. => true
  | _ => false

/-- The first entry, by place, whose move the walk does not go on past. -/
def firstAt (moves : List (Nat × Move)) : Option (Nat × Move) := moves.find? fun (_, m) => !passes m

/-- The first move, by place, that the walk does not go on past, as a move of the list. -/
def ahead (moves : List (Nat × Move)) : Option Move := (firstAt moves).map fun (j, m) => m.under j

/-- A move of the list in entry `k`, as the entry's. -/
def strip : Move → Move
  | .send (_ :: run) place receivers bytes spec program kept => .send run place receivers bytes spec program kept
  | .output (_ :: run) place result => .output run place result
  | .abort (_ :: run) place reason => .abort run place reason
  | m => m

/-- The move is in a run inside entry `k` of the list. -/
def inEntry (k : Nat) : Move → Bool
  | .send (j :: _) .. | .output (j :: _) .. | .abort (j :: _) .. => j == k
  | _ => false

/-- The move comes before every move inside entry `k`: its position is before `k`'s, or is `k`'s own. -/
def beats (k : Nat) (m : Move) : Bool :=
  match m.position with
  | j :: rest => j < k || (j == k && rest.isEmpty)
  | [] => false

/-- The message the prover against an entry spends a step on: to no one, ahead of every other move. -/
def junk : Move := .send [] 0 [] .empty "" none false

/-- The bytes of a message entry `k`'s verifier sends to no party but itself, which the prover against `k` does not
hold. -/
def Hidden (k : Nat) (e : Entry) : Prop := e.run.head? = some k ∧ e.sender = .verifier ∧ Party.prover ∉ e.receivers

/-- What party `p`'s device stores under `id` in the run, the newest first. -/
def lookup (kept : List (Party × String × ByteArray)) (p : Party) (id : String) : Option ByteArray :=
  (kept.find? fun k => k.1 == p && k.2.1 == id).map (·.2.2)

section Sim

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover)

/-- The moves of the list verifier's walk in each entry at `σ` with the randomness `r`, where entry `k`'s is `mk`. -/
def movesWith (σ : State) (r : Nat → Option ByteArray) (mk : Move) : List (Nat × Move) :=
  (entries specs pp x).zipIdx.map fun (E, j) =>
    (j, if j = k then mk else entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r))

/-- The list verifier's move at `σ` with the randomness `r`, where entry `k`'s is `mk`: the first entry's that the walk
does not go on past, and else a wait. -/
def verifierMove (σ : State) (r : Nat → Option ByteArray) (mk : Move) : Move :=
  (ahead (movesWith specs pp x k device σ r mk)).getD (.wait (some 0) [])

/-- The list verifier moves in an entry before `k` at `σ`. -/
def below (σ : State) : Bool :=
  match firstAt (movesWith specs pp x k device σ (fun _ => none) (.wait none [])) with
  | some (j, _) => decide (j < k)
  | none => false

/-- How the prover against entry `k` spends a step: on the list prover's move in `k` (`forward`), on a message to no
one ahead of entry `k`'s verifier (`junk`), or on a wait behind it (`low`). -/
inductive Kind where
  | forward
  | junk
  | low
  deriving DecidableEq

/-- What the prover against entry `k` does at a step of the list's run: the list prover's turn, how it spends the
step, and how many bytes the list verifier flips in another entry there. -/
structure Plan where
  turn : Turn
  kind : Kind
  need : Nat

/-- The prover against entry `k`'s plan at the list's state `σ`. -/
def plan (σ : State) : Plan :=
  let turn := P (seenAt device σ :: σ.seen)
  let m := turn.move
  let early := below specs pp x k device σ
  let kind :=
    if real m && inEntry k m && (turn.first || !early) then Kind.forward
    else if early || (real m && (turn.first || beats k m)) then Kind.junk
    else Kind.low
  let need := match verifierMove specs pp x k device σ (fun _ => none) (.wait none []) with
    | .flip n => n
    | _ => 0
  ⟨turn, kind, need⟩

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
  flip := p.need + p.turn.flip
  arrival := p.turn.arrival
  observed := p.turn.observed
  program := p.turn.program

/-- The list's step at `σ` as the prover against entry `k` has it, where entry `k`'s verifier does not move and the
list verifier's randomness is `r`. -/
def listStep (σ : State) (turn : Turn) (r : Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σ turn) turn.first
    [(.verifier, verifierMove specs pp x k device σ r (.wait none [])), (.prover, turn.move)] σ.run

/-- The list's run after a step at `σ` in which the entry's run, where the prover against entry `k` had `prev` and has
`now`, made the message `e` with no bytes the prover holds, or where it holds them, `now`'s newest. -/
def entryStep (σ : State) (p : Plan) (prev now : Seen) : Run :=
  let t := prev.messages + prev.waits
  match (if now.held.size = prev.held.size + 1 then now.held.back? else none) with
  | some e =>
    let kept := match p.kind, p.turn.move with
      | .forward, .send _ _ _ _ spec _ true => if e.sender = .prover then (.prover, spec, e.bytes) :: σ.run.kept
                                               else σ.run.kept
      | _, _ => σ.run.kept
    { σ.run with log := σ.run.log.push { e with run := k :: e.run, time := t }, kept }
  | none => { σ.run with log := σ.run.log.push ⟨[k], 0, .verifier, [], .empty, t⟩ }

/-- **The list's state after a step**, as the prover against entry `k` has it: from `σ` and its plan `p` there, where
it had `prev` of the entry's run at the step and has `now` after it. Where its step was its own message to no one or
the entry's run waited, the list's step is the one the list's turn makes with entry `k`'s verifier not moving; else it
is the entry's message. The list prover's bytes are `now`'s after the list verifier's. -/
def advance (σ : State) (p : Plan) (prev now : Seen) : State :=
  let r : Nat → Option ByteArray := fun n => if n = p.need then some (front now.coins p.need) else none
  let ran := now.messages = prev.messages + 1 ∧ p.kind ≠ .junk
  let run := if ran then entryStep k σ p prev now
    else match listStep specs pp x k device σ p.turn r with
      | .inl run | .inr run => run
  { run
    arrival := fun t q => if t = σ.run.log.size + σ.run.waits then p.turn.arrival q else σ.arrival t q
    seen := seenAt device σ :: σ.seen
    coins := back now.coins p.need p.turn.flip }

/-- The list's state the prover against entry `k` has from what it had of the entry's run at each of its turns, the
newest first. -/
def replay : List Seen → State
  | [] | [_] => {}
  | now :: prev :: rest =>
    let σ := replay (prev :: rest)
    advance specs pp x k device σ (plan specs pp x k device P σ) prev now

/-- **The prover against entry `k`** that a list prover `P` gives. -/
def proverOf : Prover := fun seen => turnOf (plan specs pp x k device P (replay specs pp x k device P seen))

end Sim

/-- Two states of the list's game agree but for what entry `k`'s verifier does not show the prover: the bytes, run and
place of its messages to no party but itself, and what its device stores under an id entry `k` uses (`uses`). -/
structure Agree (k : Nat) (uses : String → Prop) (σ τ : State) : Prop where
  log : List.Forall₂ (fun e e' => e = e' ∨ (Hidden k e ∧ Hidden k e' ∧ e.time = e'.time)) σ.run.log.toList
    τ.run.log.toList
  waits : σ.run.waits = τ.run.waits
  kept : ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup σ.run.kept p id = lookup τ.run.kept p id
  arrival : σ.arrival = τ.arrival
  seen : σ.seen = τ.seen
  coins : σ.coins = τ.coins

/-- **The simulation that far**: the list's state `σL` and the entry's `σS`. The entry's run is entry `k`'s of the
list's but for messages the prover sends to no other party; the two have had as many messages and waits; entry `k`'s
verifier's device stores the same under each id it uses, and gets the prover's messages when the list's does; and what
the prover against entry `k` has of the entry's run gives a state that agrees with the list's. -/
structure Rel (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (uses : String → Prop) (device : Party → Nat → Device) (P : Prover) (σL σS : State) : Prop where
  shared : shared σS.run.log = shared (σL.run.log.inside k)
  count : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits
  kept : ∀ id, uses id → lookup σS.run.kept .verifier id = lookup σL.run.kept .verifier id
  arrival : ∀ t, σS.arrival t .verifier = σL.arrival t .verifier
  replay : Agree k uses (replay specs pp x k device P (seenAt device σS :: σS.seen)) σL

end Core.Spec.ListSim
