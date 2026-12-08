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

end Sim

end Core.Spec.ListSim
