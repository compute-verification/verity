module

public import verity.protocols.Dataflow
public import verity.protocols.Encoding

/-! Flock's interaction as a Core graph. The two parties alternate. The
    coins of a turn depend on the turn before it, so they are released only
    after the reply they answer has arrived. A reply depends on every earlier
    message of this interaction and on the messages its parent shows it, so
    a prover remembers all it has observed here, and nothing of a sibling
    protocol or of a later turn. The verdict reads every message.
    The replies and the coins come from Core's provider, one request per
    position, so no answer is shared between two turns. Every run is the
    execution of the graph (`Rounds.Protocol.interact`). -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument
open Rounds

inductive Ask : Inputs where
  /-- the prover's message at this position -/
  | reply (position : Nat) : Ask "prover" Rounds.Message
  /-- the verifier's coins at this position -/
  | coins (position : Nat) : Ask "verifier" Rounds.Message

inductive Turn where
  | reply
  /-- coins of exactly this many bits -/
  | coins (bits : Nat)
  deriving Repr, BEq

def before : Nat → List Nat
  | 0 => []
  | i+1 => [i]

theorem before_lt {i j : Nat} (h : j ∈ before i) : j < i := by
  cases i <;> simp_all [before]

/-- The earlier positions turn i of an interaction that starts at `start`
    reads. `seen` are the parent's messages the prover has observed. -/
def Turn.reads (seen : List Nat) (start i : Nat) : Turn → List Nat
  | .reply => seen ++ List.range' start i
  | .coins _ => before (start+i)

/-- Turn i's action. The request names its position. -/
def Turn.action (start i : Nat) {k : Nat} : Turn → Action Ask k
  | .reply => ⟨"prover", .ask (.reply (start+i)), fun m _ => some m⟩
  | .coins bits => ⟨"verifier", .ask (.coins (start+i)), fun c _ => if c.length = bits then some c else none⟩

theorem Turn.reads_lt {seen : List Nat} {start : Nat} (earlier : ∀ a ∈ seen, a < start) (i : Nat) (t : Turn) :
    ∀ j ∈ t.reads seen start i, j < start + i := by
  intro j hj
  cases t with
  | coins => exact before_lt hj
  | reply =>
    rcases List.mem_append.mp hj with old | own
    · exact Nat.lt_of_lt_of_le (earlier j old) (Nat.le_add_right _ _)
    · have := List.mem_range'_1.mp own; omega

/-- One action that reads the listed earlier results, then the rest. -/
def readAt {I : Inputs} {k : Nat} {O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Action I deps.length) (rest : Dataflow (Instruction (Action I) WireFn) (Fin (k+1)) O) :
    Dataflow (Instruction (Action I) WireFn) (Fin k) O :=
  .step a ⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩ rest

/-- The turns at positions start+i, start+i+1, …, then `close` on all the
    messages. The first coins wait for the message just before them. -/
def turnsFrom (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) :
    (i : Nat) → List Turn → ((k : Nat) → Dataflow (Instruction (Action Ask) WireFn) (Fin k) Unit) →
      Dataflow (Instruction (Action Ask) WireFn) (Fin (start+i)) Unit
  | i, [], close => close (start+i)
  | i, t :: ts, close =>
    readAt (t.reads seen start i) (t.reads_lt earlier i) (t.action start i)
      (turnsFrom seen start earlier (i+1) ts close)

/-- One verdict over every earlier message. It is the graph's result. -/
def closing (check : List Rounds.Message → Bool) (k : Nat) : Dataflow (Instruction (Action Ask) WireFn) (Fin k) Unit :=
  readAt (List.range k) (fun _ h => List.mem_range.mp h) (.test "verifier" check) (.ret fun _ => Fin.last k)

/-- The wires of the next scope: the earlier ones, then the new result. -/
def wired {S : Type} {k : Nat} (w : Fin k → S) (j : Fin (k+1)) : S ⊕ Unit :=
  if h : j.val < k then .inl (w ⟨j.val,h⟩) else .inr ()

/-- `readAt` in any scope: `w` names the earlier results there. -/
def readWired {I : Inputs} {k : Nat} {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Action I deps.length) (w : Fin k → S) (rest : Dataflow (Instruction (Action I) WireFn) (S ⊕ Unit) O) :
    Dataflow (Instruction (Action I) WireFn) S O :=
  let args : Vector (Fin k) deps.length := ⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩
  .letOp (.action a) (fun j => w (args.get j)) rest

/-- `turnsFrom` closed by `closing check`, as the same graph built with
    each wire named once: a wire read costs its depth, where a chain of
    `step`s renames the whole continuation at every step. -/
def turnsWired (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) (check : List Rounds.Message → Bool) :
    (i : Nat) → {S : Type} → (Fin (start+i) → S) → List Turn → Dataflow (Instruction (Action Ask) WireFn) S Unit
  | i, _, w, [] =>
    readWired (List.range (start+i)) (fun _ h => List.mem_range.mp h) (.test "verifier" check) w (.ret fun _ => .inr ())
  | i, _, w, t :: ts =>
    readWired (t.reads seen start i) (t.reads_lt earlier i) (t.action start i) w
      (turnsWired seen start earlier check (i+1) (wired w) ts)

/-- The turns, then one verdict over all their messages. -/
def graphOf (turns : List Turn) (check : List Rounds.Message → Bool) : Protocol Ask 0 :=
  turnsWired [] 0 (fun _ h => nomatch h) check 0 (fun j => j) turns

/-- Byte strings travel least significant bit first, as Core encodes them. -/
def ofBytes (b : ByteArray) : Rounds.Message := List.ofFn (Bits.ofBytes b)

/-- None unless the message is a whole number of bytes. -/
def toBytes (m : Rounds.Message) : Option ByteArray :=
  let bits := m.toArray
  if bits.size % 8 = 0 then some (Bits.toBytes (n := bits.size) fun i => bits[i]) else none

end Verity.Flock.Argument
