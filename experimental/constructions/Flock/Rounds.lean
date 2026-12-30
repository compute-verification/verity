module

public import verity.protocols.Dataflow
public import verity.protocols.Encoding

/-! Flock's interaction as a Core graph. The two parties alternate. The
    coins of a turn depend on every message before it, so they are released
    only after all of those have arrived. A reply depends on every earlier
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

/-- The earlier positions turn i of an interaction that starts at `start`
    reads. `seen` are the parent's messages the prover has observed. -/
def Turn.reads (seen : List Nat) (start i : Nat) (_ : Turn) : List Nat := seen ++ List.range' start i

/-- Turn i's action. The request names its position. -/
def Turn.action (start i : Nat) {k : Nat} : Turn → Local Ask k
  | .reply => .ofFn "prover" (.ask (.reply (start+i))) fun m _ => some m
  | .coins bits => .issue "verifier" (.coins (start+i),bits)

theorem Turn.reads_lt {seen : List Nat} {start : Nat} (earlier : ∀ a ∈ seen, a < start) (i : Nat) (t : Turn) :
    ∀ j ∈ t.reads seen start i, j < start + i := by
  intro j hj
  rcases List.mem_append.mp hj with old | own
  · exact Nat.lt_of_lt_of_le (earlier j old) (Nat.le_add_right _ _)
  · have := List.mem_range'_1.mp own; omega

/-- One action that reads the listed earlier results, then the rest. -/
def readAt {I : Inputs} {k : Nat} {O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (rest : Protocol (Local I) (Fin (k+1)) O) :
    Protocol (Local I) (Fin k) O :=
  .step a ⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩ rest

/-- The turns at positions start+i, start+i+1, …, then `close` on all the
    messages. -/
def turnsFrom (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) :
    (i : Nat) → List Turn → ((k : Nat) → Protocol (Local Ask) (Fin k) Unit) →
      Protocol (Local Ask) (Fin (start+i)) Unit
  | i, [], close => close (start+i)
  | i, t :: ts, close =>
    readAt (t.reads seen start i) (t.reads_lt earlier i) (t.action start i)
      (turnsFrom seen start earlier (i+1) ts close)

/-- One verdict over every earlier message. It is the graph's result. -/
def closing (check : List Rounds.Message → Bool) (k : Nat) : Protocol (Local Ask) (Fin k) Unit :=
  readAt (List.range k) (fun _ h => List.mem_range.mp h) (.test "verifier" check) (.ret fun _ => Fin.last k)

/-- The wires of the next scope: the earlier ones, then the new result. -/
def wired {S : Type} {k : Nat} (w : Fin k → S) (j : Fin (k+1)) : S ⊕ Unit :=
  if h : j.val < k then .inl (w ⟨j.val,h⟩) else .inr ()

/-- `readAt` in any scope: `w` names the earlier results there. -/
def readWired {I : Inputs} {k : Nat} {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (w : Fin k → S) (rest : Protocol (Local I) (S ⊕ Unit) O) :
    Protocol (Local I) S O :=
  let args : Vector (Fin k) deps.length := ⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩
  .letOp (.action a) (fun j => w (args.get j)) rest

/-- `turnsFrom` closed by `closing check`, as the same graph built with
    each wire named once: a wire read costs its depth, where a chain of
    `step`s renames the whole continuation at every step. -/
def turnsWired (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) (check : List Rounds.Message → Bool) :
    (i : Nat) → {S : Type} → (Fin (start+i) → S) → List Turn → Protocol (Local Ask) S Unit
  | i, _, w, [] =>
    readWired (List.range (start+i)) (fun _ h => List.mem_range.mp h) (.test "verifier" check) w (.ret fun _ => .inr ())
  | i, _, w, t :: ts =>
    readWired (t.reads seen start i) (t.reads_lt earlier i) (t.action start i) w
      (turnsWired seen start earlier check (i+1) (wired w) ts)

/-- `conversation` in any scope: `w` names the n wires so far, and
    `position` is the next turn's. -/
def converse {k : Nat} : (position : Nat) → {n : Nat} → {S : Type} → (Fin n → S) → (turns : List Turn) →
    n + turns.length = k → Protocol (Send Ask "prover" "verifier") S (Fin k)
  | _, _, _, w, [], size => .ret (w ∘ Fin.cast size.symm)
  | i, _, _, w, .reply :: ts, size =>
    .letOp (.action (.prover i (.reply i) fun m _ => some m)) w
      (converse (i+1) (wired w) ts (by simp at size; omega))
  | i, _, _, w, .coins bits :: ts, size =>
    .letOp (.action (.verifier (.coins i,bits))) w
      (converse (i+1) (wired w) ts (by simp at size; omega))

/-- **Flock's interaction**, after n messages, its turns at positions
    `first`, `first+1`, …. Every turn reads every message before it, so
    coins are released only after all of them have arrived. The results
    are the n messages, then one per turn. The position names a turn's
    request and labels a reply.
    Its closing decides what a reply of a wrong width does. `Protocol.live`
    keeps the native format: the reply arrives and the verdict refuses it.
    `Protocol.fixed` declares each width, so the reply is absent, and so
    is the verdict. -/
def conversation (n first : Nat) (turns : List Turn) :
    Protocol (Send Ask "prover" "verifier") (Fin n) (Fin (n + turns.length)) :=
  converse first id turns rfl

/-- The turns, then one verdict over all their messages. -/
def graphOf (turns : List Turn) (check : List Rounds.Message → Bool) : Protocol (Local Ask) (Fin 0) Unit :=
  Protocol.live (conversation 0 0 turns) check

/-- Byte strings travel least significant bit first, as Core encodes them. -/
def ofBytes (b : ByteArray) : Rounds.Message := List.ofFn (Bits.ofBytes b)

/-- None unless the message is a whole number of bytes. -/
def toBytes (m : Rounds.Message) : Option ByteArray :=
  let bits := m.toArray
  if bits.size % 8 = 0 then some (Bits.toBytes (n := bits.size) fun i => bits[i]) else none

end Verity.Flock.Argument
