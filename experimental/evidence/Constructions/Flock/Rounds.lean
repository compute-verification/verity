import security.Proofs.Interact
import verity.protocols.Encoding

/-! Flock's interaction as Core rounds. The two parties alternate. The
    coins of a turn depend on the turn before it, so they are released only
    after the reply they answer has arrived. A reply depends on every earlier
    message of this interaction and on the messages its parent shows it, so
    a prover remembers all it has observed here, and nothing of a sibling
    protocol or of a later turn. The verdict reads every message.
    The replies and the coins come from Core's provider, one request per
    position, so no answer is shared between two turns. Every run is Core's
    `Protocol.interact`. -/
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

/-- Turn i of an interaction that starts at `start`. `seen` are the
    parent's messages the prover has observed. -/
def Turn.round (seen : List Nat) (start i : Nat) : Turn → Round Ask
  | .reply => ⟨"prover", seen ++ List.range' start i, .ask (.reply (start+i)), fun m _ => some m, false⟩
  | .coins bits => ⟨"verifier", before (start+i), .ask (.coins (start+i)),
      fun c _ => if c.length = bits then some c else none, false⟩

/-- The turns at positions start, start+1, …. The first coins wait for the
    message just before start. -/
def interactionFrom (seen : List Nat) (start : Nat) (turns : List Turn) : Protocol Ask :=
  turns.zipIdx.map fun (t,i) => t.round seen start i

def interaction (turns : List Turn) : Protocol Ask := interactionFrom [] 0 turns

/-- The turns, then one verdict over all their messages. -/
def argument (turns : List Turn) (check : List Rounds.Message → Bool) : Protocol Ask :=
  interaction turns ++ [verdict "verifier" (List.range turns.length) check]

section Laws
variable {I : Inputs} {turns : List Turn} {check : List Rounds.Message → Bool}

theorem before_lt {i j : Nat} (h : j ∈ before i) : j < i := by
  cases i <;> simp_all [before]

theorem interaction_length (seen : List Nat) (start : Nat) :
    (interactionFrom seen start turns).length = turns.length := by
  simp [interactionFrom]

/-- Turns that start at `start`, after that many earlier messages. -/
theorem interaction_valid (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) :
    (interactionFrom seen start turns).valid start = true := by
  apply List.all_eq_true.mpr
  rintro ⟨r,i⟩ mem
  rw [List.mem_zipIdx_iff_getElem?] at mem
  simp only [interactionFrom, List.getElem?_map, List.getElem?_zipIdx, Nat.zero_add] at mem
  obtain ⟨⟨t,k⟩,found,rfl⟩ := Option.map_eq_some_iff.mp mem
  obtain ⟨-,-,rfl⟩ : ∃ x, turns[i]? = some x ∧ k = i := by
    cases at_ : turns[i]? <;> simp_all
  apply List.all_eq_true.mpr
  intro j hj
  cases t with
  | coins => exact decide_eq_true (before_lt hj)
  | reply =>
    rcases List.mem_append.mp hj with old | own
    · exact decide_eq_true (Nat.lt_of_lt_of_le (earlier j old) (Nat.le_add_right _ _))
    · exact decide_eq_true (by have := List.mem_range'_1.mp own; omega)

theorem argument_valid : (argument turns check).valid = true := by
  rw [argument, Protocol.valid_append, valid_verdict, interaction, interaction_valid [] 0 (by simp), interaction_length]
  simp

end Laws

/-- Byte strings travel least significant bit first, as Core encodes them. -/
def ofBytes (b : ByteArray) : Rounds.Message := List.ofFn (bitsOfBytes b)

/-- None unless the message is a whole number of bytes. -/
def toBytes (m : Rounds.Message) : Option ByteArray :=
  let bits := m.toArray
  if bits.size % 8 = 0 then some (bytesOfBits (n := bits.size) fun i => bits[i]) else none

end Verity.Flock.Argument
