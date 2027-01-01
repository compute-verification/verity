module

public import Proofs.Constructions.FlockTyped.TurnsLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

namespace Frame
open Verity.Circuit

def allPresent : Nat → Message → Bool
  | 0, _ => true
  | n+1, flags =>
    match Program.deserialize (Op := BoolGate) (I := stream (n+1)) (O := stream (n+1))
      (header (n+1)).serialize with
    | none => false
    | some p => p.run @BoolGate.eval id (scanBits (n+1) true flags) (.inr (Fin.last n, 0))

theorem allPresent_eq (n : Nat) (flags : Message) :
    allPresent n flags = true ↔ n ≤ ones flags := by
  cases n with
  | zero => simp [allPresent]
  | succ n =>
    simp only [allPresent, Program.deserialize_serialize]
    erw [header_eq (n+1) true flags (Fin.last n)]
    simp [Nat.succ_le_iff]

end Frame

private theorem delivered_all (log : List (Option Message)) :
    log.length ≤ Frame.ones (log.map Option.isSome) ↔
      log = (log.map (·.getD [])).map some := by
  induction log with
  | nil => simp
  | cons x xs ih =>
    cases x <;> simp [Frame.ones] at ih ⊢
    exact ih

def checkRecorded (ts : List Move) (test : Message → List Message → Bool)
    (log : List (Option Message)) : Bool :=
  Frame.exactCount ts.length log.length &&
    Frame.allPresent ts.length (log.map Option.isSome) &&
    let sides := split ts (log.map (·.getD []))
    test sides.2.flatten sides.1

theorem checkRecorded_iff (ts : List Move) (test : Message → List Message → Bool)
    (log : List (Option Message)) :
    checkRecorded ts test log = true ↔ log.length = ts.length ∧
      ∃ ms, log = ms.map some ∧ test (split ts ms).2.flatten (split ts ms).1 = true := by
  simp only [checkRecorded, Bool.and_eq_true, Frame.exactCount_eq, decide_eq_true_eq,
    Frame.allPresent_eq]
  constructor
  · rintro ⟨⟨len, all⟩, ok⟩
    rw [← len] at all
    exact ⟨len, _, (delivered_all log).mp all, ok⟩
  · rintro ⟨len, ms, rfl, ok⟩
    rw [← len, delivered_all]
    simp [Function.comp_def, ok]

theorem checkRecorded_run (ts : List Move) (test : Message → List Message → Bool)
    (σ : Strategy) (d : List Message) :
    checkRecorded ts test (chainMessages ts σ d) = true ↔ verdictRun ts test σ d = some [true] := by
  rw [checkRecorded_iff, length_chainMessages, and_iff_right rfl, verdict_true]

end Constructions.FlockTyped
