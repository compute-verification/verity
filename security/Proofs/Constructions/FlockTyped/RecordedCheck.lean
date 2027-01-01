module

public import Proofs.Constructions.FlockTyped.TurnsLaw
public import Proofs.Constructions.FlockTyped.ChallengeWidth

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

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
  Frame.runCheck (Frame.allPresent ts.length)
    (Frame.delivered (ts.length+1) (log.map Option.isSome)) &&
    let sides := split ts (log.map (·.getD []))
    test sides.2.flatten sides.1

def decideRecorded {R C : Type} (ts : List Move) (bits : Nat) (tests : List Frame.Check)
    (draws : Draws C) (replies : Replies R)
    (test : List Message → R → C → Bool) (log : List (Option Message)) : Bool :=
  let sides := split ts (log.map (·.getD []))
  let drawn := sides.2.flatten
  let inputs := drawn :: sides.1
  Frame.validateWith (Frame.allPresent ts.length)
    (Frame.delivered (ts.length+1) (log.map Option.isSome)) (Frame.inputChecks bits tests) inputs &&
    replayFields draws replies (test sides.1) drawn sides.1

theorem decideRecorded_eq {R C : Type} (ts : List Move) (bits : Nat) (tests : List Frame.Check)
    (draws : Draws C) (replies : Replies R)
    (test : List Message → R → C → Bool) (log : List (Option Message)) :
    decideRecorded ts bits tests draws replies test log =
      checkRecorded ts (fun drawn ms => decideFramed bits tests draws replies (test ms) drawn ms) log := by
  simp only [decideRecorded, checkRecorded, decideFramed, Frame.validateWith_eq,
    Bool.and_assoc]

theorem checkRecorded_iff (ts : List Move) (test : Message → List Message → Bool)
    (log : List (Option Message)) :
    checkRecorded ts test log = true ↔ log.length = ts.length ∧
      ∃ ms, log = ms.map some ∧ test (split ts ms).2.flatten (split ts ms).1 = true := by
  simp only [checkRecorded, Bool.and_eq_true, Frame.runCheck_eq, Frame.allPresent_eq,
    List.length_map]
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
