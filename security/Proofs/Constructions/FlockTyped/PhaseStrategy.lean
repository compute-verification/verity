module

public import Proofs.Constructions.FlockTyped.CausalTurns
public import Proofs.Constructions.FlockTyped.ConversationLaw

/-! View an arbitrary prover as a family of responses following the
phase's challenges. Missing or malformed sends use a fixed default
only in the proof. The verifier still rejects malformed transcripts. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

namespace Phase
variable {R C : Type} (p : Phase R C) (d : R) (σ : Strategy)

/-- Read each send immediately, without looking ahead for a later failure. -/
def sent (c : C) : R :=
  p.fill d fun k => ((chainMessages p.turns σ (p.draws c))[sendAt p.turns k]?).join

theorem sent_follows {c c' : C} (fit : p.Fits c) (fit' : p.Fits c') :
    p.Follows c c' (p.sent d σ c) (p.sent d σ c') := by
  refine p.fill_follows _ _ _ fit fit' fun k lt same => ?_
  obtain ⟨shape, _, draws, len⟩ := send_shape p.turns k lt
  have count := (send_after (p.turns.take (sendAt p.turns k)) (p.turns.drop (sendAt p.turns k + 1))).2.2
  rw [← shape, List.length_take_of_le len.le, draws] at count
  have before := chainMessages_prefix p.turns σ (p.draws c) (p.draws c') (sendAt p.turns k) (by rw [count]; exact same)
  have atSend := congrArg (fun ms => (ms[sendAt p.turns k]?).join) before
  simpa only [List.getElem?_take_of_lt (Nat.lt_succ_self _)] using atSend

/-- On every transcript the phase parses, the immediate readings agree
with the parser. No agreement of the default with the prover is needed. -/
theorem sent_reads (shaped : p.Shaped d) (c : C) (r : R)
    (parsed : (((chainMessages p.turns σ (p.draws c)).mapM id).bind fun ms =>
      p.reply.all (split p.turns ms).1) = some r) : p.sent d σ c = r := by
  cases e : (chainMessages p.turns σ (p.draws c)).mapM id with
  | none => simp [e] at parsed
  | some ms =>
    rw [e, Option.bind_some] at parsed
    have delivered := eq_map_some e
    have len := length_chainMessages p.turns σ (p.draws c)
    rw [delivered, List.length_map] at len
    have read : p.reply (split p.turns ms).1 = some (r, []) := by
      unfold Replies.all at parsed
      split at parsed
      · cases parsed; assumption
      · contradiction
    refine p.fill_reads _ _ shaped read fun k lt => ?_
    obtain ⟨shape, count, _, bound⟩ := send_shape p.turns k lt
    obtain ⟨atSend, before, _⟩ := send_after (p.turns.take (sendAt p.turns k))
      (p.turns.drop (sendAt p.turns k + 1))
    rw [← shape, List.length_take_of_le bound.le] at atSend before
    have index : sendsIn p.turns (sendAt p.turns k) = k := by
      rw [before, sendsIn, List.take_of_length_le (by simp [List.length_take_of_le bound.le])]
      exact count
    have get := split_sendsIn _ _ _ len atSend
    rw [index] at get
    rw [get, delivered, List.getElem?_map]
    cases ms[sendAt p.turns k]? <;> rfl

end Phase
end Constructions.FlockTyped
