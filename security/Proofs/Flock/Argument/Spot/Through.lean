import Proofs.Flock.Argument.Spot.Replay
import security.Proofs.Protocols.SPOTSoundness

/-!
# Core's `AcceptsThrough` for Flock's interaction

A statement about ONE transcript: when Core's two-stage SPOT uses `moves` for every request, accepting through request
`i` fixes where request `i`'s messages sit in the transcript and that `check` holds of them.
-/

set_option autoImplicit false

namespace Verity.Flock.Argument

open Rounds Rounds.Normalize Verity.Security

theorem entries_length {widths : Nat → Nat} : ∀ {i : Nat} {turns : List Turn} {ms : List Rounds.Message},
    Fits widths i turns ms → (entries i turns ms).length = turns.length
  | _, [], [], _ => rfl
  | _, [], _ :: _, h => nomatch h
  | _, .reply :: _, [], h => nomatch h
  | _, .coins _ :: _, [], h => nomatch h
  | _, .reply :: _, _ :: _, h => congrArg (· + 1) (entries_length h.2)
  | _, .coins _ :: _, _ :: _, h => congrArg (· + 1) (entries_length h.2)

/-- **Accepting through request `i`, on ONE transcript.** Each accepted request consumes one entry per turn, so
request `i`'s entries start `i * turns.length` entries into the transcript: they are one message per turn, each of its
width, and `check` holds of request `i` followed by them. -/
theorem acceptsThrough_moves {n : Nat} {widths : Nat → Nat} {turns : List Turn}
    {check : List Rounds.Message → Bool} {qs : List Rounds.Message} {i : Fin n}
    {ts : Transcript Ask "verifier"}
    (through : AcceptsThrough (fun _ : Fin n => moves widths turns check) qs i ts) :
    ∃ q ms rest, qs[i.val]? = some q ∧ Fits widths 0 turns ms ∧
      ts.drop (i.val * turns.length) = entries 0 turns ms ++ rest ∧ check (q :: ms) = true := by
  obtain ⟨t, start, steps⟩ := through
  have at_ : ∀ k (le : k ≤ i.val), t ⟨k, by omega⟩ = ts.drop (k * turns.length) := by
    intro k
    induction k with
    | zero => intro _; simpa using start
    | succ k ih =>
      intro le
      obtain ⟨q, _, ran⟩ := steps ⟨k, by omega⟩ (by simp [Fin.le_def]; omega)
      obtain ⟨ms, fits, eq, _⟩ := (replay_moves widths turns check q _ _).mp ran
      have here : t (Fin.castSucc ⟨k, by omega⟩) = ts.drop (k * turns.length) := ih (by omega)
      rw [here] at eq
      have dropped := congrArg (List.drop turns.length) eq
      rw [List.drop_drop, ← entries_length fits, List.drop_left] at dropped
      rw [Nat.succ_mul, ← entries_length fits]
      exact dropped.symm
  obtain ⟨q, asked, ran⟩ := steps i (Nat.le_refl _)
  obtain ⟨ms, fits, eq, ok⟩ := (replay_moves widths turns check q _ _).mp ran
  exact ⟨q, ms, t i.succ, asked, fits, by rw [← at_ i.val (Nat.le_refl _)]; exact eq, ok⟩

end Verity.Flock.Argument
