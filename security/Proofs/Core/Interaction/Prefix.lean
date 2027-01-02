module

public import Definitions.Core.Interaction

@[expose] public section
set_option autoImplicit false
namespace Claims

variable {Ω : Type} (H : Msg → Msg) (P : Prover Ω) (x : Msg) (ω : Ω)
    (ask : List Msg → OC Out) (reply challenge : ℕ → Msg) (k : ℕ)

local notation "history" => fun j => List.map (fun i => (reply i, challenge i)) (List.range j)

/-- Continue after a prescribed prefix. The prover need only match the replies
on the actual histories. The remaining execution starts with both query logs. -/
theorem stepWith_prefix
    (send : ∀ j < k, ((P.next x ((history) j) ω).eval H).1 = reply j)
    (receive : ∀ j < k, ((ask ((List.range (j + 1)).map reply)).eval H).1 = .msg (challenge j))
    (n : ℕ) (t : Transcript) :
    ∃ t' : Transcript, t'.msgs = t.msgs ++ (List.range k).map (fun i => (reply i, .msg (challenge i))) ∧
      stepWith H P x ω ask (k + n) [] [] t =
      stepWith H P x ω ask n ((history) k) ((List.range k).map reply) t' := by
  induction k generalizing n with
  | zero => exact ⟨t, by simp⟩
  | succ k ih =>
    obtain ⟨prev, msgs, run⟩ := ih (fun i hi => send i (by omega)) (fun i hi => receive i (by omega)) (n + 1)
    have more : (List.range k).map reply ++ [reply k] = (List.range (k + 1)).map reply := by
      simp [List.range_succ]
    rw [show k + 1 + n = k + (n + 1) by omega, run]
    simp only [stepWith, send k (by omega), more, receive k (by omega)]
    simp only [List.range_succ, List.map_append, List.map_singleton]
    refine ⟨_, ?_, rfl⟩
    simp only [msgs, List.append_assoc]

/-- The verifier may decide or ask again at the limit. Either way the last
reply is visible, and only an explicit positive decision accepts. -/
theorem stepWith_last
    (send : ∀ j ≤ k, ((P.next x ((history) j) ω).eval H).1 = reply j)
    (receive : ∀ j < k, ((ask ((List.range (j + 1)).map reply)).eval H).1 = .msg (challenge j))
    (t : Transcript) :
    let tr := stepWith H P x ω ask (k + 1) [] [] t
    let out := ((ask ((List.range (k + 1)).map reply)).eval H).1
    tr.seen = ⟨t.msgs ++ (List.range k).map (fun i => (reply i, .msg (challenge i))) ++ [(reply k, out)],
      if out = .acc then .acc else .rej⟩ := by
  obtain ⟨prev, msgs, run⟩ := stepWith_prefix H P x ω ask reply challenge k
    (fun j hj => send j hj.le) receive 1 t
  have more : (List.range k).map reply ++ [reply k] = (List.range (k + 1)).map reply := by
    simp [List.range_succ]
  dsimp only
  rw [run]
  simp only [stepWith, send k le_rfl, more]
  cases ((ask ((List.range (k + 1)).map reply)).eval H).1 <;> simp [Transcript.seen, msgs]

end Claims
