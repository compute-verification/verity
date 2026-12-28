import Proofs.Flock.Argument.Prover.Masked

/-!
# The modelled masked prover, run once

`honestReplyZkR` runs its session again at every position. `runAt_once`: against coins `ω`, Core's run of it is its run
of the messages of one session, answered by all of `ω`'s answers. So one pass of the session computes the prover's run.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open Rounds (Message History)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **Core's run against the modelled masked prover is its run against one session's messages** (`msgZkR` at Core's
answers: `msgsOfRun` of `sessionSZk`, nothing past an outer coin `1`), history and verdict. -/
theorem runAt_once (hc : CtxZ s t) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (first : Message)
    (ω : Live s) :
    runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR sha512 s t w ρ) ω =
      runAtWith Verity.Flock.Masked.ops s first (replyOf (msgZkR s t w ρ (liveAnswers s ω))) ω := by
  obtain ⟨-, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
  obtain ⟨hp, hw⟩ : s.schedule.points = 2 ∧ s.schedule.mPts = s.spec.mPts := by
    obtain ⟨p, sample, h, hT', hcnt, hset⟩ := hc
    exact points_of_fitted h hT' hcnt hset
  have hP : ∀ i r xs, ∃ o, replyOf (msgZkR s t w ρ (liveAnswers s ω)) i r xs = .ok o := fun _ _ _ => ⟨_, rfl⟩
  have e := fold_congr (live s (honestReplyZkR sha512 s t w ρ) first ω)
    (live s (replyOf (msgZkR s t w ρ (liveAnswers s ω))) first ω) (protocolWith Verity.Flock.Masked.ops s) #[]
    fun k hk h' hf => ?_
  · unfold runAtWith Rounds.Protocol.interact
    rw [e]
  unfold Rounds.Protocol.step Rounds.Round.dispatch
  cases hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) with
  | none => rfl
  | some xs =>
    simp only
    unfold live
    split
    · rfl
    · next hv =>
      obtain ⟨htk, -, hsz, hA⟩ := reached_reply hp hw hP hk hf hd hv
      rw [hsz, honestReplyZkR_msg, msgZkR_congr hp hw hfit w ρ htk hA]
      rfl

end FlockArgument.Prover
