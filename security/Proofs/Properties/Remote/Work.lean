module

public import Properties.Remote.Work
public import Proofs.Properties.Spec.Held

/-!
# Pearl+'s run after serving is sound: the proofs

The verifier's walk of the run after serving accepts only where it read the kept salt commitment, the run's
commitment, the sample's commitment and opening and the prover's claim at their places, each decodes, the run of
`over(matmul)` inside ended with the verifier's accept, and the last round's check accepts (`walk_accept`). What the
verifier held then is what it holds of the run's log up to its bit but that bit, its times aside (`Core.Spec.Accepted`),
so it has the same messages at those places and holds that accept (`message_held`, `mem_held`). That is `holds`, by
`Core.Spec.soundOfAccepted`; `planned` adds what holds of every plan `plan` gives (`planned _ h` at `h : PlanMeans`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec Properties.Spec.Loop PouwVerifier.PearlPlus
open Lean (Json)

/-- The last round's check accepts only where the run inside ended with accept, the plan numbers each tile it opens
and the statement is what the run publishes. -/
theorem check_ok {p : PouwVerifier.PearlPlus.Protocol.Params} {pl : Plan} {claims : List (Nat × Nat)} {x : Json}
    {held : Held} (h : RunSpec.check p pl claims x held = .ok ()) :
    held.bytes RunSpec.MATMULS = ACCEPT ∧ (∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) ∧
      ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s := by
  unfold RunSpec.check at h
  by_cases h1 : (held.bytes RunSpec.MATMULS == ACCEPT) = true
  swap
  · simp [h1, bind, Except.bind] at h
  refine ⟨ByteArray.ext (beq_iff_eq.1 h1), ?_⟩
  cases hf : (RunSpec.placed pl).find? (·.2.2.isNone) with
  | some t =>
    obtain ⟨i, tid, pos⟩ := t
    simp [h1, hf, bind, Except.bind] at h
  | none =>
  refine ⟨fun t ht => Option.isSome_iff_ne_none.2 (by simpa using List.find?_eq_none.mp hf t ht), ?_⟩
  cases ho : Flock.canon (RunSpec.outputs p pl claims) with
  | error e => simp [h1, hf, ho, bind, Except.bind] at h
  | ok s =>
  cases hx : Flock.canon x with
  | error e => simp [h1, hf, ho, hx, bind, Except.bind] at h
  | ok s' =>
  refine ⟨s, rfl, ?_⟩
  by_cases hs : s = s'
  · rw [hs]
  · simp [h1, hf, ho, hx, hs, bind, Except.bind] at h

/-- A plan `RunSpec.planOf` gives is `plan`'s on the check's input. -/
theorem planOf_plan {pp : RunSpec.After} {salt : Spot.Challenger.LiveCommitment} {run coins opening : ByteArray}
    {p : PouwVerifier.PearlPlus.Protocol.Params} {c : PouwVerifier.PearlPlus.Protocol.Commitment} {pl : Plan}
    (h : RunSpec.planOf pp salt run coins opening = .ok (p, c, pl)) :
    plan (PouwVerifier.PearlPlus.Protocol.inputOf p c) = .ok pl := by
  simp only [RunSpec.planOf, bind, Except.bind] at h
  repeat' (split at h)
  all_goals (try cases h)
  assumption

/-- **An accepting walk of the run after serving read its messages and they decode**, the run inside ended with the
verifier's accept, and the last round's check accepts. -/
theorem walk_accept {pp : RunSpec.After} {x : Json} {M : Log} {d : Device} {q : Nat}
    (h : build spec pp .verifier x () M d = .output [] q (.ok ())) :
    ∃ kept sent coins opening claimed : Entry,
      M.message RunSpec.KEPT = some kept ∧ M.message RunSpec.RUN = some sent ∧
      M.message RunSpec.SAMPLE_COINS = some coins ∧ M.message RunSpec.SAMPLE_OPEN = some opening ∧
      M.message RunSpec.CLAIMS = some claimed ∧
      ∃ salt p c pl claims, RunSpec.commitmentOf kept.bytes = .ok salt ∧
        RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes = .ok (p, c, pl) ∧
        RunSpec.claimsOf pl claimed.bytes = .ok claims ∧
        (∃ e ∈ M, e.run = [RunSpec.MATMULS] ∧ e.sender = .verifier ∧ e.receivers = [] ∧ e.bytes = ACCEPT) ∧
        (∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) ∧
        ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s := by
  simp only [build, spec, RunSpec.afterServing, RunSpec.spec, RunSpec.order, RunSpec.afterOrder] at h
  obtain ⟨-, kept, hk, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hs : RunSpec.commitmentOf kept.bytes with
  | error why => rw [hs] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok salt =>
  rw [hs] at h
  obtain ⟨-, sent, hsent, h⟩ := walk_read h rfl rfl
  obtain ⟨-, fresh, -, heq⟩ := walk_held h rfl
  rw [heq] at h
  obtain ⟨-, coins, hcoins, h⟩ := walk_read h rfl rfl
  obtain ⟨-, opening, hopen, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hpl : RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes with
  | error why => rw [hpl] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok pcl =>
  obtain ⟨p, c, pl⟩ := pcl
  rw [hpl] at h
  obtain ⟨-, claimed, hclaimed, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hcl : RunSpec.claimsOf pl claimed.bytes with
  | error why => rw [hcl] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok claims =>
  rw [hcl] at h
  dsimp only at h
  obtain ⟨bit, hb, hc⟩ := run_last_ok rfl h
  obtain ⟨hacc, hplaced, hcanon⟩ := check_ok hc
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hsent hcoins hopen hclaimed hb
  simp (disch := decide) only [message_without_ne, Log.inside_without] at hsent hcoins hopen hclaimed hb
  obtain ⟨b, rfl, hbb⟩ : ∃ b, bit = some b ∧ b.bytes = ACCEPT := by
    cases bit with
    | none =>
      simp [Held.bytes, RunSpec.MATMULS, ACCEPT] at hacc
      exact absurd (congrArg ByteArray.size hacc) (by decide)
    | some b => exact ⟨b, rfl, by simpa [Held.bytes, RunSpec.MATMULS] using hacc⟩
  obtain ⟨e, he, ⟨hr, hsd, hrc⟩, heb⟩ := walk_done_bytes d _ _ _ _ _ _ _ hb
  refine ⟨kept, sent, coins, opening, claimed, hk, hsent, hcoins, hopen, hclaimed, salt, p, c, pl, claims, hs, hpl,
    hcl, ⟨_, mem_inside_run he, by simp [hr, RunSpec.MATMULS], hsd, hrc, heb.trans hbb⟩, hplaced, hcanon⟩

/-- An accepting last move of the run after serving, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : RunSpec.After} {x : Json} {log : Log} (hA : Accepted spec pp x (resultOf log).log) :
    RunHeld pp x (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨kept, sent, coins, opening, claimed, hk, hs, hc, ho, hcl, salt, p, c, pl, claims, hsalt, hpl, hcls,
    ⟨e, he, her, hes, herc, heb⟩, hplaced, hcanon⟩ := walk_accept h
  obtain ⟨kept', hk', hkb⟩ := message_held hk
  obtain ⟨sent', hs', hsb⟩ := message_held hs
  obtain ⟨coins', hc', hcb⟩ := message_held hc
  obtain ⟨opening', ho', hob⟩ := message_held ho
  obtain ⟨claimed', hcl', hclb⟩ := message_held hcl
  obtain ⟨e', he', rfl⟩ := mem_held he
  rw [← hkb] at hsalt
  rw [← hsb, ← hcb, ← hob] at hpl
  rw [← hclb] at hcls
  exact ⟨p, c, pl, ⟨kept', sent', coins', opening', hk', hs', hc', ho', salt, hsalt, hpl⟩, planOf_plan hpl,
    claimed', claims, hcl', hcls, ⟨e', he', her, hes, herc, heb⟩, hplaced, hcanon⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp x) fun _ => runHeld_of_accepted

theorem planned : Planned := fun Q hQ pp x =>
  soundOfAccepted spec pp x
    (fun run => RunHeld pp x run ∧ ∀ p c pl, PlanHeld pp run p c pl → Q (Protocol.inputOf p c) pl)
    fun _ hA => ⟨runHeld_of_accepted hA,
      fun _ _ _ ⟨_, _, _, _, _, _, _, _, _, _, hpl⟩ => hQ _ _ (planOf_plan hpl)⟩

end Properties.Remote.Work
