module

public import Proofs.Properties.Remote.Ties
public import Proofs.Properties.Remote.WorkRemote

/-!
# Remote's spec is sound for its three entries' runs on one statement: the proofs

Remote's spec is sound at 0 for each entry's `RemoteHeld` (`Policy.remoteHolds`, `Work.remoteHolds`,
`Work.remoteMembersHold`, `Sampled.remoteHolds`) and for `TiesHeld` (`tiesHold`), so for all five at their errors'
sum, 0 (`Core.Spec.soundForAnd`). Each reads the statement the verifier holds at place 0, one message, and the
statement it reads, and the parameters each entry takes from it, are one (`remoteHolds`). `inferenceOnlyHeld` reads
`RemoteHeld` in `Properties.Remote.InferenceOnlyHeld`'s words.
-/

@[expose] public section

namespace Properties.Remote.Joined

open Core Core.Spec
open Lean (Json)

theorem remoteHolds (hm : CallerCheckSound) : RemoteHolds := by
  intro pp x device fuel
  have h := soundForAnd Policy.remote pp x device fuel _ _ 0 _ (Policy.remoteHolds pp x device fuel)
    (soundForAnd Policy.remote pp x device fuel _ _ 0 _ (Work.remoteHolds pp x device fuel)
      (soundForAnd Policy.remote pp x device fuel _ _ 0 _ (Work.remoteMembersHold pp x device fuel)
        (soundForAnd Policy.remote pp x device fuel _ _ 0 0 (Sampled.remoteHolds hm pp x device fuel)
          (tiesHold pp x device fuel))))
  refine soundForMono Policy.remote pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, hP⟩, ⟨e₁, he₁, y₁, hy₁, q, hq, hW⟩, ⟨e₂, he₂, y₂, hy₂, q', hq', hM⟩,
    ⟨e₃, he₃, y₃, hy₃, hS⟩, ⟨e₄, he₄, y₄, hy₄, hpt, hwt, hst⟩⟩
  obtain rfl : e₁ = e := Option.some.inj (he₁.symm.trans he)
  obtain rfl : e₂ = e₁ := Option.some.inj (he₂.symm.trans he₁)
  obtain rfl : e₃ = e₂ := Option.some.inj (he₃.symm.trans he₂)
  obtain rfl : e₄ = e₃ := Option.some.inj (he₄.symm.trans he₃)
  obtain rfl : y₁ = y := Except.ok.inj (hy₁.symm.trans hy)
  obtain rfl : y₂ = y₁ := Except.ok.inj (hy₂.symm.trans hy₁)
  obtain rfl : y₃ = y₂ := Except.ok.inj (hy₃.symm.trans hy₂)
  obtain rfl : y₄ = y₃ := Except.ok.inj (hy₄.symm.trans hy₃)
  obtain rfl : q' = q := Except.ok.inj (hq'.symm.trans hq)
  exact ⟨e₄, he₄, y₄, hy₄, hP, ⟨q', hq', hW, hM⟩, hS, hpt, hwt, hst⟩

/-- **Remote's run, in `InferenceOnlyHeld`'s words**: where `RemoteHeld` holds of it, the verifier holds the policy's
commitment and evidence, Pearl+'s commitment and SPOT's registration record and evidence at their places inside it,
and there is one digest `r` that the policy's and SPOT's commitments decode to, each under its own subprotocol's
decoder, and that Pearl+'s commitment names as its record; the policy's commitment and evidence decode, with the
parameters its entry takes from the statement, to what `PolicyHeld` holds of, and SPOT's case, of the parameters its
entry takes and the record and evidence, is `StageHeld`. -/
theorem inferenceOnlyHeld {pp : Policy.remote.Params} {run : Run} (h : RemoteHeld pp run) :
    ∃ (cI eI cW cS eS : Entry) (r : ByteArray),
      (((run.log.inside 1).inside 0).of .verifier).message 0 = some cI ∧
      (((run.log.inside 1).inside 0).of .verifier).message 1 = some eI ∧
      (((run.log.inside 1).inside 1).of .verifier).message PouwVerifier.PearlPlus.RunSpec.RUN = some cW ∧
      (((run.log.inside 1).inside 2).of .verifier).message VStar.Recursive.SampledRun.RECORD = some cS ∧
      (((run.log.inside 1).inside 2).of .verifier).message VStar.Recursive.SampledRun.EVIDENCE = some eS ∧
      Properties.Composition.digestOf InferenceOnlyVerifier.Protocol.protocol cI.bytes = some r ∧
      Properties.Composition.digestOf Spot.OneStage.protocol cS.bytes = some r ∧
      (∃ c, PouwVerifier.PearlPlus.Protocol.commitmentOf cW.bytes = .ok c ∧ c.record = r) ∧
      ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
        (∃ q, Policy.policy.paramsIn pp.1 (x.stated Policy.policy.hosted.spec.id) = .ok q ∧
          ∃ p c ev, (canonicalJson q >>= InferenceOnlyVerifier.Protocol.paramsOf) = .ok p ∧
            InferenceOnlyVerifier.Protocol.commitmentOf cI.bytes = .ok c ∧
            InferenceOnlyVerifier.Protocol.evidenceOf eI.bytes = .ok ev ∧ PolicyHeld p c ev) ∧
        ∃ q, Sampled.sampled.paramsIn pp.2.2.1 (x.stated Sampled.sampled.hosted.spec.id) = .ok q ∧
          StageHeld
            { id := VStar.Recursive.Sampled.PROTOCOL, params := (String.fromUTF8? q).getD "", commitment := cS.bytes,
              evidence := eS.bytes } := by
  obtain ⟨e, he, x, hx, ⟨qI, hqI, cI, eI, hcI, heI, p, cc, ee, hp, hcc, hee, hheld⟩, -,
    ⟨qS, hqS, cS, coins, eS, hcS, -, heS, -, hstage⟩, ⟨cI', hcI', cc', hcc', hrI, -⟩, ⟨cW, hcW, cw, hcw, hrW, -⟩,
    ⟨cS', hcS', cs, hcs, hrS⟩⟩ := h
  obtain rfl : cI' = cI := Option.some.inj (hcI'.symm.trans hcI)
  obtain rfl : cS' = cS := Option.some.inj (hcS'.symm.trans hcS)
  obtain rfl : cc' = cc := Except.ok.inj (hcc'.symm.trans hcc)
  refine ⟨cI', eI, cW, cS', eS, cc'.digest, hcI', heI, hcW, hcS', heS, ?_, ?_, ⟨cw, hcw, ?_⟩, e, he, x, hx,
    ⟨qI, hqI, p, cc', ee, hp, hcc, hee, hheld⟩, qS, hqS, hstage⟩
  · simp [Properties.Composition.digestOf, InferenceOnlyVerifier.Protocol.protocol, Except.toOption, hcc]
  · have : cs.digest = cc'.digest := Option.some.inj (hrS.symm.trans hrI)
    simp [Properties.Composition.digestOf, Spot.OneStage.protocol, Except.toOption, hcs, this]
  · exact Option.some.inj (hrW.symm.trans hrI)

end Properties.Remote.Joined
