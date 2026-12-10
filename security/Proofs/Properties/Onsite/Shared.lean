module

public import Properties.Onsite.Shared
public import Proofs.Properties.Onsite.Apart
public import Proofs.Properties.Onsite.Adaptive
public import Proofs.Properties.Remote.Joined
public import Proofs.Properties.Spec.AllWithFuel

/-!
# On site's list, and on site's spec, are sound for remote's three entries' runs, and their ties: the proofs

The policy's, Pearl+'s and SPOT's entries use no id another of on site's entries uses (`Properties.Onsite.Apart`), so
the list of on site's entries is sound for what each is sound for as on site's list holds it (`policyList`, `workList`,
`sampledList`, by `Core.Spec.AllWith.allSoundWith`). Each is sound there for its own `RunHeld` as in any list
(`Properties.Remote.Policy.listedHoldsOf`, `Properties.Remote.Work.listedHoldsOf` and `listedMembersHoldOf`,
`Properties.Remote.Sampled.listedHoldsOf`), and for what its run ties, since on site's ties make the same readers of
it as remote's (`readers_policy`, `readers_work`, `readers_sampled`; `Properties.Remote.Joined.policyTied_listed`,
`workTied_listed`, `sampledTied_listed`). What the verifier holds of a run it holds of every run of which it holds more
(`Properties.Remote.Policy.runHeld_prefix` and the others beside it), so on site's spec is sound for the same of the
list's run at place 2 (`Properties.Onsite.onsiteSound`). On the statement the verifier holds at place 0, which every
statement reads, the five are one (`Core.Spec.soundForAnd`, `onsiteHolds`).
-/

@[expose] public section

namespace Properties.Onsite.Shared

open Core Core.Spec
open Lean (Json)

/-- **The list of on site's entries is sound at 0 for `G` of the policy's run inside it**, at place 1, at the
parameters the policy's entry takes from its statement, where that entry, as on site's list holds it, is sound at 0
for `G` of its run. -/
theorem policyList (G : policy.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hG : ∀ pp x device fuel, policy.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0)
    (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp.2.1 x.2.1 = .ok q ∧ G q x.2.1 (resultOf (run.log.inside 1))) 0 := by
  obtain ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 1
    (fun R => ∃ q, policy.paramsIn p1 x1 = .ok q ∧ G q x1 R) 0
  exact h.2.1 rfl (by decide) (hG p1 x1)
    ⟨fun _ _ hi hp => communication_apart_policy hi hp, fun h => absurd rfl h,
      fun _ _ hi hp => policy_apart_space hp hi, fun _ _ hi hp => Remote.policy_apart_work hp hi,
      fun _ _ hi hp => policy_apart_bandwidth hp hi, fun _ _ hi hp => Remote.policy_apart_sampled hp hi,
      fun _ _ hi hp => policy_apart_wiped hp hi, trivial⟩ device fuel

/-- **The list of on site's entries is sound at 0 for `G` of Pearl+'s run inside it**, at place 3, as `policyList`. -/
theorem workList (G : work.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hG : ∀ pp x device fuel, work.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0)
    (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp.2.2.2.1 x.2.2.2.1 = .ok q ∧ G q x.2.2.2.1 (resultOf (run.log.inside 3))) 0 := by
  obtain ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 3
    (fun R => ∃ q, work.paramsIn p3 x3 = .ok q ∧ G q x3 R) 0
  exact h.2.2.2.1 rfl (by decide) (hG p3 x3)
    ⟨fun _ _ hi hp => communication_apart_work hi hp, fun _ _ hi hp => Remote.policy_apart_work hi hp,
      fun _ _ hi hp => work_apart_space hp hi, fun h => absurd rfl h, fun _ _ hi hp => work_apart_bandwidth hp hi,
      fun _ _ hi hp => Remote.work_apart_sampled hp hi, fun _ _ hi hp => work_apart_wiped hp hi, trivial⟩ device fuel

/-- **The list of on site's entries is sound at 0 for `G` of SPOT's run inside it**, at place 5, as `policyList`. -/
theorem sampledList (G : sampled.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hG : ∀ pp x device fuel, sampled.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, sampled.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0)
    (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all specs).SoundFor pp x device fuel
      (fun run => ∃ q, sampled.paramsIn pp.2.2.2.2.2.1 x.2.2.2.2.2.1 = .ok q ∧
        G q x.2.2.2.2.2.1 (resultOf (run.log.inside 5))) 0 := by
  obtain ⟨p0, p1, p2, p3, p4, p5, p6, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, x3, x4, x5, x6, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith specs (p0, p1, p2, p3, p4, p5, p6, ()) (x0, x1, x2, x3, x4, x5, x6, ()) 5
    (fun R => ∃ q, sampled.paramsIn p5 x5 = .ok q ∧ G q x5 R) 0
  exact h.2.2.2.2.2.1 rfl (by decide) (hG p5 x5)
    ⟨fun _ _ hi hp => communication_apart_sampled hi hp, fun _ _ hi hp => Remote.policy_apart_sampled hi hp,
      fun _ _ hi hp => sampled_apart_space hp hi, fun _ _ hi hp => Remote.work_apart_sampled hi hp,
      fun _ _ hi hp => bandwidth_apart_sampled hi hp, fun h => absurd rfl h,
      fun _ _ hi hp => sampled_apart_wiped hp hi, trivial⟩ device fuel

namespace Policy

theorem listHolds : ListHolds := fun pp x device fuel =>
  policyList (fun q _ R => Properties.Remote.Policy.RunHeld q R) (Properties.Remote.Policy.listedHoldsOf _ _) pp x
    device fuel

theorem onsiteHolds : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 1
    (fun pp x R => ∃ q, policy.paramsIn pp.2.1 (x.stated policy.hosted.spec.id) = .ok q ∧
      Properties.Remote.Policy.RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Policy.runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

end Policy

namespace Work

theorem listHolds : ListHolds := fun pp x device fuel =>
  workList (fun q x R => Properties.Remote.Work.RunHeld q x.outputs R) (Properties.Remote.Work.listedHoldsOf _ _) pp x
    device fuel

theorem listMembersHold : ListMembersHold := fun pp x device fuel =>
  workList (fun q _ R => Properties.Remote.Work.MembersHeld q R) (Properties.Remote.Work.listedMembersHoldOf _ _) pp x
    device fuel

theorem onsiteHolds : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 3
    (fun pp x R => ∃ q, work.paramsIn pp.2.2.2.1 (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.RunHeld q (x.stated work.hosted.spec.id).outputs R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Work.runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds pp _ device fuel) pp x device fuel

theorem onsiteMembersHold : OnsiteMembersHold := fun pp x device fuel =>
  onsiteSound 3
    (fun pp x R => ∃ q, work.paramsIn pp.2.2.2.1 (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.MembersHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Work.membersHeld_prefix h hR⟩)
    (fun pp _ device fuel => listMembersHold pp _ device fuel) pp x device fuel

end Work

namespace Sampled

theorem listHolds (hm : Properties.Remote.CallerCheckSound) : ListHolds := fun pp x device fuel =>
  sampledList (fun q _ R => Properties.Remote.Sampled.RunHeld q R) (Properties.Remote.Sampled.listedHoldsOf hm _ _) pp
    x device fuel

theorem onsiteHolds (hm : Properties.Remote.CallerCheckSound) : OnsiteHolds := fun pp x device fuel =>
  onsiteSound 5
    (fun pp x R => ∃ q, sampled.paramsIn pp.2.2.2.2.2.1 (x.stated sampled.hosted.spec.id) = .ok q ∧
      Properties.Remote.Sampled.RunHeld q R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Sampled.runHeld_prefix h hR⟩)
    (fun pp _ device fuel => listHolds hm pp _ device fuel) pp x device fuel

end Sampled

/-! ## The ties -/

theorem readers_policy :
    Composition.readers Core.Onsite.tied Core.Onsite.ties
      (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol =
    Composition.readers Remote.V1.tied Remote.V1.ties
      (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol := by
  rfl

theorem readers_work :
    Composition.readers Core.Onsite.tied Core.Onsite.ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol =
    Composition.readers Remote.V1.tied Remote.V1.ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol := by
  rfl

theorem readers_sampled :
    Composition.readers Core.Onsite.tied Core.Onsite.ties VStar.Recursive.Sampled.protocol.toProtocol =
    Composition.readers Remote.V1.tied Remote.V1.ties VStar.Recursive.Sampled.protocol.toProtocol := by
  rfl

theorem tiesHold : TiesHold := by
  intro pp x device fuel
  have hP := onsiteSound 1
    (fun pp x R => ∃ q, policy.paramsIn pp.2.1 (x.stated policy.hosted.spec.id) = .ok q ∧
      Properties.Remote.Joined.PolicyTied x.values R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Joined.policyTied_prefix h hR⟩)
    (fun pp _ device fuel => policyList (fun _ x R => Properties.Remote.Joined.PolicyTied x.values R)
      (Properties.Remote.Joined.policyTied_listed readers_policy) pp _ device fuel)
    pp x device fuel
  have hW := onsiteSound 3
    (fun pp x R => ∃ q, work.paramsIn pp.2.2.2.1 (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Joined.WorkTied x.values R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Joined.workTied_prefix h hR⟩)
    (fun pp _ device fuel => workList (fun _ x R => Properties.Remote.Joined.WorkTied x.values R)
      (Properties.Remote.Joined.workTied_listed readers_work) pp _ device fuel)
    pp x device fuel
  have hS := onsiteSound 5
    (fun pp x R => ∃ q, sampled.paramsIn pp.2.2.2.2.2.1 (x.stated sampled.hosted.spec.id) = .ok q ∧
      Properties.Remote.Joined.SampledTied x.values R)
    (fun _ _ _ _ h ⟨q, hq, hR⟩ => ⟨q, hq, Properties.Remote.Joined.sampledTied_prefix h hR⟩)
    (fun pp _ device fuel => sampledList (fun _ x R => Properties.Remote.Joined.SampledTied x.values R)
      (Properties.Remote.Joined.sampledTied_listed readers_sampled) pp _ device fuel)
    pp x device fuel
  have h := soundForAnd Wipe.onsite pp x device fuel _ _ 0 _ hP
    (soundForAnd Wipe.onsite pp x device fuel _ _ 0 0 hW hS)
  refine soundForMono Wipe.onsite pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, _, _, hp⟩, ⟨e', he', y', hy', _, _, hw⟩, ⟨e'', he'', y'', hy'', _, _, hs⟩⟩
  obtain rfl : e' = e := Option.some.inj (he'.symm.trans he)
  obtain rfl : e'' = e' := Option.some.inj (he''.symm.trans he')
  obtain rfl : y' = y := Except.ok.inj (hy'.symm.trans hy)
  obtain rfl : y'' = y' := Except.ok.inj (hy''.symm.trans hy')
  exact ⟨e'', he'', y'', hy'', hp, hw, hs⟩

/-! ## Joined -/

theorem onsiteHolds (hm : Properties.Remote.CallerCheckSound) : OnsiteHolds := by
  intro pp x device fuel
  have h := soundForAnd Wipe.onsite pp x device fuel _ _ 0 _ (Policy.onsiteHolds pp x device fuel)
    (soundForAnd Wipe.onsite pp x device fuel _ _ 0 _ (Work.onsiteHolds pp x device fuel)
      (soundForAnd Wipe.onsite pp x device fuel _ _ 0 _ (Work.onsiteMembersHold pp x device fuel)
        (soundForAnd Wipe.onsite pp x device fuel _ _ 0 0 (Sampled.onsiteHolds hm pp x device fuel)
          (tiesHold pp x device fuel))))
  refine soundForMono Wipe.onsite pp x device fuel _ _ _ 0 ?_ (by simp) h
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

end Properties.Onsite.Shared
