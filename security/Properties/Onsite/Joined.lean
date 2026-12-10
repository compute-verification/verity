module

public import Properties.Onsite.Communication
public import Properties.Onsite.Shared
public import Properties.Onsite.Space
public import Properties.Onsite.Wipe

/-!
# On site's spec is sound for six of its entries' runs on one statement

`OnsiteHeld`: the verifier holds the list's statement `x` the prover said at place 0, and at the parameters each entry
takes from `x`, communication's run inside the list's run is `Communication.RunHeld`, the policy's is
`Properties.Remote.Policy.RunHeld`, PoUS's is `Space.RunHeld`, Pearl+'s is `Properties.Remote.Work.RunHeld` and
`MembersHeld`, SPOT's is `Properties.Remote.Sampled.RunHeld` and the wipe's is `Wipe.RunHeld`; and the policy's,
Pearl+'s and SPOT's runs tie to `x`'s values as remote's do (`Shared.TiesHeld`). `OnsiteHolds`: on site's spec is sound
at 0 for it, on every device family and for every fuel. It says nothing of PoUB's run, at place 4 of the list's, nor of
on site's tie `Core.Onsite.store`, between PoUS and PoUB; on site's ties name no value the wipe's run reads. It holds
on every device, so it says nothing of how coins were made, of who signed a session, of time on a real clock, or that
the store was held.
-/

@[expose] public section

namespace Properties.Onsite.Joined

open Core Core.Spec
open Lean (Json)

/-- **What on site's run establishes of six of its entries, on one statement**: the verifier holds the list's
statement `x` the prover said at place 0; at the parameters each entry takes from `x`
(`Core.Composition.Entry.paramsIn`), inside the list's run, at place 2, communication's run, at place 0, is
`Communication.RunHeld`, the policy's, at place 1, is `Properties.Remote.Policy.RunHeld`, PoUS's, at place 2, is
`Space.RunHeld`, Pearl+'s, at place 3, is `Properties.Remote.Work.RunHeld` on `x`'s outputs and
`Properties.Remote.Work.MembersHeld`, SPOT's, at place 5, is `Properties.Remote.Sampled.RunHeld`, and the wipe's, at
place 6, is `Wipe.RunHeld`; and the policy's, Pearl+'s and SPOT's runs tie to `x`'s values. -/
def OnsiteHeld (pp : Core.Onsite.list.spec.Params) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    (∃ q, Core.Onsite.communication.paramsIn pp.1 (x.stated Core.Onsite.communication.hosted.spec.id) = .ok q ∧
      Communication.RunHeld q { log := (run.log.inside 2).inside 0 }) ∧
    (∃ q, Shared.policy.paramsIn pp.2.1 (x.stated Shared.policy.hosted.spec.id) = .ok q ∧
      Properties.Remote.Policy.RunHeld q { log := (run.log.inside 2).inside 1 }) ∧
    (∃ q, Core.Onsite.space.paramsIn pp.2.2.1 (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      Space.RunHeld q { log := (run.log.inside 2).inside 2 }) ∧
    (∃ q, Shared.work.paramsIn pp.2.2.2.1 (x.stated Shared.work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.RunHeld q (x.stated Shared.work.hosted.spec.id).outputs
        { log := (run.log.inside 2).inside 3 } ∧
      Properties.Remote.Work.MembersHeld q { log := (run.log.inside 2).inside 3 }) ∧
    (∃ q, Shared.sampled.paramsIn pp.2.2.2.2.2.1 (x.stated Shared.sampled.hosted.spec.id) = .ok q ∧
      Properties.Remote.Sampled.RunHeld q { log := (run.log.inside 2).inside 5 }) ∧
    (∃ q, Core.Onsite.wiped.paramsIn pp.2.2.2.2.2.2.1 (x.stated Core.Onsite.wiped.hosted.spec.id) = .ok q ∧
      Wipe.RunHeld q { log := (run.log.inside 2).inside 6 }) ∧
    Properties.Remote.Joined.PolicyTied x.values { log := (run.log.inside 2).inside 1 } ∧
    Properties.Remote.Joined.WorkTied x.values { log := (run.log.inside 2).inside 3 } ∧
    Properties.Remote.Joined.SampledTied x.values { log := (run.log.inside 2).inside 5 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Device)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => OnsiteHeld pp run) 0

end Properties.Onsite.Joined
