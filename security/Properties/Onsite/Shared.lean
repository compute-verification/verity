module

public import Properties.Remote.Joined
public import Properties.Onsite.Wipe
public import CoreOnsite

/-!
# On site's list, and on site's spec, are sound for remote's three entries' runs, and for the ties between them

On site's list holds remote's three entries (`Core.Remote.V1.policyOf`, `workOf`, `sampledOf`) at its own `tied` and
`ties` (`Core.Onsite.tied`, `Core.Onsite.ties`), at places 1, 3 and 5 of its entries; on site's spec says the list's
statement first and holds the list's run at place 2. `Policy.ListHolds`, `Work.ListHolds`, `Work.ListMembersHold`,
`Sampled.ListHolds`: the list of on site's entries is sound at 0 for each entry's own `RunHeld`
(`Properties.Remote.Policy.RunHeld`, `Properties.Remote.Work.RunHeld` and `MembersHeld`,
`Properties.Remote.Sampled.RunHeld`) of its run inside the list's, at the parameters the entry takes from the list's
statement. `Policy.OnsiteHolds`, `Work.OnsiteHolds`, `Work.OnsiteMembersHold`, `Sampled.OnsiteHolds`: so is on site's
spec, for the same of the entry's run inside the list's run inside it. `TiesHold`: on site's spec is sound at 0 for the
three runs each tying to the values of the statement the verifier holds at place 0, as remote's do
(`Properties.Remote.Joined.PolicyTied`, `WorkTied`, `SampledTied`), through on site's ties `Core.Remote.V1.run` and
`Core.Remote.V1.executionPhase`; on site's own tie `Core.Onsite.store`, between PoUS and PoUB, is not among them.
`OnsiteHolds`: on site's spec is sound at 0 for the three runs on one statement and their ties (`OnsiteHeld`).
Each holds on every device, so it says nothing of how coins were made or of time on a real clock.
-/

@[expose] public section

namespace Properties.Onsite.Shared

open Core Core.Spec
open Lean (Json)

/-- On site's entries' specs, as its list holds them. -/
abbrev specs : List Spec := Hosteds.specs (Core.Onsite.entries.map Composition.Entry.listed)

/-- The policy's entry in on site's list. -/
abbrev policy : Composition.Entry := Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties

/-- Pearl+'s entry in on site's list. -/
abbrev work : Composition.Entry := Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties

/-- SPOT's entry in on site's list. -/
abbrev sampled : Composition.Entry := Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties

namespace Policy

/-- **The list of on site's entries is sound at 0** for `RunHeld` of the policy's run inside it, at place 1, up to its
bit, at the parameters the policy's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, policy.paramsIn pp.2.1 x.2.1 = .ok q ∧
        Properties.Remote.Policy.RunHeld q (resultOf (run.log.inside 1))) 0

/-- **What on site's run establishes of the policy's**: the verifier holds the list's statement `x` the prover said at
place 0, the policy's parameters are `pp` with what they take from `x`, and `RunHeld` at them holds of what the run
holds inside the list's run, at place 2, inside the policy's, at place 1. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, policy.paramsIn pp (x.stated policy.hosted.spec.id) = .ok q ∧
      Properties.Remote.Policy.RunHeld q { log := (run.log.inside 2).inside 1 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.1 run) 0

end Policy

namespace Work

/-- **The list of on site's entries is sound at 0** for `RunHeld` of Pearl+'s run inside it, at place 3, up to its bit,
at the parameters Pearl+'s entry takes from its statement and on that statement's outputs, on every device family and
for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp.2.2.2.1 x.2.2.2.1 = .ok q ∧
        Properties.Remote.Work.RunHeld q x.2.2.2.1.outputs (resultOf (run.log.inside 3))) 0

/-- **The list of on site's entries is sound at 0 for each matrix multiplication inside Pearl+'s run**: for
`MembersHeld` of Pearl+'s run inside it, at place 3, up to its bit, at the parameters Pearl+'s entry takes from its
statement, on every device family and for every fuel. -/
def ListMembersHold : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp.2.2.2.1 x.2.2.2.1 = .ok q ∧
        Properties.Remote.Work.MembersHeld q (resultOf (run.log.inside 3))) 0

/-- **What on site's run establishes of Pearl+'s**: the verifier holds the list's statement `x` the prover said at
place 0, Pearl+'s parameters are `pp` with what they take from `x`, and `RunHeld` at them, on `x`'s outputs, holds of
what the run holds inside the list's run, at place 2, inside Pearl+'s, at place 3. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, work.paramsIn pp (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.RunHeld q (x.stated work.hosted.spec.id).outputs { log := (run.log.inside 2).inside 3 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.2.2.1 run) 0

/-- **What on site's run establishes of each matrix multiplication inside Pearl+'s**: as `OnsiteHeld`, with
`MembersHeld` in place of `RunHeld`. -/
def OnsiteMembersHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, work.paramsIn pp (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.MembersHeld q { log := (run.log.inside 2).inside 3 }

/-- **On site's spec is sound at 0 for each matrix multiplication inside Pearl+'s run**: for `OnsiteMembersHeld` of
its run, on every device family and for every fuel. -/
def OnsiteMembersHold : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel (fun run => OnsiteMembersHeld pp.2.2.2.1 run) 0

end Work

namespace Sampled

/-- **The list of on site's entries is sound at 0** for `RunHeld` of SPOT's run inside it, at place 5, up to its bit,
at the parameters SPOT's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (device : Party → Nat → Device) (fuel : Nat),
    (Spec.list specs).SoundFor pp x device fuel
      (fun run => ∃ q, sampled.paramsIn pp.2.2.2.2.2.1 x.2.2.2.2.2.1 = .ok q ∧
        Properties.Remote.Sampled.RunHeld q (resultOf (run.log.inside 5))) 0

/-- **What on site's run establishes of SPOT's**: the verifier holds the list's statement `x` the prover said at place
0, SPOT's parameters are `pp` with what they take from `x`, and `RunHeld` at them holds of what the run holds inside
the list's run, at place 2, inside SPOT's, at place 5. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, sampled.paramsIn pp (x.stated sampled.hosted.spec.id) = .ok q ∧
      Properties.Remote.Sampled.RunHeld q { log := (run.log.inside 2).inside 5 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.2.2.2.2.1 run) 0

end Sampled

/-- **What on site's run ties**: the verifier holds the list's statement `x` the prover said at place 0, and the
policy's, Pearl+'s and SPOT's runs inside the list's run, at places 1, 3 and 5 of it, each tie to `x`'s values: the
policy's and SPOT's commitments' digests and the record Pearl+'s commitment names are its `record`, and the record the
policy's is chained right after and the digest of Pearl+'s window record are its `window`. PoUS's and PoUB's store
(`Core.Onsite.store`) is not among them. -/
def TiesHeld (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    Properties.Remote.Joined.PolicyTied x.values { log := (run.log.inside 2).inside 1 } ∧
    Properties.Remote.Joined.WorkTied x.values { log := (run.log.inside 2).inside 3 } ∧
    Properties.Remote.Joined.SampledTied x.values { log := (run.log.inside 2).inside 5 }

/-- **On site's spec is sound at 0** for `TiesHeld` of its run, on every device family and for every fuel. -/
def TiesHold : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel TiesHeld 0

/-- **What on site's run establishes of remote's three entries, on one statement**: the verifier holds the list's
statement `x` the prover said at place 0; at the parameters each entry takes from `x`, the policy's run inside the
list's run is `Properties.Remote.Policy.RunHeld`, Pearl+'s is `Properties.Remote.Work.RunHeld` on `x`'s outputs and
`Properties.Remote.Work.MembersHeld`, and SPOT's is `Properties.Remote.Sampled.RunHeld`; and the three runs tie to
`x`'s values as `TiesHeld` says. -/
def OnsiteHeld (pp : Wipe.onsite.Params) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    (∃ q, policy.paramsIn pp.2.1 (x.stated policy.hosted.spec.id) = .ok q ∧
      Properties.Remote.Policy.RunHeld q { log := (run.log.inside 2).inside 1 }) ∧
    (∃ q, work.paramsIn pp.2.2.2.1 (x.stated work.hosted.spec.id) = .ok q ∧
      Properties.Remote.Work.RunHeld q (x.stated work.hosted.spec.id).outputs { log := (run.log.inside 2).inside 3 } ∧
      Properties.Remote.Work.MembersHeld q { log := (run.log.inside 2).inside 3 }) ∧
    (∃ q, sampled.paramsIn pp.2.2.2.2.2.1 (x.stated sampled.hosted.spec.id) = .ok q ∧
      Properties.Remote.Sampled.RunHeld q { log := (run.log.inside 2).inside 5 }) ∧
    Properties.Remote.Joined.PolicyTied x.values { log := (run.log.inside 2).inside 1 } ∧
    Properties.Remote.Joined.WorkTied x.values { log := (run.log.inside 2).inside 3 } ∧
    Properties.Remote.Joined.SampledTied x.values { log := (run.log.inside 2).inside 5 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Wipe.onsite.Params) (x : Wipe.onsite.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Wipe.onsite.SoundFor pp x device fuel (fun run => OnsiteHeld pp run) 0

end Properties.Onsite.Shared
