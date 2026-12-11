module

public import Properties.Spec.Sound
public import Properties.Pouw.PearlPlus
public import Properties.Remote.Policy

/-!
# Pearl+'s run after serving is sound for what its verifier holds

`Work.spec` is Pearl+'s run after the epoch is served (`PouwVerifier.PearlPlus.RunSpec.afterServing`), the spec remote's
list hosts for work. `Work.PlanHeld`: the kept salt commitment, the run's commitment and the sample's commitment and
opening the verifier holds give the check's params, its commitment and the plan (`RunSpec.planOf`). `Work.RunHeld`: so,
`plan` accepts the check's input, the prover's claim decodes, the verifier holds accept for the run of `forEach(matmul)`
inside it, every tile the plan opens is placed, and the statement is what the run publishes. `Work.Holds`: the spec is
sound at 0 for `RunHeld`; `Work.Planned` adds, of the plan, whatever holds of every plan `plan` gives
(`PlanMeans`'s conclusion among them). `Work.UnitHolds`: one matrix multiplication's spec (`MatmulSpec.spec`) is sound
at 0 for `UnitHeld`, each statement tile opened and checked as the statement says of its inert-work bound, and
`Work.MembersHold`: the run after serving is sound at 0 for `UnitHeld` of each member of its run of `forEach(matmul)`.
`Work.ListedHolds`, `Work.ListHolds`, `Work.RemoteHolds`: Pearl+'s entry as remote's list holds it, the list of
remote's entries and remote's spec are sound at 0 for `RunHeld` of Pearl+'s run inside them, at the parameters its
entry takes from the list's statement and on that statement's outputs; `Work.ListedMembersHold`,
`Work.ListMembersHold` and `Work.RemoteMembersHold` are the same for `MembersHeld`.
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec PouwVerifier.PearlPlus
open Lean (Json)

/-- **Pearl+'s run after the epoch is served**, as remote's list hosts it. -/
abbrev spec : Spec := RunSpec.afterServing

/-- **The plan a run opens**: the verifier holds the kept salt commitment, the run's commitment C and the sample's
commitment and opening at their places; the first decodes to a salt commitment, and `RunSpec.planOf` on it and the
other three gives the check's params `p`, its commitment `c` and the plan `pl`. -/
def PlanHeld (pp : RunSpec.After) (run : Run) (p : PouwVerifier.PearlPlus.Protocol.Params)
    (c : PouwVerifier.PearlPlus.Protocol.Commitment) (pl : Plan) : Prop :=
  ∃ kept sent coins opening : Entry,
    (run.log.of .verifier).message RunSpec.KEPT = some kept ∧
    (run.log.of .verifier).message RunSpec.RUN = some sent ∧
    (run.log.of .verifier).message RunSpec.SAMPLE_COINS = some coins ∧
    (run.log.of .verifier).message RunSpec.SAMPLE_OPEN = some opening ∧
    ∃ salt, RunSpec.commitmentOf kept.bytes = .ok salt ∧
      RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes = .ok (p, c, pl)

/-- **What the run after serving establishes**: the run opens the plan `pl` at the check's params `p` and commitment `c`
(`PlanHeld`), so `plan` accepts that input; the prover's claim the verifier holds decodes to `claims`; the verifier
holds accept for the run inside at `MATMULS`; the plan numbers each tile it opens; and the statement `x` is what the
run publishes, up to canonical JSON. -/
def RunHeld (pp : RunSpec.After) (x : Json) (run : Run) : Prop :=
  ∃ p c pl, PlanHeld pp run p c pl ∧ plan (PouwVerifier.PearlPlus.Protocol.inputOf p c) = .ok pl ∧
    ∃ claimed : Entry, ∃ claims, (run.log.of .verifier).message RunSpec.CLAIMS = some claimed ∧
      RunSpec.claimsOf pl claimed.bytes = .ok claims ∧
      (∃ e ∈ run.log.of .verifier, e.run = [RunSpec.MATMULS] ∧ e.sender = .verifier ∧ e.receivers = [] ∧
        e.bytes = ACCEPT) ∧
      (∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) ∧
      ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s

/-- **Pearl+'s run after serving is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for
every fuel. -/
def Holds : Prop :=
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp x (resultOf run.log)) 0

/-- **An accepted run's plan has what every plan `plan` gives has**: for each `Q` of every plan `plan` gives on its
input (`PlanMeans`'s conclusion, where `PlanMeans` holds), the run after serving is sound at 0 for `RunHeld` and `Q`
of the plan it opens at the check's input. -/
def Planned : Prop :=
  ∀ Q : Input → Plan → Prop, (∀ i pl, plan i = .ok pl → Q i pl) →
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp x (resultOf run.log) ∧
      ∀ p c pl, PlanHeld pp (resultOf run.log) p c pl → Q (PouwVerifier.PearlPlus.Protocol.inputOf p c) pl) 0

/-! ## One matrix multiplication -/

/-- The file of a manifest entry among the files the prover sent, as the unit's check finds it: by its path among the
tiles' entries (`MatmulSpec.entries`), `held` to its entry. -/
def fileOf (x : MatmulSpec.Statement) (got : Array ByteArray) (spec : Json) : Except String ByteArray := do
  let some data := ((MatmulSpec.entries x).map MatmulSpec.pathOf |>.zip got.toList).lookup (MatmulSpec.pathOf spec)
    | throw s!"FileNotFoundError: {MatmulSpec.pathOf spec}"
  held spec data

/-- **What the unit's run establishes**: the verifier holds the prover's files at place 0, one for each of the tiles'
entries; the pass has the statement's matrix multiplication; and each statement tile is the verifier's own tile of
it, opens from those files, and `checkTile` on the fixed operand's noise (`noiseOf`) passes it where the statement
says it is not over its inert-work bound, and finds it over that bound where the statement says it is. -/
def UnitHeld (x : MatmulSpec.Statement) (run : Run) : Prop :=
  ∃ files : Entry, (run.log.of .verifier).message 0 = some files ∧
    ∃ got, Core.Protocol.unframe files.bytes = .ok got ∧ got.size = (MatmulSpec.entries x).length ∧
      (∃ r, x.pass.records[x.position]? = some r) ∧
      ∀ tid ∈ x.tiles, ∃ rows cols o, x.pass.tile? tid = some (x.position, rows, cols) ∧
        opening x.manifest x.pass (fileOf x got) tid = .ok o ∧
        (tid ∉ x.over ∧ checkTile x.pass (Properties.Pouw.PearlPlus.noiseOf x.pass tid) tid o = .pass ∨
          tid ∈ x.over ∧ ∃ why, checkTile x.pass (Properties.Pouw.PearlPlus.noiseOf x.pass tid) tid o =
            .overInertBound why)

/-- **The unit is sound at 0** for `UnitHeld` of its run up to its bit, on every device family and for every fuel. -/
def UnitHolds : Prop :=
  ∀ (x : MatmulSpec.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    MatmulSpec.spec.SoundFor () x device fuel (fun run => UnitHeld x (resultOf run.log)) 0

/-- **What the run after serving establishes of each matrix multiplication inside**: the run opens the plan `pl` at
the check's params `p` and commitment `c` (`PlanHeld`), the prover's claim the verifier holds decodes to `claims`, and
each member of the run of `forEach(matmul)` inside (`RunSpec.members`) has `UnitHeld` of what the run holds inside it. -/
def MembersHeld (pp : RunSpec.After) (run : Run) : Prop :=
  ∃ p c pl, PlanHeld pp run p c pl ∧
    ∃ claimed : Entry, ∃ claims, (run.log.of .verifier).message RunSpec.CLAIMS = some claimed ∧
      RunSpec.claimsOf pl claimed.bytes = .ok claims ∧
      ∀ j (hj : j < (RunSpec.members c pl claims).length),
        UnitHeld (RunSpec.members c pl claims)[j] { log := (run.log.inside RunSpec.MATMULS).inside j }

/-- **Pearl+'s run after serving is sound at 0 for each matrix multiplication inside**: for `MembersHeld` of its run,
on every device family and for every fuel. -/
def MembersHold : Prop :=
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => MembersHeld pp run) 0

/-! ## In remote's list -/

/-- Pearl+'s entry in remote's list, its parameters taking what serving made from the list's statement. -/
abbrev work : Composition.Entry := Remote.V1.workOf Remote.V1.tied Remote.V1.ties

/-- **Pearl+'s entry, as remote's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on the statement's outputs, on every device family and for every fuel. -/
def ListedHolds : Prop :=
  ∀ (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    work.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp x = .ok q ∧ RunHeld q x.outputs (resultOf run.log)) 0

/-- **The list of remote's entries is sound at 0** for `RunHeld` of Pearl+'s run inside it, up to its bit, at the
parameters Pearl+'s entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.all Policy.specs).Params) (x : (Spec.all Policy.specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp.2.1 x.2.1 = .ok q ∧ RunHeld q x.2.1.outputs (resultOf (run.log.inside 1))) 0

/-- **What remote's run establishes of Pearl+'s**: the verifier holds the list's statement `x` the prover said at
place 0, Pearl+'s parameters are `pp` with what they take from `x` (`Core.Composition.Entry.paramsIn`), and
`RunHeld` at them, on `x`'s outputs, holds of what the run holds inside the list's run, at place 1, inside Pearl+'s,
at place 1. -/
def RemoteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, work.paramsIn pp (x.stated work.hosted.spec.id) = .ok q ∧
      RunHeld q (x.stated work.hosted.spec.id).outputs { log := (run.log.inside 1).inside 1 }

/-- **Remote's spec is sound at 0** for `RemoteHeld` of its run, on every device family and for every fuel. -/
def RemoteHolds : Prop :=
  ∀ (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    Policy.remote.SoundFor pp x device fuel (fun run => RemoteHeld pp.2.1 run) 0

/-- **Pearl+'s entry, as remote's list holds it, is sound at 0 for each matrix multiplication inside**: for
`MembersHeld` of its run up to its bit at the parameters it takes from the statement, on every device family and for
every fuel. -/
def ListedMembersHold : Prop :=
  ∀ (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    work.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp x = .ok q ∧ MembersHeld q (resultOf run.log)) 0

/-- **The list of remote's entries is sound at 0 for each matrix multiplication inside Pearl+'s run**: for
`MembersHeld` of Pearl+'s run inside it, up to its bit, at the parameters Pearl+'s entry takes from its statement, on
every device family and for every fuel. -/
def ListMembersHold : Prop :=
  ∀ (pp : (Spec.all Policy.specs).Params) (x : (Spec.all Policy.specs).Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    (Spec.all Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, work.paramsIn pp.2.1 x.2.1 = .ok q ∧ MembersHeld q (resultOf (run.log.inside 1))) 0

/-- **What remote's run establishes of each matrix multiplication inside Pearl+'s**: as `RemoteHeld`, with
`MembersHeld` in place of `RunHeld`. -/
def RemoteMembersHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, work.paramsIn pp (x.stated work.hosted.spec.id) = .ok q ∧
      MembersHeld q { log := (run.log.inside 1).inside 1 }

/-- **Remote's spec is sound at 0 for each matrix multiplication inside Pearl+'s run**: for `RemoteMembersHeld` of
its run, on every device family and for every fuel. -/
def RemoteMembersHold : Prop :=
  ∀ (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    Policy.remote.SoundFor pp x device fuel (fun run => RemoteMembersHeld pp.2.1 run) 0

end Properties.Remote.Work
