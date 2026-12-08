module

public import Properties.Spec.Sound
public import Properties.Pouw.PearlPlus
public import CoreRemote

/-!
# Pearl+'s run after serving is sound for what its verifier holds

`Work.spec` is Pearl+'s run after the epoch is served (`PouwVerifier.PearlPlus.RunSpec.afterServing`), the spec remote's
list hosts for work. `Work.PlanHeld`: the kept salt commitment, the run's commitment and the sample's commitment and
opening the verifier holds give the check's params, its commitment and the plan (`RunSpec.planOf`). `Work.RunHeld`: so,
`plan` accepts the check's input, the prover's claim decodes, the verifier holds accept for the run of `over(matmul)`
inside it, every tile the plan opens is placed, and the statement is what the run publishes. `Work.Holds`: the spec is
sound at 0 for `RunHeld`; `Work.Planned` adds, of the plan, whatever holds of every plan `plan` gives
(`PlanMeans`'s conclusion among them). `Work.UnitHolds`: one matrix multiplication's spec (`MatmulSpec.spec`) is sound
at 0 for `UnitHeld`, each statement tile opened and checked as the statement says of its inert-work bound.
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
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp x (resultOf run.log)) 0

/-- **An accepted run's plan has what every plan `plan` gives has**: for each `Q` of every plan `plan` gives on its
input (`PlanMeans`'s conclusion, where `PlanMeans` holds), the run after serving is sound at 0 for `RunHeld` and `Q`
of the plan it opens at the check's input. -/
def Planned : Prop :=
  ∀ Q : Input → Plan → Prop, (∀ i pl, plan i = .ok pl → Q i pl) →
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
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
  ∀ (x : MatmulSpec.Statement) (device : Party → Nat → Device) (fuel : Nat),
    MatmulSpec.spec.SoundFor () x device fuel (fun run => UnitHeld x (resultOf run.log)) 0

end Properties.Remote.Work
