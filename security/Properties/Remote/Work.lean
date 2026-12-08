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
sound at 0 for `RunHeld`; `Work.Planned` adds `PlanMeans`'s conclusion of the plan (`Work.PlanMeant`).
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

/-- **What `PlanMeans` concludes of the plan a run opens**, at the check's input `i` its params and commitment give. -/
def PlanMeant (pp : RunSpec.After) (run : Run) : Prop :=
  ∀ p c pl, PlanHeld pp run p c pl →
    let i := PouwVerifier.PearlPlus.Protocol.inputOf p c
    passesPlaced i.manifests i.rounds = none ∧ i.manifests.mapM (load i.coins) = .ok pl.passes ∧
    (∀ p ∈ pl.passes, p.salt = pl.passes[0]!.salt) ∧
    (i.testInstance = false →
      ∀ p ∈ pl.passes, p.scheme.kMin = K_MIN ∧ p.scheme.tileM = TILE ∧ p.scheme.tileN = TILE) ∧
    pl.root = runCommitment pl.passes ∧
    (∀ h, i.held = some h →
      h.commitment = pl.root ∧ pl.source = h.source ∧ (i.source = none ∨ i.source = some h.source)) ∧
    (i.held = none → i.source = some pl.source) ∧
    ∃ key drawn, PouwVerifier.PearlPlus.drawKey pl.source pl.root = .ok key ∧
      PouwVerifier.PearlPlus.draw pl.passes key i.draws = .ok drawn ∧
      pl.todo = todo pl.passes drawn ∧ pl.drawn = drawn.length ∧ pl.picks = drawn

/-- **An accepted run's plan is what `PlanMeans` says**: under `PlanMeans`, the run after serving is sound at 0 for
`RunHeld` and `PlanMeant`. -/
def Planned : Prop :=
  Properties.Pouw.PearlPlus.PlanMeans →
  ∀ (pp : RunSpec.After) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp x (resultOf run.log) ∧ PlanMeant pp (resultOf run.log)) 0

end Properties.Remote.Work
