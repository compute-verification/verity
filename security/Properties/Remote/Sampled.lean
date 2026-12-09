module

public import Properties.Spec.Sound
public import Properties.Remote
public import Properties.Remote.Policy

/-!
# SPOT's run, and remote's, are sound for what its check accepted

`Sampled.spec` is SPOT's run by its own rounds (`VStar.Recursive.SampledRun.spec`), the spec remote's list hosts for
SPOT: the prover sends the registration record, the verifier's device answers the challenger's record of the coins
(`VStar.Recursive.SampledRun.COINS`), and the prover sends the evidence and the blobs; the last round holds the
evidence's coins to that answer and calls SPOT's check. `Sampled.RunHeld`: what the verifier holds of a run at places
0, 1 and 2, the record, the device's answer and the evidence, is such that the evidence's coins are the answer
(`VStar.Recursive.SampledRun.coinsReason`) and `Properties.Remote.StageHeld` holds of the case the list's entry makes of
the parameters, the record and the evidence. `Sampled.Holds`: the spec is sound at 0 for `RunHeld` of its run up to its
bit, at every parameters, statement, device family and fuel. `Sampled.ListedHolds`, `Sampled.ListHolds`,
`Sampled.RemoteHolds`: SPOT's entry as remote's list holds it, the list of remote's entries and remote's spec are sound
at 0 for `RunHeld` of SPOT's run inside them, at the parameters its entry takes from the list's statement. Each holds
for every device, so it says nothing of how the coins were made.
-/

@[expose] public section

namespace Properties.Remote.Sampled

open Core Core.Spec VStar.Recursive
open Lean (Json)

/-- **SPOT's run**, as remote's list hosts it. -/
abbrev spec : Spec := SampledRun.spec

/-- **What SPOT's run establishes**: the verifier holds the registration record `r`, the device's answer `c` and the
evidence `e` at their places, the evidence's coins are `c`, and `StageHeld` holds of the case of the parameters `pp`, `r`
and `e`, the parameters' text as the list's entry reads it. -/
def RunHeld (pp : ByteArray) (run : Run) : Prop :=
  ∃ r c e : Entry, (run.log.of .verifier).message SampledRun.RECORD = some r ∧
    (run.log.of .verifier).message SampledRun.COINS_AT = some c ∧
    (run.log.of .verifier).message SampledRun.EVIDENCE = some e ∧
    SampledRun.coinsReason e.bytes c.bytes = none ∧
    Properties.Remote.StageHeld
      { id := Sampled.PROTOCOL, params := (String.fromUTF8? pp).getD "", commitment := r.bytes, evidence := e.bytes }

/-- **SPOT's run is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every fuel. -/
def Holds : Prop :=
  ∀ (pp : ByteArray) (x : Json) (device : Party → Nat → Device) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- SPOT's entry in remote's list, its parameters taking what serving made from the list's statement. -/
abbrev sampled : Composition.Entry := Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties

/-- **SPOT's entry, as remote's list holds it, is sound at 0** for `RunHeld` of its run up to its bit at the
parameters it takes from the statement, on every device family and for every fuel. -/
def ListedHolds : Prop :=
  ∀ (pp : Json) (x : Composition.Stated) (device : Party → Nat → Device) (fuel : Nat),
    sampled.listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, sampled.paramsIn pp x = .ok q ∧ RunHeld q (resultOf run.log)) 0

/-- **The list of remote's entries is sound at 0** for `RunHeld` of SPOT's run inside it, up to its bit, at the
parameters SPOT's entry takes from its statement, on every device family and for every fuel. -/
def ListHolds : Prop :=
  ∀ (pp : (Spec.list Policy.specs).Params) (x : (Spec.list Policy.specs).Statement) (device : Party → Nat → Device)
    (fuel : Nat),
    (Spec.list Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, sampled.paramsIn pp.2.2.1 x.2.2.1 = .ok q ∧ RunHeld q (resultOf (run.log.inside 2))) 0

/-- **What remote's run establishes of SPOT's**: the verifier holds the list's statement `x` the prover said at place 0,
SPOT's parameters are `pp` with what they take from `x` (`Core.Composition.Entry.paramsIn`), and `RunHeld` at them
holds of what the run holds inside the list's run, at place 1, inside SPOT's, at place 2. -/
def RemoteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    ∃ q, sampled.paramsIn pp (x.stated sampled.hosted.spec.id) = .ok q ∧
      RunHeld q { log := (run.log.inside 1).inside 2 }

/-- **Remote's spec is sound at 0** for `RemoteHeld` of its run, on every device family and for every fuel. -/
def RemoteHolds : Prop :=
  ∀ (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Device) (fuel : Nat),
    Policy.remote.SoundFor pp x device fuel (fun run => RemoteHeld pp.2.2.1 run) 0

end Properties.Remote.Sampled
