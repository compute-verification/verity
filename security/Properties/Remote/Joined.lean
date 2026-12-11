module

public import Properties.Remote.Policy
public import Properties.Remote.Work
public import Properties.Remote.Sampled

/-!
# Remote's spec is sound for its three entries' runs on one statement, and the values they name alike

Remote's list states the values its subprotocols must name alike, each once, by name (`Core.Composition.ListStatement`):
`record`, the run's registration record, which the policy and SPOT commit to (`Core.Remote.V1.tied`) and Pearl+'s run
names (`Core.Remote.V1.run`), and `window`, the window record W Pearl+'s passes are held to, which the policy's record
is chained right after (`Core.Remote.V1.executionPhase`). Each entry's last round holds the case its run makes to the
statement's value at each of its readers (`Core.Composition.entry`, `Core.Composition.named`).

`PolicyTied`, `WorkTied`, `SampledTied`: what an entry's run ties, read off its commitment as the verifier holds it.
`TiesHeld`: the three runs inside remote's run each tie to the values of the statement the verifier holds at place 0;
`TiesHold`: remote's spec is sound at 0 for it. `RemoteHeld`: on that one statement, the policy's run is
`Policy.RunHeld`, Pearl+'s `Work.RunHeld` and `Work.MembersHeld`, SPOT's `Sampled.RunHeld`, each at the parameters its
entry takes from the statement, and the three runs tie; `RemoteHolds`: remote's spec is sound at 0 for it, on every
device family and for every fuel.
-/

@[expose] public section

namespace Properties.Remote.Joined

open Core Core.Spec
open Lean (Json)

/-- **What the policy's run ties** to the statement's `values`: the verifier holds the policy's commitment at place 0,
which decodes under the policy's decoder to the run's record `c`; `c`'s digest is the statement's `record`, and the
record `c` is chained right after (its `previous`, the empty string where it names none) is the statement's `window`. -/
def PolicyTied (values : List (String × ByteArray)) (run : Run) : Prop :=
  ∃ e : Entry, (run.log.of .verifier).message 0 = some e ∧ ∃ c,
    InferenceOnlyVerifier.Protocol.commitmentOf e.bytes = .ok c ∧
    values.lookup Composition.RECORD = some c.digest ∧
    values.lookup Remote.V1.executionPhase.what =
      some (((c.record.getObjValAs? String "previous").toOption.bind fun s => (Flock.unhex s).toOption).getD .empty)

/-- **What Pearl+'s run ties** to the statement's `values`: the verifier holds Pearl+'s commitment at its place, which
decodes under Pearl+'s decoder to `c`; the record `c` names is the statement's `record`, and the digest of the window
record W `c`'s passes are held to is the statement's `window`. -/
def WorkTied (values : List (String × ByteArray)) (run : Run) : Prop :=
  ∃ e : Entry, (run.log.of .verifier).message PouwVerifier.PearlPlus.RunSpec.RUN = some e ∧ ∃ c,
    PouwVerifier.PearlPlus.Protocol.commitmentOf e.bytes = .ok c ∧
    values.lookup Composition.RECORD = some c.record ∧ values.lookup Remote.V1.executionPhase.what = some c.windowDigest

/-- **What SPOT's run ties** to the statement's `values`: the verifier holds the registration record at its place,
which decodes under SPOT's decoder to `c`, whose digest is the statement's `record`. -/
def SampledTied (values : List (String × ByteArray)) (run : Run) : Prop :=
  ∃ e : Entry, (run.log.of .verifier).message VStar.Recursive.SampledRun.RECORD = some e ∧ ∃ c,
    Spot.OneStage.commitmentOf e.bytes = .ok c ∧ values.lookup Composition.RECORD = some c.digest

/-- **What remote's run ties**: the verifier holds the list's statement `x` the prover said at place 0, and the
policy's, Pearl+'s and SPOT's runs inside the list's run, at places 0, 1 and 2 of it, each tie to `x`'s values. -/
def TiesHeld (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    PolicyTied x.values { log := (run.log.inside 1).inside 0 } ∧
    WorkTied x.values { log := (run.log.inside 1).inside 1 } ∧
    SampledTied x.values { log := (run.log.inside 1).inside 2 }

/-- **Remote's spec is sound at 0** for `TiesHeld` of its run, on every device family and for every fuel. -/
def TiesHold : Prop :=
  ∀ (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    Policy.remote.SoundFor pp x device fuel TiesHeld 0

/-- **What remote's run establishes of its three entries, on one statement**: the verifier holds the list's statement
`x` the prover said at place 0; at the parameters each entry takes from `x` (`Core.Composition.Entry.paramsIn`), the
policy's run inside the list's run is `Policy.RunHeld`, Pearl+'s is `Work.RunHeld` on `x`'s outputs and
`Work.MembersHeld`, and SPOT's is `Sampled.RunHeld`; and the three runs tie to `x`'s values (`PolicyTied`, `WorkTied`,
`SampledTied`). -/
def RemoteHeld (pp : Policy.remote.Params) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    (∃ q, Policy.policy.paramsIn pp.1 (x.stated Policy.policy.hosted.spec.id) = .ok q ∧
      Policy.RunHeld q { log := (run.log.inside 1).inside 0 }) ∧
    (∃ q, Work.work.paramsIn pp.2.1 (x.stated Work.work.hosted.spec.id) = .ok q ∧
      Work.RunHeld q (x.stated Work.work.hosted.spec.id).outputs { log := (run.log.inside 1).inside 1 } ∧
      Work.MembersHeld q { log := (run.log.inside 1).inside 1 }) ∧
    (∃ q, Sampled.sampled.paramsIn pp.2.2.1 (x.stated Sampled.sampled.hosted.spec.id) = .ok q ∧
      Sampled.RunHeld q { log := (run.log.inside 1).inside 2 }) ∧
    PolicyTied x.values { log := (run.log.inside 1).inside 0 } ∧
    WorkTied x.values { log := (run.log.inside 1).inside 1 } ∧
    SampledTied x.values { log := (run.log.inside 1).inside 2 }

/-- **Remote's spec is sound at 0** for `RemoteHeld` of its run, on every device family and for every fuel. -/
def RemoteHolds : Prop :=
  ∀ (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    Policy.remote.SoundFor pp x device fuel (fun run => RemoteHeld pp run) 0

end Properties.Remote.Joined
