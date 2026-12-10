module

public import Properties.Spec.Sound
public import Properties.Pous.Component
public import CoreOnsite

/-!
# PoUS's spec is sound for PoUS's run

`Space.spec` is PoUS's run by its own rounds (`PousVerifier.RunSpec.spec`) under PoUS's run check
(`PousVerifier.RunProtocol.protocol`), as on site's list holds it (`Core.Onsite.space`). `Space.RunHeld`: the verifier
holds a message at place 0, the session id it flipped, and one at `recordAt + 2`, the evidence the prover relayed; the
case the last round reads off those two (`PousVerifier.RunSpec.case`) decodes to parameters, setup outputs and evidence
of which `Pous.Component.RunAccepts` concludes `AcceptedAt` at the parameters' point, keys and session id (it leaves
out what the check publishes and profiles, which read no case). `Space.Holds`: the spec is sound at 0 for `RunHeld` of
its run up to its bit, at every parameters, statement, device family and fuel. `Space.OnsiteHolds`: so is on site's
spec, which says the list's statement first, for PoUS's run inside the list's run inside it, at the parameters PoUS's
entry takes from that statement.
Each holds on every device, so it says nothing of who signed the session, of time on a real clock, or that the store
was held.
-/

@[expose] public section

namespace Properties.Onsite.Space

open Core Core.Spec
open Lean (Json)
open PousVerifier

/-- **PoUS's run as a spec**, under PoUS's run check. -/
abbrev spec : Spec := RunSpec.spec RunProtocol.protocol

/-- **What PoUS's run establishes**: what the verifier holds of `run` at place 0, `s`, and at `recordAt pp + 2`, `e`,
give the case the last round reads, the check's params at `s`'s bytes, the setup outputs `pp` names, and `e`'s bytes;
these decode, under PoUS's decoders, to `p`, `pub` and `ev`, and the setup and the composed check accept `ev`'s `C*`,
table and session against `pub` at `p`'s point, keys and session id (`Pous.EndToEnd.AcceptedAt`). -/
def RunHeld (pp : RunSpec.Params) (run : Run) : Prop :=
  ∃ s e : Entry, (run.log.of .verifier).message RunSpec.SESSION_AT = some s ∧
    (run.log.of .verifier).message (RunSpec.recordAt pp + 2) = some e ∧
    ∃ params setup : ByteArray,
      RunSpec.text (RunProtocol.Params.toJson ⟨pp.point, s.bytes, pp.trusted⟩) = .ok params ∧
      RunSpec.text pp.setup.toJson = .ok setup ∧
      ∃ p pub ev, (canonicalJson params >>= RunProtocol.decodeParams) = .ok p ∧
        RunProtocol.decodeCommitment setup = .ok pub ∧ RunProtocol.decodeEvidence e.bytes = .ok ev ∧
        Pous.EndToEnd.AcceptedAt p.point p.trusted.toList ev.setup.commitment ev.setup.store pub ev.digests
          ev.session p.sessionId

/-- **PoUS's spec is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def Holds : Prop :=
  ∀ (pp : RunSpec.Params) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- **What on site's run establishes of PoUS**: the verifier holds the statement `x` the prover said, read at place 0,
PoUS's parameters are `pp` with what they take from `x` (`Core.Composition.Entry.paramsIn`), and `RunHeld` at them
holds of what the run holds inside the list's run, at place 2, inside PoUS's, at place 2. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, Core.Onsite.space.paramsIn pp (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      RunHeld q { log := (run.log.inside 2).inside 2 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.2.1 run) 0

end Properties.Onsite.Space
