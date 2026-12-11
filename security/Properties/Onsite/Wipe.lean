module

public import Properties.Spec.Sound
public import Properties.Pous.Component
public import CoreOnsite

/-!
# The wipe's spec is sound for the wipe's run

`Wipe.spec` is the wipe's run by its own rounds (`MemoryAttester.WipeSpec.spec`) under the wipe's check
(`MemoryAttester.WipeProtocol.protocol`), as on site's list holds it (`Core.Onsite.wiped`). `Wipe.RunHeld`: the
verifier holds a message at place 0, the session id it flipped, and one at `recordAt + 2`, the evidence the prover
relayed; the case the last round reads off those two (`MemoryAttester.WipeSpec.case`) decodes to parameters, a
commitment and evidence of which `Pous.Component.WipeAccepts` concludes: the commitment is of the parameters' server and
session, and the evidence holds a signed session that is `WipeChecked` under the parameters' keys. `Wipe.Holds`: the
spec is sound at 0 for `RunHeld` of its run up to its bit, at every parameters, statement, device family and fuel.
`Wipe.OnsiteHolds`: so is on site's spec, which says the list's statement first, for the wipe's run inside the list's
run inside it, at the parameters the wipe's entry takes from that statement.
Each holds on every device, so it says nothing of who signed the session or of time on a real clock.
-/

@[expose] public section

namespace Properties.Onsite

/-- On site's entries' specs, as its list holds them. -/
abbrev specs : List Core.Spec := Core.Hosteds.specs (Core.Onsite.entries.map Core.Composition.Entry.listed)

end Properties.Onsite

namespace Properties.Onsite.Wipe

open Core Core.Spec
open Lean (Json)
open MemoryAttester

/-- **The wipe's run as a spec**, under the wipe's check. -/
abbrev spec : Spec := WipeSpec.spec WipeProtocol.protocol

/-- **What the wipe's run establishes**: what the verifier holds of `run` at place 0, `s`, and at `recordAt pp + 2`,
`e`, give the case the last round reads, the check's params at `s`'s bytes, the commitment `pp` and `s`'s bytes make,
and `e`'s bytes; these decode, under the wipe's decoders, to `p`, `c` and `ev`; `c` is of `p`'s server and session, and
`ev` holds a signed session that is `WipeChecked` against `c` under `p`'s keys. -/
def RunHeld (pp : WipeSpec.Params) (run : Run) : Prop :=
  ∃ s e : Entry, (run.log.of .verifier).message WipeSpec.SESSION_AT = some s ∧
    (run.log.of .verifier).message (WipeSpec.recordAt pp + 2) = some e ∧
    ∃ params committed : ByteArray,
      WipeSpec.text (WipeProtocol.Params.toJson ⟨pp.server, s.bytes, pp.trusted⟩) = .ok params ∧
      WipeSpec.text (WipeSpec.commitment pp s.bytes).toJson = .ok committed ∧
      ∃ p c ev, (canonicalJson params >>= WipeProtocol.decodeParams) = .ok p ∧
        WipeProtocol.decodeCommitment committed = .ok c ∧ WipeProtocol.decodeEvidence e.bytes = .ok ev ∧
        c.server = p.server ∧ c.session = p.session ∧
        ∃ signed, ev.signed = some signed ∧ Pous.Component.WipeChecked SCHEMES p.trusted.toList signed c

/-- **The wipe's spec is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def Holds : Prop :=
  ∀ (pp : WipeSpec.Params) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat),
    spec.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- On site's spec: the prover says the statement, and then there is one run of the list of its entries on it. -/
abbrev onsite : Spec := Core.Onsite.list.spec

/-- **What on site's run establishes of the wipe**: the verifier holds the statement `x` the prover said, read at
place 0, the wipe's parameters are `pp` with what they take from `x` (`Core.Composition.Entry.paramsIn`), and
`RunHeld` at them holds of what the run holds inside the list's run, at place 2, inside the wipe's, at place 6. -/
def OnsiteHeld (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, Core.Onsite.wiped.paramsIn pp (x.stated Core.Onsite.wiped.hosted.spec.id) = .ok q ∧
      RunHeld q { log := (run.log.inside 2).inside 6 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : onsite.Params) (x : onsite.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    onsite.SoundFor pp x device fuel (fun run => OnsiteHeld pp.2.2.2.2.2.2.1 run) 0

end Properties.Onsite.Wipe
