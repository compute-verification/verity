module

public import Properties.Onsite.Space
public import Properties.Onsite.Wipe

/-!
# On site's spec is sound for PoUS's and the wipe's runs on one statement

`OnsiteHeld`: the verifier holds the list's statement `x` the prover said at place 0, and at the parameters each entry
takes from `x`, PoUS's run inside the list's run is `Space.RunHeld` and the wipe's is `Wipe.RunHeld`. `OnsiteHolds`:
on site's spec is sound at 0 for it, on every device family and for every fuel. On site's ties name no value the
wipe's run reads, so none ties the two runs. Each holds on every device, so it says nothing of who signed a session,
of time on a real clock, or that the store was held.
-/

@[expose] public section

namespace Properties.Onsite.Joined

open Core Core.Spec
open Lean (Json)

/-- **What on site's run establishes of PoUS and the wipe, on one statement**: the verifier holds the list's statement
`x` the prover said at place 0; at the parameters each entry takes from `x` (`Core.Composition.Entry.paramsIn`), PoUS's
run inside the list's run, at place 2, is `Space.RunHeld`, and the wipe's, at place 6, is `Wipe.RunHeld`. -/
def OnsiteHeld (pp : Core.Onsite.list.spec.Params) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.Statement.read e.bytes = .ok x ∧
    (∃ q, Core.Onsite.space.paramsIn pp.2.2.1 (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      Space.RunHeld q { log := (run.log.inside 2).inside 2 }) ∧
    ∃ q, Core.Onsite.wiped.paramsIn pp.2.2.2.2.2.2.1 (x.stated Core.Onsite.wiped.hosted.spec.id) = .ok q ∧
      Wipe.RunHeld q { log := (run.log.inside 2).inside 6 }

/-- **On site's spec is sound at 0** for `OnsiteHeld` of its run, on every device family and for every fuel. -/
def OnsiteHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Device)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => OnsiteHeld pp run) 0

end Properties.Onsite.Joined
