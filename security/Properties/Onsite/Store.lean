module

public import Properties.Spec.Sound
public import CoreOnsite

/-!
# On site's spec is sound for PoUS's and PoUB's runs on one store

On site's list states the store once, as its value `store` (`Core.Onsite.store`): the root of `C*` PoUS's setup
published, which PoUS's case reads off its commitment (its `root`), and the store PoUB's session audits, which PoUB's
case reads off its commitment (its registration's `root`). Each entry's last round holds the case its run makes to the
statement's value at each of its readers (`Core.Composition.entry`, `Core.Composition.named`). Neither commitment is a
message of its run: PoUS's case reads the setup's outputs its parameters name, and PoUB's the registration its
parameters derive from PoUS's setup (`Poub.P2RunSpec.decodeParams`), so each tie is stated over the entry's parameters.

`SpaceTied`, `BandwidthTied`: what PoUS's and PoUB's parameters tie. `StoreHeld`: the verifier holds the list's
statement `x` the prover said at place 0, and at the parameters PoUS's entry, at place 2 of the list's run, and PoUB's,
at place 4, take from `x`, each ties to `x`'s values. `StoreHolds`: on site's spec is sound at 0 for it, on every
device family and for every fuel. It holds on every device, so it says nothing of the store's bytes.
-/

@[expose] public section

namespace Properties.Onsite.Store

open Core Core.Spec
open Lean (Json)

/-- **What PoUS's run ties** to the statement's `values`, at PoUS's parameters `pp`: the commitment PoUS's case reads
is no message of the run but the setup's outputs `pp` names, as text, `setup`; it decodes under PoUS's decoder to
`c`, and `c`'s root is the statement's `store`. -/
def SpaceTied (values : List (String × ByteArray)) (pp : PousVerifier.RunSpec.Params) : Prop :=
  ∃ setup, PousVerifier.RunSpec.text pp.setup.toJson = .ok setup ∧ ∃ c,
    PousVerifier.RunProtocol.decodeCommitment setup = .ok c ∧ values.lookup Core.Onsite.store.what = some c.root

/-- **What PoUB's run ties** to the statement's `values`, at PoUB's parameters `pp`: the commitment PoUB's case reads
is no message of the run but the registration `pp` derives from PoUS's setup; it decodes under PoUB's decoder to `c`,
and the root `c`'s registration names is the statement's `store`. -/
def BandwidthTied (values : List (String × ByteArray)) (pp : Poub.P2RunSpec.Params) : Prop :=
  ∃ c, Poub.P2Protocol.decodeCommitment pp.registration = .ok c ∧
    values.lookup Core.Onsite.store.what = some c.held.reg.root

/-- **What on site's run ties of the store**: the verifier holds the list's statement `x` the prover said at place 0,
and at the parameters PoUS's entry, whose run is at place 2 of the list's run, and PoUB's, whose run is at place 4,
take from `x` (`Core.Composition.Entry.paramsIn`), each ties to `x`'s values. -/
def StoreHeld (pp : Core.Onsite.list.spec.Params) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧
    (∃ q, Core.Onsite.space.paramsIn pp.2.2.1 (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      SpaceTied x.values q) ∧
    (∃ q, Core.Onsite.bandwidth.paramsIn pp.2.2.2.2.1 (x.stated Core.Onsite.bandwidth.hosted.spec.id) = .ok q ∧
      BandwidthTied x.values q)

/-- **On site's spec is sound at 0** for `StoreHeld` of its run, on every device family and for every fuel. -/
def StoreHolds : Prop :=
  ∀ (pp : Core.Onsite.list.spec.Params) (x : Core.Onsite.list.spec.Statement) (device : Party → Nat → Capabilities)
    (fuel : Nat),
    Core.Onsite.list.spec.SoundFor pp x device fuel (fun run => StoreHeld pp run) 0

end Properties.Onsite.Store
