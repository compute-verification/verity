/-
The composite a configuration's subprotocols make (`verity run CONFIG`): onsite (`Core.Onsite.protocol`,
`verity/onsite/v1`) when they are onsite's, remote (`Core.Remote.V1.protocol`, `verity/remote/v1`) when they are
remote's, listed in any order. These two are the only composites a verifier runs: protocol soundness covers only these
two (`Verity.verifier`), so `ofIds` refuses any other set by name (an id no composite composes, one listed twice, none,
or a set that is no composite's). Both compose Pearl+'s run verdict as their work. Remote's development composite,
H1's `Core.Remote.protocol` (`verity/remote/v0`), is no composite here: `ofIds` refuses its subprotocols, since H1's
period is no composite's, and it runs only as its own development executable (`remote`).
Remote's plain sibling (`Core.HardwareDescription.Registration.Composite.plain`, the inference-only policy's rows check in v0's place)
is refused by name until its soundness is proved (`plainRefusal`): `Verity.PlainSoundness` takes the rows check's target
as a hypothesis, and no compiled check carries the rows check's id.

    product IDS id | check PARAMS COMMITMENT EVIDENCE | serve        IDS: the subprotocols' ids, comma-separated
    product spec ids | serve                                         the specs it hosts (`specs`)

The command after `IDS` is the core CLI's (`CoreProtocol.Cli`), of the composite `ofIds IDS`. After `spec` it hosts each
composite's list under the composite's id and, each under its own, the three specs that are no list: registration's
log's check and Pearl+'s run, each with its statement said first, and PoUS's setup. Registration and the setup run
before the period, and Pearl+'s parameters before an epoch is served open its salt session (`Core.Hosted.main`). These are what a party of a configuration's run walks.
-/
module

public import CoreOnsite
public import CoreOnsiteComposition
public import CoreProtocol.Cli
public import RegistrationLog.SiteLog
public import CoreRemote
public import CoreRemoteComposition
public import PousVerifier.SetupSpec
public import RegistrationLog
meta import CoreOnsite
meta import CoreOnsiteComposition
meta import CoreProtocol.Cli
meta import RegistrationLog.SiteLog
meta import CoreRemote
meta import CoreRemoteComposition
meta import PousVerifier.SetupSpec
meta import RegistrationLog

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Core.Composites

open Composition

/-- The composites, each with its subprotocols' ids. -/
def composites : List (BlobProtocol × List String) :=
  [(Core.Onsite.protocol, Core.Onsite.components.map (·.id)),
    (Core.Remote.V1.protocol, Core.Remote.V1.components.map (·.id))]

/-- Every subprotocol of some composite, by id. -/
def known : List String := (composites.flatMap (·.2)).eraseDups

/-- Why remote's plain sibling is refused, named whatever order its ids come in. -/
def plainRefusal : String :=
  s!"[{", ".intercalate Core.HardwareDescription.Registration.Composite.plain}] is remote's plain sibling, refused until its " ++
    "soundness is proved (Verity.PlainSoundness takes the rows check's target as a hypothesis)"

/-- The composite over exactly the subprotocols `ids` names, in any order, or why the list is refused. -/
def ofIds (ids : List String) : Except String BlobProtocol :=
  let plain := Core.HardwareDescription.Registration.Composite.plain
  if plain.length == ids.length && plain.all ids.contains then .error plainRefusal else
  match ids.find? (fun i => !known.contains i) with
  | some i => .error s!"{i} is no composite's subprotocol ({", ".intercalate known})"
  | none =>
    match ids.find? (fun i => ids.count i > 1) with
    | some i => .error s!"{i} is listed twice"
    | none =>
      match composites.find? (fun (_, xs) => xs.length == ids.length && xs.all ids.contains) with
      | some (P, _) => .ok P
      | none =>
        let named := composites.map fun (P, xs) => s!"{P.id}: {", ".intercalate xs}"
        .error (s!"[{", ".intercalate ids}] is no composite's subprotocols ({"; ".intercalate named})" ++
          ": protocol soundness covers only those composites")

/-- The composites as specs, each the list of its subprotocols, under the composite's id. -/
def lists : List Hosted := [Core.Onsite.list, Core.Remote.V1.list]

#guard lists.map (·.spec.id) == composites.map (·.1.id)

/-- The specs a configuration names: the lists, and the three that are no list: PoUS's setup and the registration
log's check, each run once before the period, and Pearl+'s run, which its parameters before an epoch is served run. The
check and Pearl+'s run have their statement said first. -/
def specs : List Hosted := lists ++ [PousVerifier.SetupSpec.hosted,
  PouwVerifier.PearlPlus.RunSpec.hosted.asAdaptive fun _ => Hosted.MESSAGE,
  Core.Registration.protocol.hosted.asAdaptive fun _ => Hosted.MESSAGE]

#guard specs.map (·.spec.id) == lists.map (·.spec.id) ++
  [PousVerifier.SetupProtocol.ID, s!"adaptive({PouwVerifier.PearlPlus.Protocol.protocolId})",
   s!"adaptive({Core.Registration.protocolId})"]
#guard (specs.map (·.spec.id)).eraseDups.length == specs.length
#guard (specs.drop lists.length).all (·.entries == [])

/-- `product IDS ...`: the core CLI of `ofIds IDS`; 64 when `IDS` is refused or missing. `product spec ...` hosts
`specs`. -/
def main (args : List String) : IO UInt32 := do
  match args with
  | "spec" :: rest => Core.Hosted.main specs rest
  | ids :: rest =>
    match ofIds ((ids.splitOn ",").filter (· ≠ "")) with
    | .ok P => P.main rest
    | .error e => IO.eprintln s!"product: {e}"; return 64
  | [] =>
    IO.eprintln "usage: product IDS id | check PARAMS COMMITMENT EVIDENCE | serve, or product spec ids | serve"
    return 64

private def idOf (ids : List String) : Option String := (ofIds ids).toOption.map (·.id)

private def contains (s pat : String) : Bool := (s.splitOn pat).length > 1

private def onsiteIds : List String := Core.Onsite.components.map (·.id)
private def remoteIds : List String := Core.Remote.components.map (·.id)
private def remoteV1Ids : List String := Core.Remote.V1.components.map (·.id)

#guard composites.map (·.1.id) == ["verity/onsite/v1", "verity/remote/v1"]
#guard onsiteIds.all known.contains && remoteV1Ids.all known.contains
#guard known.length == (onsiteIds ++ remoteV1Ids).eraseDups.length

-- the composites by their subprotocols, in any order, and no other set
#guard idOf onsiteIds == some "verity/onsite/v1"
#guard idOf onsiteIds.reverse == some "verity/onsite/v1"
-- H1's development composites are none: H1's period is no composite's subprotocol, so remote's development composite
-- and onsite's list with the period in Pearl+'s place are refused, naming it
private def h1OnsiteIds : List String :=
  onsiteIds.map fun i => if i == "verity/pouw/pearl-plus/v1" then "verity/pouw/period/v1" else i
#guard [remoteIds, remoteIds.reverse, h1OnsiteIds, h1OnsiteIds.reverse].all fun ids => idOf ids == none &&
  contains (match ofIds ids with | .error e => e | .ok _ => "") "verity/pouw/period/v1 is no composite's subprotocol ("
#guard !known.contains "verity/pouw/period/v1"
#guard idOf remoteV1Ids == some "verity/remote/v1"
#guard idOf remoteV1Ids.reverse == some "verity/remote/v1"
#guard idOf (remoteV1Ids ++ ["verity/pouw/period/v1"]) == none
#guard idOf [] == none
#guard idOf ["verity/sampled-proofs/one-stage/v1"] == none
#guard idOf ["verity/sampled-proofs/one-stage/v2"] == none
#guard idOf ["verity/sampled-proofs/v1", "verity/certifier/v0"] == none
#guard idOf (onsiteIds.drop 1) == none
#guard idOf ["verity/wipe/v0"] == none
#guard idOf ["verity/pouw/v1", "verity/pouw/v1", "verity/sampled-proofs/v1"] == none
#guard idOf (remoteIds ++ ["verity/pouw/period/v1"]) == none
#guard idOf (onsiteIds ++ ["verity/pouw/v1"]) == none
#guard contains (match ofIds ["verity/sampled-proofs/v1"] with | .error e => e | .ok _ => "")
  "protocol soundness covers only those composites"
#guard contains (match ofIds ["verity/sampled-proofs/one-stage/v1"] with | .error e => e | .ok _ => "")
  "is no composite's subprotocol"
#guard contains (match ofIds ["verity/sampled-proofs/one-stage/v2"] with | .error e => e | .ok _ => "")
  "is no composite's subprotocol"
-- remote's plain sibling is refused by name, in any order, and a list of its ids that isn't it as before
private def plainIds : List String := Core.HardwareDescription.Registration.Composite.plain
#guard idOf plainIds == none && idOf plainIds.reverse == none
#guard (match ofIds plainIds with | .error e => e == plainRefusal | .ok _ => false)
#guard (match ofIds plainIds.reverse with | .error e => e == plainRefusal | .ok _ => false)
#guard contains (match ofIds (plainIds.take 2) with | .error e => e | .ok _ => "") "is no composite's subprotocol"

end Core.Composites
