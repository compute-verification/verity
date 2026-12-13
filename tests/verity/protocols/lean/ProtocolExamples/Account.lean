module

public import CoreAccount
public import ProtocolExamples.Example
public import CoreHardwareExample
meta import CoreAccount
meta import ProtocolExamples.Example
meta import CoreHardwareExample

/-!
# The example protocol's account, and the rows of one node

`Account.Example.account` is the account of the example protocol (`Core.Example.protocol`), and the `#guard`s pin
`Account.rows` on its answers at the example site (`Core.HardwareDescription.Example`) and the sites beside it.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Core

namespace Account

open Lean (Json)
open HardwareDescription (Tier Figure Sheet)

namespace Example

open Core.HardwareDescription.Example (sheet links fig rated)

/-- **The example protocol's account** (`Core.Example.protocol`): the units it reports passed, each counted as one
tensor-core MAC of the site's devices, verified from below, with the error its profile states, once a period. It
states no span and no capacity, needs no device of the auditor's, so its answers are of the whole site, and a refusal
publishes nothing. -/
def account : Account :=
  { protocol := Core.Example.protocol.id
    witness := none
    amounts := [{ metric := "passed", part := .compute, key := .published "passed", unit := macs, side := .verified,
                  time := .unstated, error := .profile "delta", pool := .once,
                  uncertified := .refused, unpriced := ["the toy's units are not work"] }] }

/-- The rows, or none where `rows` refuses a premise. -/
private def rowsOf (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (period : Monitored)
    (accounts : List Account) (answers : List Answer) (premised : List Premised := []) : List Row :=
  (rows S digest A period accounts answers premised).toOption.getD []

/-- The auditor whose registered keys are the keys the locations `xs` of the auditor's state. -/
private def keysOf (xs : List HardwareDescription.Loc) : HardwareDescription.Registration.Auditor :=
  { Core.HardwareDescription.Example.auditor with
    key := fun i => (xs.find? (·.id == i)).bind fun x => if x.kind.auditor then some x.key else none }

/-- The keys of the example's certifier and challenger in lower-case hex, the one form `HardwareDescription.holder` reads. -/
private def certKey : String := "c0"
private def chalKey : String := "e1"
private def hexed (x : HardwareDescription.Loc) : HardwareDescription.Loc :=
  match x.id with
  | "cert0" => { x with key := certKey }
  | "chal0" => { x with key := chalKey }
  | _ => x

/-- The example's locations, its devices' keys in lower-case hex. -/
private def base : List HardwareDescription.Loc := Core.HardwareDescription.Example.locs.map hexed

/-- An auditor's device, at the site, whose clock may run `drift` from real time, or states none. -/
private def vm (id : String) (drift : Option Figure) : HardwareDescription.Loc :=
  { id, kind := .auditorHost, parent := some "site0", owner := .auditor, key := "a2",
    scheme := Core.HardwareDescription.Example.lms, timebase := some "tb0", drift }

/-- The example's auditor, who registers the keys of its devices, `vm0`'s among them. -/
private def auditor : HardwareDescription.Registration.Auditor := keysOf (base ++ [vm "vm0" none])

/-- The example's locations with its certifier in an auditor's device, `vm0`, which states `drift` for its clock. -/
private def hostedBy (drift : Option Figure) : List HardwareDescription.Loc :=
  (base.map fun x => if x.id == "cert0" then { x with parent := some "vm0" } else x) ++ [vm "vm0" drift]

/-- The example's locations with a drift of `n / d` stated for its certifier's host. -/
private def drifting (n d : Nat) : List HardwareDescription.Loc := hostedBy (some (fig n d))

/-- The example's locations, its certifier's host's clock taken at real time's rate. -/
private def locs : List HardwareDescription.Loc := drifting 0 1

private def site : HardwareDescription := ⟨[sheet], locs, links⟩
private def digest : Sheet → String := HardwareDescription.Registration.sha512.sheet
private def tick : Figure := fig 1 1000000000
private def root : ByteArray := ⟨(List.replicate 32 (7 : UInt8)).toArray⟩
/-- The example protocol's accepted answer on two units: its check's public output and profile, as it writes them. -/
private def passed : Answer :=
  match Core.Example.check 2 root ⟨2, 2⟩ with
  | .accept pub prof =>
    { protocol := Core.Example.protocol.id, verdict := .accept, reason := none, digest := none,
      published := some (Core.Example.protocol.publicJson pub),
      profile := some (Core.Example.protocol.profileJson prof) }
  | _ =>
    { protocol := Core.Example.protocol.id, verdict := .reject, reason := none, digest := none, published := none,
      profile := none }

private def accept (protocol : String) (published profile : List (String × Json)) : Answer :=
  { protocol, verdict := .accept, reason := none, digest := none, published := some (Json.mkObj published),
    profile := some (Json.mkObj profile) }

/-- Toy accounts in the shapes a row takes: memory held, at a moment, from below, under a memory attester's key;
memory after a wipe, at a moment, from above, with its own capacity and a flag; a link's bits, over a span named by its
first step and its count, from above, summed, under a network attester's key; work, over a span that is only counted,
from below, with a share, pooled once; and work over a span named by its first and last steps, from below. Those that
name no key are of the whole site. -/
private def held : Account :=
  { protocol := "toy/held", witness := some (.profile "key")
    amounts := [{ metric := "held", part := .memory [.hbm], key := .published "s_bits", unit := bits,
                  side := .verified, time := .moment, error := .published "eps",
                  uncertified := .flagged (.published "certified") }] }

private def wiped : Account :=
  { protocol := "toy/wiped", witness := none
    amounts := [{ metric := "after a wipe", part := .memory [.hbm, .dram, .disk], key := .published "foreign_bits",
                  unit := bits, side := .free, time := .moment, error := .published "eps",
                  capacity := some (.published "memory_bits"), uncertified := .flagged (.published "certified"),
                  unpriced := ["the keyed stream's PRF advantage"] }] }

private def sent : Account :=
  { protocol := "toy/sent", witness := some (.profile "key")
    amounts := [{ metric := "sent", part := .egress, key := .published "K", unit := bits, side := .free,
                  time := .steps (.run (.published "start_ns") (.published "span_ns")) ⟨1, 1000000000⟩,
                  error := .published "eps", uncertified := .refused }] }

private def worked : Account :=
  { protocol := "toy/worked", witness := none
    amounts := [{ metric := "work", part := .compute, key := .published "work", unit := macs, side := .verified,
                  time := .span (.published "windows") ⟨1, 1000000⟩, share := some (.published "eps"),
                  error := .published "delta", pool := .once, uncertified := .safe }] }

private def ranged : Account :=
  { protocol := "toy/ranged", witness := none
    amounts := [{ metric := "audited", part := .compute, key := .published "work", unit := macs, side := .verified,
                  time := .steps (.range (.published "first") (.published "last")) ⟨1, 1000000⟩,
                  series := some (.profile "session"), error := .published "delta", uncertified := .safe }] }

/-- A read rate bounded from above over two tiers, one of them a host's, whose rate no sheet states. -/
private def spare : Account :=
  { protocol := "toy/spare", witness := none
    amounts := [{ metric := "unread", part := .read [.hbm, .dram], key := .published "K", unit := bits, side := .free,
                  time := .span (.published "span_ns") ⟨1, 1000000000⟩, error := .published "eps",
                  uncertified := .refused }] }

/-- A session of the memory attester whose key is `key`, or of none. -/
private def challengePhase (n : Nat) (eps : String) (certified : Bool := true) (key : Option String := some chalKey) :
    Answer :=
  accept "toy/held" [("certified", .bool certified), ("eps", .str eps), ("s_bits", Lean.toJson n)]
    (key.map fun k => ("key", .str k)).toList

private def wipe (foreign memory : Nat) (certified : Bool := true) : Answer :=
  accept "toy/wiped" [("certified", .bool certified), ("eps", .str "1/1000"), ("foreign_bits", Lean.toJson foreign),
    ("memory_bits", Lean.toJson memory)] []

/-- A check of the link under the network attester's key. -/
private def check (k ns : Nat) (eps : String) (start : Option Nat := some 0) : Answer :=
  accept "toy/sent" ([("K", Lean.toJson k), ("eps", .str eps), ("span_ns", Lean.toJson ns)] ++
    (start.map fun s => ("start_ns", Lean.toJson s)).toList) [("key", .str certKey)]

/-- An audit of `work` MACs over the steps `span` names, first and last, numbered in `session`; over no named span
where it is none. It names the key `key` where there is one. -/
private def audit (work : Nat) (span : Option (Nat × Nat)) (session : String := "s0") (key : Option String := none) :
    Answer :=
  accept "toy/ranged" ([("delta", .str "1/1000"), ("work", Lean.toJson work)] ++
    (span.map fun s => [("first", Lean.toJson s.1), ("last", Lean.toJson s.2)]).getD [])
    (("session", .str session) :: (key.map fun k => ("key", .str k)).toList)

private def firstVerified (rs : List Row) : List (Option Nat × String) :=
  (rs.take 1).map fun r => (r.verified, r.error.toString)

private def unread (k ns : Nat) : Answer :=
  accept "toy/spare" [("K", Lean.toJson k), ("eps", .str "1/1000"), ("span_ns", Lean.toJson ns)] []

private def credit : Answer :=
  accept "toy/worked" [("delta", .str "1/100"), ("eps", Json.arr #[.str "1/4", .null]),
    ("windows", Json.arr #[Json.arr #[], Json.arr #[]]),
    ("work", Json.arr #[Lean.toJson (1000 : Nat), Lean.toJson (500 : Nat)])]
    []

/-- A period of `ticks` ticks, every series' step 0 at its first tick unless `origin` says. -/
private def period (ticks : Nat := 1000) (origin : String → Option Origin := fun _ => some ⟨0, 0, "cert0"⟩) :
    Monitored :=
  { ticks, origin }

private def table (accounts : List Account) (answers : List Answer) (A : HardwareDescription.Registration.Auditor := auditor)
    (ticks : Nat := 1000) : List Row :=
  rowsOf site digest A (period ticks) accounts answers

/-- The audits' rows over a period of 20,000 ticks, which holds twenty of their steps. -/
private def audited (answers : List Answer) : List Row := table [ranged] answers (ticks := 20000)

private def cells (rs : List Row) :
    List (String × String × String × Option Nat × Option Nat × Option Nat × String) :=
  rs.map fun r => (r.metric, r.place, r.reading, r.capacity, r.verified, r.free, r.error.toString)

/-- The example's site with a DRAM leaf under its host. -/
private def hosted : HardwareDescription :=
  ⟨[sheet],
    locs ++ [{ id := "dram0", kind := .memory, parent := some "node0", tier := some .dram, bytes := 1 <<< 31 }],
    links⟩

private def registered (p : Part) (S : HardwareDescription) : List (String × Nat) := p.capacity S digest auditor 1 (p.leaves S)

/-- The example's site with a DRAM leaf under its host that states its read rate, in bits a second. -/
private def hostRated : HardwareDescription :=
  let leaf : HardwareDescription.Loc :=
    { id := "dram0", kind := .memory, parent := some "node0", tier := some .dram, bytes := 1 <<< 31,
      bw := some 6554000000000 }
  ⟨[sheet], locs ++ [leaf], links⟩

/-- The example's site with a DRAM leaf and a disk leaf under its host, each stating its read rate. -/
private def cached : HardwareDescription :=
  let dram : HardwareDescription.Loc :=
    { id := "dram0", kind := .memory, parent := some "node0", tier := some .dram, bytes := 1 <<< 31,
      bw := some 6554000000000 }
  let disk : HardwareDescription.Loc :=
    { id := "disk0", kind := .memory, parent := some "node0", tier := some .disk, bytes := 1 <<< 33,
      bw := some 2000000000000 }
  ⟨[sheet], locs ++ [dram, disk], links⟩

#guard registered (.read [.dram]) hostRated == [("registered", 6554)]
#guard registered (.read [.hbm, .dram]) hostRated == [("registered", 3200 + 6554)]
#guard registered (.read [.hbm]) hostRated == [("registered", 3200)]
-- a disk leaf's bytes can be returned from memory, so a part that holds a host's disk leaf counts the host's whole
-- DRAM tier's rate beside the disk's, once
#guard registered (.read [.dram]) cached == [("registered", 6554)]
#guard registered (.read [.disk]) cached == [(Part.READ_WITH_DRAM, 2000 + 6554)]
#guard registered (.read [.dram, .disk]) cached == [(Part.READ_WITH_DRAM, 6554 + 2000)]
#guard registered (.read [.hbm, .disk]) cached == [(Part.READ_WITH_DRAM, 3200 + 2000 + 6554)]
-- the row of a read part that holds a host's disk leaf says so in its reading
#guard ((rowsOf cached digest auditor period [] []).filter fun r => r.part = .read [.disk]).map
    (fun r => (r.reading, r.status, r.capacity)) ==
  [(Part.READ_WITH_DRAM, .notAudited, some ((2000 + 6554) * 1000))]
-- the device model's memory bandwidth a tick, from its sheet's bits a second at the hardware description's unit of time
#guard (site.device digest auditor "gpu0" 0 0 (fun (e : Empty) => nomatch e)).map (fun m => m.bw) == some 3200
-- a rate a second is rounded up once over the ticks it is read at: 1.31 Mbit/s over a millisecond of nanoseconds
#guard hostRated.over 1310000 1000000 == some 1310 ∧ hostRated.over 1310000 1 == some 1
-- the same link over a week of nanosecond ticks, covered but for one step of a thousandth of a second
#guard ticksOf 604799999 ⟨1, 1000⟩ (fig 1 1000000000) == 604799999000000
#guard hostRated.over 1310000 (604800 * 1000000000) == some 792288000000
#guard hostRated.over 1310000 (604800 * 1000000000 - ticksOf 604799999 ⟨1, 1000⟩ (fig 1 1000000000)) == some 1310
#guard ((rowsOf hostRated digest auditor period [spare] [unread 3000 400]).take 1).map
    (fun r => (r.status, r.capacity, r.verified, r.free)) ==
  [(.certified, some (9754 * 1000), some (9754 * 1000 - (3000 + 9754 * 600)), some (3000 + 9754 * 600))]

#guard account.Formed ∧ held.Formed ∧ wiped.Formed ∧ sent.Formed ∧ worked.Formed ∧ ranged.Formed
#guard account.amounts.all fun m => ¬ ({ m with time := .moment } : Amount).Formed
#guard account.amounts.all fun m => ¬ ({ m with part := .read [] } : Amount).Formed
-- a part over two tiers: their leaves' bytes summed; a leaf under a host has no registered read rate, so neither has a
-- part that holds one
#guard registered (.memory [.hbm, .dram]) hosted == [("registered", 8 * (2 ^ 30 + 2 ^ 31))]
#guard registered (.read [.hbm]) hosted == [("registered", 3200)]
#guard registered (.read [.hbm, .dram]) hosted == [] ∧ registered (.read [.dram]) hosted == []
#guard registered (.read [.disk]) hosted == [("registered", 0)]
-- a free amount with ticks no answer covers and no registered capacity to charge them at prints no amount; it prints
-- its amount, against no capacity, when its answers cover the period
#guard spare.Formed
#guard ((rowsOf hosted digest auditor period [spare] [unread 3000 400]).take 1).map
    (fun r => (r.status, r.capacity, r.verified, r.free)) == [(.notAudited, none, none, none)]
#guard ((rowsOf hosted digest auditor period [spare] [unread 3000 1000]).take 1).map
    (fun r => (r.status, r.capacity, r.verified, r.free)) == [(.certified, none, none, some 3000)]
-- the example protocol's own answer reads by its account: two units at its profile's error
#guard (account.amounts.map fun m => (m.read tick passed).map fun r => (r.amount, r.error.toString)) ==
  [some (2, "1/1000000")]
-- it needs no device of the auditor's, so its row is of the whole site: its two units verified of every device's
-- compute; every other part is charged, the 63 GiB of the device's sheet that its one leaf does not hold among them
#guard cells (table [account] [passed]) ==
  [("passed", "", "stated", some 4000000000, some 2, some 3999999998, "1/1000000"),
   ("passed", "", "bound", some 4000000000, some 2, some 3999999998, "1/1000000"),
   ("not audited", "hbm0", "registered", some 8589934592, some 0, some 8589934592, "0"),
   ("not audited", "hbm0", "registered", some 3200000, some 0, some 3200000, "0"),
   ("not audited", "up0", "registered", some 100000, some 0, some 100000, "0"),
   ("not audited", "gpu0", "registered", some (8 * 63 * 2 ^ 30), some 0, some (8 * 63 * 2 ^ 30), "0")]
-- a device whose leaves hold all of its sheet's memory has no such row
#guard unregistered ⟨[{ sheet with mem := 1 <<< 30 }], locs.map (fun x =>
    if x.id = "gpu0" then { x with sheet := digest { sheet with mem := 1 <<< 30 } } else x), links⟩ digest == []
#guard (table [account] [passed]).map (·.status) == [.certified, .certified] ++ List.replicate 4 .notAudited
-- compute's capacity at each reading: the sheet's own figures, and the larger of those and the auditor's estimate
#guard ((table [] [] { auditor with sheet := fun _ => some (rated .zero 4200000000000000) }).take 2).map
    (fun r => (r.reading, r.capacity)) == [("stated", some 4000000000), ("bound", some 4200000000)]
-- an amount at a moment: a row for each session and one for the period, the least verified at the errors summed
#guard cells ((table [held] [challengePhase 6000000000 "1/100", challengePhase 5000000000 "1/50"]).take 3) ==
  [("held", "node0", "registered", some 8589934592, some 6000000000, some 2589934592, "1/100"),
   ("held", "node0", "registered", some 8589934592, some 5000000000, some 3589934592, "1/50"),
   ("held", "node0", "registered", some 8589934592, some 5000000000, some 3589934592, "3/100")]
#guard ((table [held] [challengePhase 6000000000 "1/100", challengePhase 5000000000 "1/50"]).take 3).map
    (fun r => (r.session, r.sessions)) == [(some 0, 1), (some 1, 1), (none, 2)]
-- sessions whose protocol says one answer pools the period's error state no error for the period, each still its own
#guard ((table [{ held with amounts := held.amounts.map fun m => { m with pool := .once } }]
    [challengePhase 6000000000 "1/100", challengePhase 5000000000 "1/50"]).take 3).map (fun r => r.status) ==
  [.certified, .certified, .noBound]
-- a session that certifies nothing verifies nothing, whatever amount it states
#guard cells ((table [held] [challengePhase 6000000000 "0" false]).take 1) ==
  [("held", "node0", "registered", some 8589934592, some 0, some 8589934592, "0")]
-- a free amount with its own capacity: the memory the wipe did not cover is free too, and a wipe of more memory than
-- is registered frees nothing
#guard cells ((table [wiped] [wipe 1000 8000000000]).take 1) ==
  [("after a wipe", "", "registered", some 8589934592, some 7999999000, some 589935592, "1/1000")]
#guard cells ((table [wiped] [wipe 1000 9000000000]).take 1) ==
  [("after a wipe", "", "registered", some 8589934592, some 0, some 8589934592, "1/1000")]
#guard ((table [wiped] [wipe 1000 8000000000]).take 1).map (fun r => r.unpriced) ==
  [["the keyed stream's PRF advantage"]]
-- a link: its checks' bits and errors summed, and the ticks no check covers charged at the link's capacity
#guard cells ((table [sent] [check 3000 400 "1/1000", check 2000 300 "1/1000" (some 400)]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 65000, some 35000, "1/500")]
-- a tick's cover counts once: two checks of one span cover it once, two that overlap cover the steps of both once,
-- and a check that names no span covers no tick
#guard cells ((table [sent] [check 3000 400 "1/1000", check 2000 400 "1/1000"]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 35000, some 65000, "1/500")]
#guard cells ((table [sent] [check 3000 400 "1/1000", check 2000 300 "1/1000" (some 200)]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 45000, some 55000, "1/500")]
#guard cells ((table [sent] [check 3000 400 "1/1000", check 2000 300 "1/1000" none]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 35000, some 65000, "1/500")]
-- verified amounts add only over spans shown disjoint: two audits of one span, or of overlapping spans, count the
-- larger once; two of disjoint spans add; of three in a chain, the two ends add where they outweigh the middle
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 500 (some (0, 9))]) == [(some 700, "1/500")]
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 500 (some (5, 14))]) == [(some 700, "1/500")]
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 500 (some (10, 19))]) == [(some 1200, "1/500")]
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 900 (some (5, 14)), audit 500 (some (10, 19))])
  == [(some 1200, "3/1000")]
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 1300 (some (5, 14)), audit 500 (some (10, 19))])
  == [(some 1300, "3/1000")]
-- an audit that names no span adds to none: beside one that names its span the larger counts, and of two the larger
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 500 none]) == [(some 700, "1/500")]
#guard firstVerified (audited [audit 300 (some (0, 9)), audit 500 none]) == [(some 500, "1/500")]
#guard firstVerified (audited [audit 300 none, audit 500 none]) == [(some 500, "1/500")]
-- steps numbered in two sessions cannot be shown disjoint: the larger counts once
#guard firstVerified (audited [audit 700 (some (0, 9)), audit 500 (some (10, 19)) "s1"]) == [(some 700, "1/500")]
-- a span named by one step, an epoch; by its first and last steps; and one whose last step is before its first
#guard (Steps.index (.published "first")).read (audit 1 (some (7, 9))) == some (7, 8)
#guard (Steps.range (.published "first") (.published "last")).read (audit 1 (some (7, 9))) == some (7, 10)
#guard (Steps.range (.published "first") (.published "last")).read (audit 1 (some (9, 7))) == none
-- errors that sum to 1 or more: no bound at this period
#guard ((table [sent] [check 3000 400 "1/2", check 2000 300 "1/2"]).take 1).map
    (fun r => (r.status, r.verified, r.free, r.error.toString)) == [(.noBound, none, none, "1")]
-- work: each window's share taken off, nothing where none is established, at the one answer's error
#guard cells ((table [worked] [credit]).take 2) ==
  [("work", "", "stated", some 4000000000, some 750, some 3999999250, "1/100"),
   ("work", "", "bound", some 4000000000, some 750, some 3999999250, "1/100")]
-- two answers that each pool a period's error state no error for the period
#guard ((table [worked] [credit, credit]).take 1).map (fun r => r.status) == [.noBound]
-- what the answers cover is not charged again
#guard cells ((table [held, sent, worked] [challengePhase 6000000000 "1/100", check 3000 1000 "1/1000", credit]).drop 5) ==
  [("not audited", "hbm0", "registered", some 3200000, some 0, some 3200000, "0"),
   ("not audited", "gpu0", "registered", some (8 * 63 * 2 ^ 30), some 0, some (8 * 63 * 2 ^ 30), "0")]
#guard ((table [sent] [check 3000 400 "1/1000"]).take 1).map (fun r => (r.toJson.compress)) ==
  ["{\"capacity\":100000,\"error\":\"1/1000\",\"free\":63000,\"metric\":\"sent\",\"part\":\"egress\"," ++
   "\"place\":\"up0\",\"premises\":[],\"reading\":\"registered\",\"session\":null,\"sessions\":1," ++
   "\"status\":\"certified\"," ++
   "\"unit\":\"bits\",\"unpriced\":[],\"verified\":37000}"]

/-- A read rate verified from below, in bytes, by an answer that names no span. -/
private def reads : Account :=
  { protocol := "toy/reads", witness := none
    amounts := [{ metric := "reads", part := .read [.hbm], key := .published "q_bytes", unit := bytes,
                  side := .verified, time := .unstated, error := .published "eps", uncertified := .safe }] }

private def read (q : Nat) : Answer := accept "toy/reads" [("eps", .str "1/1000"), ("q_bytes", Lean.toJson q)] []

-- reads verified from below: the bytes in bits, and the rest of the registered rate over the period is free; of two
-- answers that name no span the larger counts once
#guard reads.Formed
#guard cells ((table [reads] [read 1000]).take 1) ==
  [("reads", "", "registered", some 3200000, some 8000, some 3192000, "1/1000")]
#guard firstVerified (table [reads] [read 1000, read 700]) == [(some 8000, "1/500")]

/-- A link's bits whose check reads audits as given: its answer lists their names under `rests`. -/
private def resting : Account :=
  { sent with protocol := "toy/resting", rests := some ⟨.published "rests", ["toy/ranged"]⟩ }

private def rested (audits : List Answer) : Answer :=
  accept "toy/resting" [("K", Lean.toJson (3000 : Nat)), ("eps", .str "1/1000"), ("span_ns", Lean.toJson (400 : Nat)),
    ("start_ns", Lean.toJson (0 : Nat)),
    ("rests", Json.arr (audits.filterMap fun b => (nameOf b).map Json.str).toArray)] [("key", .str certKey)]

-- an answer that rests on an audit counts beside it; it counts for nothing without it, beside another audit, beside
-- the audit refused, or where it lists no names; one that rests on none counts
#guard cells ((table [resting] [rested [audit 300 none], audit 300 none]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 37000, some 63000, "1/1000")]
#guard cells (table [resting] [rested [audit 300 none]]) == cells (table [] [])
#guard cells (table [resting] [rested [audit 300 none], audit 301 none]) == cells (table [] [])
#guard cells (table [resting] [rested [audit 300 none], { audit 300 none with verdict := .reject }]) ==
  cells (table [] [])
#guard cells (table [resting] [{ check 3000 400 "1/1000" with protocol := "toy/resting" }]) == cells (table [] [])
#guard cells ((table [resting] [rested []]).take 1) ==
  [("sent", "up0", "registered", some 100000, some 37000, some 63000, "1/1000")]
#guard (nameOf (audit 300 none)).map (·.length) == some 128

-- a span counts only where it lies in the period. Before it: no cover and no amount, the link charged at capacity
private def from_ (first : Nat) (at_ : Nat := 0) : Monitored :=
  period (origin := fun _ => some ⟨first, at_, "cert0"⟩)
private def linkRow (p : Monitored) (accounts : List Account) (answers : List Answer) :
    List (Status × Option Nat × Option Nat) :=
  ((rowsOf site digest auditor p accounts answers).take 1).map fun r => (r.status, r.capacity, r.free)
#guard linkRow period [sent] [check 3000 400 "1/1000"] == linkRow (from_ 0) [sent] [check 3000 400 "1/1000"]
#guard (linkRow (from_ 400) [sent] [check 3000 400 "1/1000"]).map (fun r => (r.1, r.2.1.isSome, r.2.2 == r.2.1)) ==
  [(.certified, true, true)]
-- across the period's start: only its steps in the period cover, and its whole amount adds
#guard (linkRow (from_ 300) [sent] [check 3000 400 "1/1000"]).map (·.2.2) ==
  (linkRow period [sent] [check 3000 100 "1/1000"]).map (·.2.2)
-- past the period's end: the same
#guard (linkRow (from_ 0 900) [sent] [check 3000 400 "1/1000"]).map (·.2.2) ==
  (linkRow period [sent] [check 3000 100 "1/1000"]).map (·.2.2)
-- a series with no origin covers nothing and adds nothing
#guard linkRow (period (origin := fun _ => none)) [sent] [check 3000 400 "1/1000"] ==
  linkRow (from_ 400) [sent] [check 3000 400 "1/1000"]
-- two series, each placed in the period: their cover adds where they share no tick, and a tick both cover counts once
private def keyed : Account :=
  { sent with protocol := "toy/keyed"
              amounts := sent.amounts.map fun m => { m with series := some (.published "key") } }
private def under (key : String) (k ns : Nat) : Answer :=
  accept "toy/keyed" [("K", Lean.toJson k), ("eps", .str "1/1000"), ("key", .str key), ("span_ns", Lean.toJson ns),
    ("start_ns", Lean.toJson (0 : Nat))] [("key", .str certKey)]
private def twoKeys (second : Nat) : Monitored :=
  period (origin := fun s =>
    if s == "\"k1\"" then some ⟨0, 0, "cert0"⟩
    else if s == "\"k2\"" then some ⟨0, second, "cert0"⟩ else none)
#guard (linkRow (twoKeys 500) [keyed] [under "k1" 3000 500, under "k2" 2000 500]).map (·.2.2) == [some 5000]
#guard (linkRow (twoKeys 400) [keyed] [under "k1" 3000 500, under "k2" 2000 500]).map (·.2.2) ==
  (linkRow period [sent] [check 5000 900 "1/1000"]).map (·.2.2)
-- the verified side: a span counts only whole in the period
#guard firstVerified (rowsOf site digest auditor (period 20000 (origin := fun _ => some ⟨5, 0, "cert0"⟩)) [ranged]
  [audit 700 (some (0, 9)), audit 500 (some (10, 19))]) == [(some 500, "1/500")]
#guard firstVerified (rowsOf site digest auditor (period 15000) [ranged]
  [audit 700 (some (0, 9)), audit 500 (some (10, 19))]) == [(some 700, "1/500")]

-- cover on a clock that may drift: none without a stated drift, the length less its share with one, rounded down
#guard ticksCredited 1000 ⟨1, 1000⟩ tick none == 0
#guard ticksCredited 1000 ⟨1, 1000⟩ tick (some (fig 3 5000)) == 999400000
#guard ticksCredited 1000 ⟨1, 1000⟩ tick (some (fig 0 1)) == ticksOf 1000 ⟨1, 1000⟩ tick
#guard ticksCredited 1 ⟨1, 1000⟩ tick (some (fig 1 3)) == 666666

-- a time charged on such a clock: none without a stated drift, the length over what the drift leaves, rounded up
#guard ticksCharged 1000 ⟨1, 1000⟩ tick none == none
#guard ticksCharged 1000 ⟨1, 1000⟩ tick (some (fig 3 5000)) == some 1000600361
#guard ticksCharged 1000 ⟨1, 1000⟩ tick (some (fig 0 1)) == some (ticksOf 1000 ⟨1, 1000⟩ tick)
#guard ticksCharged 1000 ⟨1, 1000⟩ tick (some (fig 1 1)) == none

-- the rows on a clock that may drift 1/1000. A span of 400 steps surely covers 399 ticks of 1000: 601 are charged
private def drifted (p : Monitored) (accounts : List Account) (answers : List Answer) (n : Nat := 1) (d : Nat := 1000) :
    List (Option Nat) :=
  ((rowsOf ⟨[sheet], drifting n d, links⟩ digest auditor p accounts answers).take 1).map fun r => r.free
#guard drifted period [sent] [check 3000 400 "1/1000"] == [some (3000 + 601 * 100)]
-- with no drift the rows are those of a clock at real time's rate
#guard drifted period [sent] [check 3000 400 "1/1000"] 0 1 ==
  (linkRow period [sent] [check 3000 400 "1/1000"]).map (·.2.2)
-- a device in a host that states no drift covers nothing: the link is charged at capacity, and its answer adds
-- nothing; a device at the site, in no host, the same
#guard ((rowsOf ⟨[sheet], hostedBy none, links⟩ digest auditor period [sent]
    [check 3000 400 "1/1000"]).take 1).map (fun r => (r.status, r.free == r.capacity)) == [(.certified, true)]
#guard ((rowsOf ⟨[sheet], base, links⟩ digest auditor period [sent]
    [check 3000 400 "1/1000"]).take 1).map (fun r => (r.status, r.free == r.capacity)) == [(.certified, true)]
-- an origin that names a device the hardware description does not hold: the same
#guard ((rowsOf site digest auditor (period (origin := fun _ => some ⟨0, 0, "nobody"⟩)) [sent]
    [check 3000 400 "1/1000"]).take 1).map (fun r => (r.status, r.free == r.capacity)) == [(.certified, true)]
-- the period's end: of 1000 steps over a period of 1000 ticks only 999 surely end in it, and they cover 998 ticks
#guard drifted period [sent] [check 3000 1000 "1/1000"] == [some (3000 + 2 * 100)]
-- two series end to end: 499 and 498 ticks surely covered, less the one tick the two can share
#guard drifted (twoKeys 500) [keyed] [under "k1" 3000 500, under "k2" 2000 500] == [some (5000 + 4 * 100)]
-- one series in several spans loses its drift once, not once a span: 10 spans of 100 steps cover as one of 1000 does
private def spans (n len : Nat) : List Answer :=
  (List.range n).map fun i =>
    accept "toy/sent" [("K", Lean.toJson (10 : Nat)), ("eps", .str "1/1000"), ("span_ns", Lean.toJson len),
      ("start_ns", Lean.toJson (i * len))] [("key", .str certKey)]
#guard drifted (period 2000) [sent] (spans 10 100) == [some (100 + 1001 * 100)]
#guard drifted (period 2000) [sent] (spans 1 1000) == [some (10 + 1001 * 100)]
-- a hardware description that is not mediated: a boundary link says no certifier splits it, so every link's row prints no amount,
-- the certified link's too, and the rows of every other part are as they were
private def standin : HardwareDescription :=
  ⟨[sheet], locs, links ++ [{ id := "eth0", ends := ("node0", HardwareDescription.outside), β := some 400000000000, latency := 0,
                              unmediated := some "no certifier splits it" }]⟩
private def egress (S : HardwareDescription) : List Row × List Row :=
  (rowsOf S digest auditor period [sent] [check 3000 400 "1/1000"]).partition fun r => r.part = .egress
#guard (egress standin).1.map (fun r => (r.place, r.status, r.capacity, r.verified, r.free)) ==
  [("up0", .unmediated, none, none, none), ("eth0", .unmediated, none, none, none)]
#guard (egress site).1.map (fun r => (r.place, r.status)) == [("up0", .certified)]
-- the same where the link states no capacity: the registration holds none for the part, and no row prints a number
private def unrated : HardwareDescription :=
  ⟨[sheet], locs, links ++ [{ id := "eth0", ends := ("node0", HardwareDescription.outside), β := none, latency := 0,
                              unmediated := some "no certifier splits it" }]⟩
#guard registered .egress unrated == [] ∧ (registered .egress standin).length == 1
#guard (egress unrated).1.map (fun r => (r.place, r.status, r.capacity, r.verified, r.free)) ==
  [("up0", .unmediated, none, none, none), ("eth0", .unmediated, none, none, none)]
#guard (egress unrated).2.map (fun r => (r.place, r.status, r.free)) ==
  (egress site).2.map (fun r => (r.place, r.status, r.free))
#guard (egress standin).2.map (fun r => (r.place, r.status, r.free)) ==
  (egress site).2.map (fun r => (r.place, r.status, r.free))
-- a drift taken on a premise. The example's certifier's host states no drift, so its row on no premise covers nothing:
-- the link is charged at capacity over the week. With 1/2000 premised for the host, the same row follows, covered,
-- and names the premise: of a week of steps of a thousandth of a second, 302,400 might end past the week, and what is
-- left covers its length less a 2000th; the 604.6488 seconds not covered are charged at capacity
private def week : Nat := 604800 * 1000000000
private def paced : Account :=
  { sent with amounts := sent.amounts.map fun m =>
      { m with time := .steps (.run (.published "start_ns") (.published "span_ns")) ⟨1, 1000⟩ } }
private def bare : HardwareDescription := ⟨[sheet], hostedBy none, links⟩
private def onPremise : List Premised :=
  [{ host := "vm0", drift := fig 1 2000, premise := "ClockRateWithin(vm0, 5e-4)" }]
private def weekRows (S : HardwareDescription) (premised : List Premised) : List Row :=
  (rowsOf S digest auditor (period week) [paced] [check 1000000000000000 604800000 "1/1000"] premised).filter
    fun r => r.metric = "sent"
#guard (weekRows bare []).map (fun r => (r.premises, r.capacity, r.verified, r.free)) ==
  [([], some 60480000000000000, some 0, some 60480000000000000)]
#guard (weekRows bare onPremise).map (fun r => (r.premises, r.capacity, r.verified, r.free)) ==
  [([], some 60480000000000000, some 0, some 60480000000000000),
   (["ClockRateWithin(vm0, 5e-4)"], some 60480000000000000, some 59419535120000000, some 1060464880000000)]
#guard ((weekRows bare onPremise).drop 1).map (fun r => r.toJson.compress) ==
  ["{\"capacity\":60480000000000000,\"error\":\"1/1000\",\"free\":1060464880000000,\"metric\":\"sent\"," ++
   "\"part\":\"egress\",\"place\":\"up0\",\"premises\":[\"ClockRateWithin(vm0, 5e-4)\"]," ++
   "\"reading\":\"registered\",\"session\":null,\"sessions\":1,\"status\":\"certified\"," ++
   "\"unit\":\"bits\",\"unpriced\":[],\"verified\":59419535120000000}"]
#guard stepsWithin week ⟨1, 1000⟩ tick (some (fig 1 2000)) == 604800000 - 302400
#guard ticksCredited (604800000 - 302400) ⟨1, 1000⟩ tick (some (fig 1 2000)) == week - 604648800000
-- the rows that take no premise are the same rows with the list or without it, and every other row is as it was
#guard (rowsOf bare digest auditor (period week) [paced] [check 1000000000000000 604800000 "1/1000"] onPremise).filter
    (fun r => r.premises.isEmpty) ==
  rowsOf bare digest auditor (period week) [paced] [check 1000000000000000 604800000 "1/1000"]
-- a host whose location states a drift times its devices at it, of record, and no premise is read for it
#guard weekRows ⟨[sheet], drifting 1 2000, links⟩ onPremise ==
  ((weekRows bare onPremise).drop 1).map fun r => { r with premises := [] }
-- a premise for a host none of whose devices times a series of the amount adds no row
private def twoHosts : HardwareDescription := ⟨[sheet], hostedBy none ++ [vm "vm1" none], links⟩
private def other : List Premised := [{ host := "vm1", drift := fig 1 2000, premise := "ClockRateWithin(vm1, 5e-4)" }]
#guard weekRows twoHosts other == weekRows bare [] ∧ weekRows twoHosts (other ++ onPremise) == weekRows bare onPremise
-- a premise for a host that is no auditor's device of the hardware description is refused by name, and no row is printed: one the hardware description
-- does not hold, the auditor's device, the prover's host; a certifier at the site is in no host, so no premise times
-- it and its row covers nothing
private def refused (S : HardwareDescription) (host : String) : Option String :=
  match rows S digest auditor (period week) [paced] [check 1000000000000000 604800000 "1/1000"]
      [{ host, drift := fig 1 2000, premise := "ClockRateWithin(vm0, 5e-4)" }] with
  | .error e => some e
  | .ok _ => none
#guard refused bare "vm0" == none
#guard refused bare "vm1" == some "premise ClockRateWithin(vm0, 5e-4): vm1 is no auditor's device of the hardware description"
#guard (refused bare "cert0").isSome ∧ (refused bare "node0").isSome
private def atSite : HardwareDescription := ⟨[sheet], base, links⟩
#guard (refused atSite "vm0").isSome ∧ (refused atSite "cert0").isSome
#guard (weekRows atSite []).map (fun r => (r.premises, r.capacity, r.verified, r.free)) ==
  [([], some 60480000000000000, some 0, some 60480000000000000)]
-- what a drift leaves of ticks counted, and the steps that surely end in a period
#guard ticksKept 1000 none == 0
#guard ticksKept 1000 (some (fig 1 1000)) == 999
#guard stepsWithin 1000 ⟨1, 1000000000⟩ tick (some (fig 1 1000)) == 999
#guard stepsWithin 1000 ⟨1, 1000000000⟩ tick none == 0

/-! The auditor's device a key names (`HardwareDescription.holder`), what it reaches (`HardwareDescription.hostLinks`, `HardwareDescription.hostsOf`), and the rows
of the answers it witnessed. -/

private def host1 : HardwareDescription.Loc := { id := "node1", kind := .host, parent := some "site0", chip := some (1 <<< 25) }
private def dram (id h : String) : HardwareDescription.Loc :=
  { id, kind := .memory, parent := some h, tier := some .dram, bytes := 1 <<< 31 }
private def device (id : String) (kind : HardwareDescription.Kind) (key : String) : HardwareDescription.Loc :=
  { id, kind, parent := some "site0", owner := .auditor, key, scheme := Core.HardwareDescription.Example.lms }
private def link (id a b : String) : HardwareDescription.Link := { id, ends := (a, b), β := some 10000000000, latency := 1 }

/-- Beside the example: a second host, joined to the challenger and to the first host; a DRAM leaf under each host; a
second challenger, joined to the first host; and a certifier with no link. -/
private def wideLocs : List HardwareDescription.Loc :=
  locs ++ [host1, dram "dram0" "node0", dram "dram1" "node1", device "chal1" .challenger "e2",
    device "cert1" .certifier "c1"]
private def wide : HardwareDescription :=
  ⟨[sheet], wideLocs, links ++ [link "mc1" "chal0" "node1", link "mc2" "chal1" "node0", link "hh0" "node0" "node1"]⟩
private def wideRows (accounts : List Account) (answers : List Answer) (ticks : Nat := 1000) : List Row :=
  rowsOf wide digest (keysOf wideLocs) (period ticks) accounts answers

/-- The example's locations with a second certifier that holds the first's key. -/
private def twice : List HardwareDescription.Loc := locs ++ [device "cert1" .certifier certKey]
private def upper (x : HardwareDescription.Loc) : HardwareDescription.Loc := if x.id == "cert0" then { x with key := "C0" } else x

-- a key names its device: the certifier's its certifier, the challenger's its challenger
#guard (site.holder auditor certKey).map (·.id) == some "cert0"
#guard (site.holder auditor chalKey).map (·.id) == some "chal0"
-- and names none: an auditor's device's key, a key no location of the auditor's holds, a key the auditor registers for
-- none of them, a key two of its devices hold, a key not in lower-case hex though its device holds it: the
-- registration's example's own, and one in upper case
#guard (site.holder auditor "a2").isNone ∧ (site.holder auditor "ff").isNone
#guard (site.holder (keysOf []) certKey).isNone
#guard (HardwareDescription.holder ⟨[sheet], twice, links⟩ (keysOf twice) certKey).isNone
#guard (HardwareDescription.holder ⟨[sheet], Core.HardwareDescription.Example.locs, links⟩ Core.HardwareDescription.Example.auditor "k0").isNone
#guard (HardwareDescription.holder ⟨[sheet], locs.map upper, links⟩ (keysOf (locs.map upper)) "C0").isNone
-- the certifier reaches its uplink's half on its host's side, never the half to the outside, and no host; the
-- challenger reaches the hosts its links join it to, each once, and no link
#guard (site.hostLinks "cert0").map (·.id) == ["up0"] ∧ site.hostsOf "cert0" == []
#guard site.hostLinks "chal0" == [] ∧ site.hostsOf "chal0" == ["node0"]
#guard wide.hostsOf "chal0" == ["node0", "node1"] ∧ wide.hostsOf "chal1" == ["node0"]
-- a certifier the hardware description gives no link reaches nothing, though its key names it; a link between hosts, no device's
#guard (wide.holder (keysOf wideLocs) "c1").map (·.id) == some "cert1" ∧ wide.hostLinks "cert1" == []
#guard !(["cert0", "cert1", "chal0", "chal1"].any fun i => (wide.hostLinks i).any (·.id == "hh0"))

-- an answer that names no key, a key no device holds, a key two devices hold, or a device that reaches none of its
-- part's leaves counts for nothing
#guard cells (table [held] [challengePhase 6000000000 "1/100" (key := none)]) == cells (table [] [])
#guard cells (table [held] [challengePhase 6000000000 "1/100" (key := some "ff")]) == cells (table [] [])
#guard cells (rowsOf ⟨[sheet], twice, links⟩ digest (keysOf twice) period [sent] [check 3000 400 "1/1000"]) ==
  cells (rowsOf ⟨[sheet], twice, links⟩ digest (keysOf twice) period [] [])
#guard cells (table [held] [challengePhase 6000000000 "1/100" (key := some certKey)]) == cells (table [] [])
-- a challenger's key: a read row over a host's DRAM leaf, at the host, as the whole site's row reads it there
private def spareAt : Account := { spare with witness := some (.profile "key") }
#guard ((rowsOf hostRated digest auditor period [spareAt]
    [{ unread 3000 400 with profile := some (Json.mkObj [("key", .str chalKey)]) }]).take 1).map
    (fun r => (r.place, r.status, r.capacity, r.verified, r.free)) ==
  [("node0", .certified, some (9754 * 1000), some (9754 * 1000 - (3000 + 9754 * 600)), some (3000 + 9754 * 600))]
-- a challenger that reaches two hosts: one row over both
private def heldDram : Account := { held with amounts := held.amounts.map fun m => { m with part := .memory [.dram] } }
#guard cells ((wideRows [heldDram] [challengePhase 6000000000 "1/100"]).take 1) ==
  [("held", "node0, node1", "registered", some (8 * 2 * 2 ^ 31), some 6000000000, some (8 * 2 * 2 ^ 31 - 6000000000),
    "1/100")]
-- audits under a challenger's key: two of one key over overlapping spans count the larger once; two devices' give a
-- row each, and their amounts never add, though their spans are disjoint
private def rangedAt : Account := { ranged with witness := some (.profile "key") }
private def audits (answers : List Answer) (S : HardwareDescription := wide) (xs : List HardwareDescription.Loc := wideLocs) :
    List (String × String × Option Nat) :=
  ((rowsOf S digest (keysOf xs) (period 20000) [rangedAt] answers).filter (·.metric == "audited")).map fun r =>
    (r.place, r.reading, r.verified)
#guard audits [audit 700 (some (0, 9)) (key := some chalKey), audit 500 (some (5, 14)) (key := some chalKey)] ==
  [("node0, node1", "stated", some 700), ("node0, node1", "bound", some 700)]
#guard audits [audit 700 (some (0, 9)) (key := some chalKey), audit 500 (some (10, 19)) (key := some "e2")] ==
  [("node0, node1", "stated", some 700), ("node0, node1", "bound", some 700), ("node0", "stated", some 500),
   ("node0", "bound", some 500)]
-- two devices that reach one host: two rows at one place, separate audits of the same hardware, never added
private def pairLocs : List HardwareDescription.Loc := locs ++ [device "chal1" .challenger "e2"]
private def pair : HardwareDescription := ⟨[sheet], pairLocs, links ++ [link "mc2" "chal1" "node0"]⟩
#guard audits [audit 700 (some (0, 9)) (key := some chalKey), audit 500 (some (10, 19)) (key := some "e2")]
    pair pairLocs ==
  [("node0", "stated", some 700), ("node0", "bound", some 700), ("node0", "stated", some 500),
   ("node0", "bound", some 500)]

end Example

end Account

end Core
