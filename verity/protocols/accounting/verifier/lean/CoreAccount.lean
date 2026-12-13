module

public import CoreProtocol.Protocol
public import Base.Ratio
public import CoreHardware
meta import CoreProtocol.Protocol
meta import Base.Ratio
meta import CoreHardware

/-!
# What a protocol accounts for, and the rows an auditor reads

A protocol's check (`Core.Protocol`) publishes its amounts under its own keys and in its own units. An `Account` is a
value beside a protocol, never a field of it: for each amount the protocol publishes (`Account.Amount`) it states

* the part of the registered hardware the amount is about (`Part`: the devices' compute, the memory of some tiers, the
  read rate of some tiers' memory, a link's egress), whose capacity is a function of the hardware description (`Part.capacity`), so a
  row's
  capacity is read from the registration and never copied from an answer;
* the form the amount is published in: its key, its unit, which side of the capacity it bounds (`Side`: the verified
  amount from below, or the free amount from above), a moment or the keys of its span (`Time`), the key of its
  error, the key of the share of the amount the error leaves out where the protocol reports one (ε at δ), how a
  period's error forms from its answers' (`Pool`), the key of the capacity where the answer carries one, and what an
  answer holds when nothing is certified (`Uncertified`);
* the terms the error names beside it and does not price (`unpriced`);

and, for the protocol, the key under which an accepted answer names the key its check ran under (`Account.witness`),
none for a protocol that needs no device of the auditor's on the site, and the answers its own rest on
(`Account.rests`): those its check read as given and did not verify. An answer names no location and no registration's
head: the composite reads the head once, from the window's record, and hands `rows` the hardware description registered at it and the
answers of the windows whose records name a head of the period.

`rows` reads a site, the auditor, the protocols' answers and their accounts into the accounting rows. An answer counts
only when it accepts and rests only on accepted answers `rows` is given. Where its protocol names a witness, it counts
only when the key it names is held by exactly one of the auditor's devices (`HardwareDescription.holder`), and its amounts are then
about the hardware that device reaches (`HardwareDescription.hostLinks`, `HardwareDescription.hostsOf`): a link's egress at its links, and compute,
memory and reads under its hosts. Where its protocol names none, its amounts are about the whole site. Each amount
certified of a registered resource gets a row for each device, or one for the whole site, at each reading of the
registration its capacity can be read at: the capacity, the certified amount with its error, and the other, which
follows. Rows of two devices never add.

* A flow (compute, reads, a link's bits) has one row for the period. Two answers' amounts add only where both name
  their spans (`Steps`), in one series of steps, and the spans share no step: a verified amount is the largest total
  over answers of one series whose spans are pairwise disjoint, or the largest single amount of an answer that names
  none, whichever is more. A free amount is its answers' summed plus the capacity of the ticks no certified answer's
  span covers, each tick's cover counted once: one series' named spans' steps, or the longest span that names none.
* An amount at a moment (memory) has one row for each accepted answer, a session, and one for the period, which states
  the least verified (or the most free) of its sessions and counts them (`Row.sessions`).
* A period's error, of a flow and of a moment alike, is its answers' errors as the amount's `Pool` says: summed, or
  the one answer's that states it once for the period.
* A row whose error is 1 or more is `Status.noBound`: it prints "no bound at this period" in place of a number.
* What no counted answer covers is `Status.notAudited`: charged at capacity. So is the memory of a device's sheet
  that none of its leaves holds.

The comparison of the rows with what an auditor states it accepts is not here.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Core

namespace Account

open Lean (Json)
open HardwareDescription (Tier Figure Sheet)

/-- Where an accepted answer holds a value: under a key of its public output, or of its profile. -/
inductive Key where
  | published (key : String)
  | profile (key : String)
  deriving DecidableEq, Repr

/-- The value `a` holds under `k`: none when `a` is no accept, or holds no such key. -/
def Key.read (k : Key) (a : Answer) : Option Json :=
  match k with
  | .published key => a.published.bind fun j => (j.getObjVal? key).toOption
  | .profile key => a.profile.bind fun j => (j.getObjVal? key).toOption

/-- The tag an answer's name is hashed under. -/
def ANSWER : String := "verity/account/answer/v1"

/-- **An answer's name**: SHA-512 of the tag and its canonical JSON (`Answer.canonical`), in hex. -/
def nameOf (a : Answer) : Option String :=
  a.canonical.toOption.map fun s => Flock.hexOf (Flock.Sha512.hash (ANSWER.toUTF8.push 0 ++ s.toUTF8))

/-- **What an answer rests on**: answers its check read as given and did not verify. An accepted answer lists the name
(`nameOf`) of each under `key`, and each is to be an accepted answer of one of `protocols`. -/
structure Rests where
  key : Key
  protocols : List String
  deriving DecidableEq, Repr

/-- Every answer `a` rests on is among `answers`, accepted, and of a protocol `r` names. False when `a` holds no list
of names under `r`'s key. -/
def Rests.held (r : Rests) (a : Answer) (answers : List Answer) : Bool :=
  match (r.key.read a).bind fun j => j.getArr?.toOption.bind fun xs => xs.toList.mapM fun x => x.getStr?.toOption with
  | none => false
  | some names => names.all fun n => answers.any fun b =>
      b.verdict == .accept && r.protocols.contains b.protocol && nameOf b == some n

/-- A part of the registered hardware an amount is about: the devices' compute, in tensor-core MACs; the memory of some
tiers, in bits held; the read rate of some tiers' memory, in bits read from it; a boundary link's egress, in bits sent
over it out of the hardware description, whose capacity is the link's `β`, which is each way. -/
inductive Part where
  | compute
  | memory (tiers : List Tier)
  | read (tiers : List Tier)
  | egress
  deriving DecidableEq, Repr

namespace Part

/-- A flow is counted over a span of ticks; memory is held at a moment. -/
def flow : Part → Bool
  | .memory _ => false
  | _ => true

/-- The unit a part's rows are in. -/
def unit : Part → String
  | .compute => "MACs"
  | _ => "bits"

def name : Part → String
  | .compute => "compute"
  | .memory ts => "memory/" ++ "+".intercalate (ts.map fun t => t.name)
  | .read ts => "read/" ++ "+".intercalate (ts.map fun t => t.name)
  | .egress => "egress"

/-- Every part a site can hold, tier by tier. -/
def all : List Part :=
  [.compute, .memory [.hbm], .memory [.dram], .memory [.disk], .read [.hbm], .read [.dram], .read [.disk], .egress]

/-- Two parts are of one resource: both compute, both memory, both a read rate, or both a link's egress. -/
def same : Part → Part → Bool
  | .compute, .compute => true
  | .memory _, .memory _ => true
  | .read _, .read _ => true
  | .egress, .egress => true
  | _, _ => false

/-- The tiers a part names, where it names tiers. -/
def tiers : Part → Option (List Tier)
  | .memory ts => some ts
  | .read ts => some ts
  | _ => none

/-- A part names at least one tier where it names tiers. -/
def Formed (p : Part) : Prop := p.tiers ≠ some []

instance instDecidableFormed (p : Part) : Decidable p.Formed := by unfold Formed; infer_instance

/-- The ids of a site's leaves of a part: its devices, its tiers' memory leaves, or its boundary links. -/
def leaves (p : Part) (S : HardwareDescription) : List String :=
  match p with
  | .compute => S.units
  | .memory ts => (S.locs.filter fun x => x.kind = .memory ∧ x.tier ∈ ts.map some).map (·.id)
  | .read ts => (S.locs.filter fun x => x.kind = .memory ∧ x.tier ∈ ts.map some).map (·.id)
  | .egress => (S.boundary none).map (·.id)

/-- The part's leaves that the auditor's device `witness` reaches: all of them where there is no device, the whole
site's; a link's egress at the device's links; and otherwise the leaves at or under the hosts it reaches. -/
def leavesAt (p : Part) (S : HardwareDescription) (witness : Option String) : List String :=
  match witness, p with
  | none, _ => p.leaves S
  | some i, .egress => (p.leaves S).filter fun x => (S.hostLinks i).any (·.id == x)
  | some i, _ => (p.leaves S).filter fun x =>
      (S.loc? x).any fun y => (S.hostsOf i).any fun h => S.within h (S.locs.length + 1) y

/-- Where the leaves `witness` reaches are, as a row names them: the device's links for a link's egress, else its
hosts; nothing for the whole site. -/
def placeAt (p : Part) (S : HardwareDescription) (witness : Option String) : String :=
  match witness, p with
  | none, _ => ""
  | some i, .egress => ", ".intercalate ((S.hostLinks i).map (·.id))
  | some i, _ => ", ".intercalate (S.hostsOf i)

/-- Device `d`'s tensor-core MACs a tick, the device model's (`HardwareDescription.device`) under auditor `A`. -/
def tensorRate (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (d : String) : Option Nat :=
  (S.device digest A d 0 0 (fun (e : Empty) => nomatch e)).map fun m => m.rate .tc

/-- The reading a read rate's row prints where a host's disk leaf is among its leaves: the rate counts that host's whole
DRAM tier's rate once, since a disk leaf's bytes can be returned from memory (`HardwareDescription.readRate`). -/
def READ_WITH_DRAM : String := "registered, the host's DRAM tier counted once beside its disk"

/-- **The registered capacity** of the leaves `xs` of a part, at each reading of the registration it can be read at: a
rate a tick for a flow, an amount for memory. Compute has two readings: `stated`, the registered sheets' own figures,
and `bound`, the larger of those and the auditor's estimate, which is the device model's rate. A read rate is the
`bw` of the sheets of the devices its leaves are under; no sheet states one for a leaf under a host, so the list is
empty where a leaf has none: the registration holds no rate for the part. -/
def capacity (p : Part) (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (ticks : Nat)
    (xs : List String) : List (String × Nat) :=
  match p with
  | .compute =>
    let stated : Option (List Nat) := xs.mapM fun d => (S.sheetOf digest d).bind fun k =>
      tensorRate S digest { A with sheet := fun _ => some k } d
    let bound : Option (List Nat) := xs.mapM fun d => tensorRate S digest A d
    (stated.map fun ns => ("stated", ns.sum * ticks)).toList ++ (bound.map fun ns => ("bound", ns.sum * ticks)).toList
  | .memory _ => [("registered", 8 * (xs.filterMap fun x => (S.loc? x).map fun y => y.bytes).sum)]
  | .read _ =>
    let disk : Bool := xs.any fun x => (S.loc? x).any fun (y : HardwareDescription.Loc) => y.bw.isSome && decide (y.tier = some .disk)
    (((S.readRate digest xs).bind fun n => S.over n ticks).map fun n =>
      (if disk then READ_WITH_DRAM else "registered", n)).toList
  | .egress =>
    let stated : Option (List Nat) :=
      (xs.filterMap fun i => S.links.find? fun (k : HardwareDescription.Link) => k.id == i).mapM fun (k : HardwareDescription.Link) => k.β
    ((stated.bind fun bs => S.over bs.sum ticks).map fun n => ("registered", n)).toList

end Part

/-- A unit an amount is published in: its name, and how many of its part's unit (a bit, or a MAC of compute) one of it
is. -/
structure Measure where
  name : String
  base : Nat
  deriving DecidableEq, Repr

def bits : Measure := ⟨"bits", 1⟩
def bytes : Measure := ⟨"bytes", 8⟩
def mebibytes : Measure := ⟨"MiB", 8 * 2 ^ 20⟩
def macs : Measure := ⟨"MACs", 1⟩

/-- Which side of the capacity an amount bounds: the verified amount from below, or the free amount from above. -/
inductive Side where
  | verified
  | free
  deriving DecidableEq, Repr

/-- How an answer names the steps its span covers, so that two answers' spans can be shown disjoint: by the index of its
one step (an epoch); by the indices of its first and last steps, both included; or by the index of its first step and
the count of its steps (a list counts its entries). The indices are those of one series of steps (`Amount.series`). -/
inductive Steps where
  | index (key : Key)
  | range (first last : Key)
  | run (first count : Key)
  deriving DecidableEq, Repr

/-- When an amount holds: at a moment; over a span whose length the answer holds under `key`, as a count of steps of
`seconds` seconds each (a list counts its entries), without saying which steps; over a span whose steps, of `seconds`
seconds each, the answer names (`Steps`); or over a span the answer does not state, which covers no tick. Only spans
that name their steps can be shown disjoint, so only their amounts and their cover add (`Amount.rows`). -/
inductive Time where
  | moment
  | span (key : Key) (seconds : Ratio)
  | steps (name : Steps) (seconds : Ratio)
  | unstated
  deriving DecidableEq, Repr

/-- How a period's error forms from its accepted answers' errors: summed, or stated once by the one answer of the
period, which pools it. -/
inductive Pool where
  | sum
  | once
  deriving DecidableEq, Repr

/-- What an answer holds when its check certifies nothing: an accepted answer that says so under a boolean key, or one
whose amount is already at its safe end (nothing verified, or everything free), or no accepted answer at all, the check
refusing. -/
inductive Uncertified where
  | flagged (key : Key)
  | safe
  | refused
  deriving DecidableEq, Repr

/-- A figure an answer was computed at, stated under `key` (a count, or ratio text), standing for the registered figure
`name`: a capacity, which the answer must have taken at least as large as the registration's (`atLeast`), or a time,
at most as long. -/
structure Param where
  name : String
  key : Key
  atLeast : Bool := true
  deriving DecidableEq, Repr

/-- **The form of one amount a protocol publishes**, and the part of the registered hardware it is about. `metric` names
the amount among its protocol's. Which of the part's leaves it is about is never the answer's to say: it is what the
auditor's device its check ran under reaches (`Account.witness`). `series` is the key under which an answer names the
series its steps are numbered in (a session whose steps are counted from its own start), none when every answer's steps
are numbered in one series: two answers that name different series cannot be shown disjoint. `held` is the key under
which an answer names the step of that series at which a moment amount held. `tiers` is the key under which an answer
names the tiers its memory or read amount is about, by its protocol's labels, which `labels` maps to the hardware description's tiers
(`TiersNamed`); none when the part's own list is the tiers. `params` are the figures the answer was computed at
(`Covers`). -/
structure Amount where
  metric : String
  part : Part
  key : Key
  unit : Measure
  side : Side
  time : Time
  series : Option Key := none
  share : Option Key := none
  error : Key
  pool : Pool := .sum
  capacity : Option Key := none
  uncertified : Uncertified
  unpriced : List String := []
  held : Option Key := none
  tiers : Option Key := none
  labels : List (String × Tier) := []
  params : List Param := []
  deriving DecidableEq, Repr

/-- A form `rows` reads: a part that names a tier where it names tiers, a moment exactly for memory, a share only beside
a verified amount, and a unit that is not empty. -/
def Amount.Formed (m : Amount) : Prop :=
  m.part.Formed ∧ (m.time = .moment ↔ m.part.flow = false) ∧ (m.share.isSome = true → m.side = .verified) ∧
    0 < m.unit.base

instance Amount.instDecidableFormed (m : Amount) : Decidable m.Formed := by unfold Amount.Formed; infer_instance

/-- A time that names its steps. -/
def Time.named : Time → Bool
  | .steps _ _ => true
  | _ => false

/-- **The form of memory held throughout a span**, which `rows` does not read yet: a memory part that names a tier, held
at every tick of a span whose steps the answer names, a share only beside a verified amount, and a unit that is not
empty. -/
def Amount.FormedHeld (m : Amount) : Prop :=
  m.part.Formed ∧ m.part.flow = false ∧ m.time.named = true ∧ (m.share.isSome = true → m.side = .verified) ∧
    0 < m.unit.base

instance Amount.instDecidableFormedHeld (m : Amount) : Decidable m.FormedHeld := by
  unfold Amount.FormedHeld; infer_instance

end Account

/-- **What a protocol accounts for**: its id; the key under which an accepted answer names the key its check ran under,
the public key of one of the auditor's devices on the site (`witness`; none for a protocol that needs no such device,
whose answers are about the whole site); the form of each amount it publishes; and the answers its own rest on
(`rests`, none for a protocol whose check verifies all it reads); and the groups of its amounts' metrics that are
alternative forms of one bound, never added (`alternatives`, which `rows` does not read yet). An answer that names no key under `witness`, or a key
that no auditor's device or more than one holds (`HardwareDescription.holder`), counts for nothing, as does one that rests on an answer
`Account.rows` was not given, or on one that does not accept. -/
structure Account where
  protocol : String
  witness : Option Account.Key
  amounts : List Account.Amount
  rests : Option Account.Rests := none
  alternatives : List (List String) := []
  deriving DecidableEq, Repr

namespace Account

open Lean (Json)
open HardwareDescription (Tier Figure Sheet)

/-- Every amount's form is one `rows` reads, and no two have one name. -/
def Formed (c : Account) : Prop := (∀ m ∈ c.amounts, m.Formed) ∧ (c.amounts.map fun m => m.metric).Nodup

instance instDecidableFormed (c : Account) : Decidable c.Formed := by unfold Formed; infer_instance

/-- What one accepted answer certifies of one amount, in its part's unit: the auditor's device it was witnessed by
(`witness`, its id; none where its protocol needs none, and the reading is of the whole site), whether it certifies
anything, the amount with its share taken off, its error, the ticks its span covers, the steps it names its span by
(the first, and the one after the last; none where it names none) with the series they are numbered in, and the
capacity it carries. -/
structure Reading where
  witness : Option String := none
  certified : Bool
  amount : Nat
  error : Ratio
  ticks : Nat
  steps : Option (Nat × Nat) := none
  series : String := ""
  capacity : Option Nat
  deriving DecidableEq, Repr

private def natOf (j : Json) : Option Nat := j.getNat?.toOption

private def ratioOf (j : Json) : Option Ratio := j.getStr?.toOption.bind fun s => (Ratio.ofString s "").toOption

/-- The naturals under an amount's key: one, or a list of them. -/
private def natsOf : Json → Option (List Nat)
  | .arr xs => xs.toList.mapM natOf
  | j => (natOf j).map fun n => [n]

/-- A share: `null` where none is established. -/
private def shareOf : Json → Option (Option Ratio)
  | .null => some none
  | j => (ratioOf j).map some

/-- The shares under a share's key, one beside each amount. -/
private def sharesOf : Json → Option (List (Option Ratio))
  | .arr xs => xs.toList.mapM shareOf
  | j => (shareOf j).map fun e => [e]

/-- The count under a span's key: a natural, or the entries of a list. -/
private def countOf : Json → Option Nat
  | .arr xs => some xs.size
  | j => natOf j

/-- The tiers an answer names under an amount's `tiers` key, each label mapped through `labels`: none where it names
none, or names a label `labels` does not map. -/
def Amount.tiersOf (m : Amount) (a : Answer) : Option (List Tier) :=
  m.tiers.bind fun k => (k.read a).bind fun j => j.getArr?.toOption.bind fun xs =>
    xs.toList.mapM fun x => x.getStr?.toOption.bind fun s => m.labels.lookup s

/-- **The tiers an answer names**, which `rows` does not read yet: where the amount has a `tiers` key, the answer names
under it at least one tier, each by a label `labels` maps, and each among the part's own tiers. -/
def Amount.TiersNamed (m : Amount) (a : Answer) : Prop :=
  m.tiers = none ∨ ∃ ts, m.tiersOf a = some ts ∧ ts ≠ [] ∧ ∀ t ∈ ts, t ∈ m.part.tiers.getD []

/-- A figure under a key: ratio text, or a count. -/
private def figureOf (j : Json) : Option Ratio := ratioOf j <|> (natOf j).map Ratio.ofNat

/-- Whether the answer states the figure `p` under its key, and covers the registration's figure for it (`registered`,
by name): at least as large for a capacity, at most as long for a time. -/
def Param.covered (p : Param) (registered : String → Option Ratio) (a : Answer) : Bool :=
  match registered p.name, (p.key.read a).bind figureOf with
  | some r, some v => if p.atLeast then r.le v else v.le r
  | _, _ => false

/-- **The figures an answer was computed at cover the registration's**, which `rows` does not read yet: the
registration holds each of `params`, and the answer states each and covers it. A line computed at a capacity below the
registered one overstates. -/
def Amount.Covers (m : Amount) (registered : String → Option Ratio) (a : Answer) : Prop :=
  ∀ p ∈ m.params, p.covered registered a = true

instance Amount.instDecidableCovers (m : Amount) (registered : String → Option Ratio) (a : Answer) :
    Decidable (m.Covers registered a) := by
  unfold Amount.Covers; infer_instance

/-- **Every error an answer states is exact**: ratio text under each amount's error key. A float, which no ratio
reads exactly, is refused. -/
def ErrorsExact (c : Account) (a : Answer) : Prop := ∀ m ∈ c.amounts, ((m.error.read a).bind ratioOf).isSome

instance instDecidableErrorsExact (c : Account) (a : Answer) : Decidable (c.ErrorsExact a) := by
  unfold ErrorsExact; infer_instance

/-- **Alternatives are never added**: each group of `alternatives` names two or more of the account's metrics, and no
metric is in two groups. -/
def AlternativesFormed (c : Account) : Prop :=
  (∀ g ∈ c.alternatives, 2 ≤ g.length ∧ ∀ n ∈ g, n ∈ c.amounts.map (·.metric)) ∧ c.alternatives.flatten.Nodup

instance instDecidableAlternativesFormed (c : Account) : Decidable c.AlternativesFormed := by
  unfold AlternativesFormed; infer_instance

/-- **An answer that stands for a line of record**, which a protocol's verifier gives outside `Core.Protocol`: accepted,
under the protocol's id, its published output the line itself, with no profile. -/
def OfLine (protocol : String) (line : Json) (a : Answer) : Prop :=
  a.protocol = protocol ∧ a.verdict = .accept ∧ a.published = some line ∧ a.profile = none

/-- What a share `e` leaves of `n`, rounded down: nothing where no share is established. -/
private def kept (n : Nat) : Option Ratio → Nat
  | none => 0
  | some e => n * (e.den - e.num) / e.den

/-- The ticks of `count` steps of `seconds` seconds at ticks of `tick` seconds, rounded down; none at a tick of 0. -/
def ticksOf (count : Nat) (seconds : Ratio) (tick : Figure) : Nat :=
  count * seconds.num * tick.1.den / (seconds.den * tick.1.num.toNat)

/-- The ticks of `count` steps of `seconds` seconds at ticks of `tick` seconds, rounded up. -/
def ticksUp (count : Nat) (seconds : Ratio) (tick : Figure) : Nat :=
  let d : Nat := seconds.den * tick.1.num.toNat
  (count * seconds.num * tick.1.den + (d - 1)) / d

/-- The ticks `count` steps of `seconds` seconds cover when a clock that may run `drift` from real time, as a share of
it, counted them: the steps' length less that share, rounded down once. A clock that states no drift covers no tick. -/
def ticksCredited (count : Nat) (seconds : Ratio) (tick : Figure) (drift : Option Figure) : Nat :=
  match drift with
  | none => 0
  | some q =>
    count * seconds.num * (q.1.den - q.1.num.toNat) * tick.1.den / (seconds.den * q.1.den * tick.1.num.toNat)

/-- The ticks to charge for `count` steps of `seconds` seconds that a clock which may run `drift` from real time
counted: the steps' length over what the drift leaves of it, rounded up once. None where the clock states no drift, or
one of 1: such a time has no bound. -/
def ticksCharged (count : Nat) (seconds : Ratio) (tick : Figure) (drift : Option Figure) : Option Nat :=
  drift.bind fun q =>
    let d : Nat := seconds.den * (q.1.den - q.1.num.toNat) * tick.1.num.toNat
    if d = 0 then none else some ((count * seconds.num * q.1.den * tick.1.den + (d - 1)) / d)

/-- What a clock that may run `drift` from real time leaves of `ticks` ticks it counted, rounded down: nothing where it
states no drift. -/
def ticksKept (ticks : Nat) (drift : Option Figure) : Nat :=
  match drift with
  | none => 0
  | some q => ticks * (q.1.den - q.1.num.toNat) / q.1.den

/-- The steps of `seconds` seconds that surely end within `ticks` ticks when a clock that may run `drift` from real
time counts them: as many as, charged (`ticksCharged`), still fit. None where the clock states no drift. -/
def stepsWithin (ticks : Nat) (seconds : Ratio) (tick : Figure) (drift : Option Figure) : Nat :=
  match drift with
  | none => 0
  | some q =>
    ticks * tick.1.num.toNat * (q.1.den - q.1.num.toNat) * seconds.den / (tick.1.den * q.1.den * seconds.num)

/-- **Where a series of steps lies in the monitoring period**: step `first` of the series begins at the period's tick
`tick`, and `device` is the auditor's device that numbers the steps, on the clock of the auditor's device it is in, so
the drift the hardware description states for that host is the series' (`HardwareDescription.drift?`). A series older than the period gives the step
it was at when the period began, at tick 0; one that began in the period gives its step 0, at the tick it began. The
auditor gives it, independent of the device an answer's key names (`Account.witness`). -/
structure Origin where
  first : Nat
  tick : Nat
  device : String
  deriving DecidableEq, Repr

/-- The steps of `x` (the first, and the one after the last) that surely lie in a period of `ticks` ticks, for a series
placed at `o` on a clock that may run `drift` from real time: none before `o.first`, and none that might end past the
period's last tick (`stepsWithin`). None when no step is left. -/
def Origin.clip (o : Origin) (seconds : Ratio) (tick : Figure) (ticks : Nat) (drift : Option Figure)
    (x : Nat × Nat) : Option (Nat × Nat) :=
  let a : Nat := max x.1 o.first
  let b : Nat := min x.2 (o.first + stepsWithin (ticks - o.tick) seconds tick drift)
  if a < b then some (a, b) else none

/-- The period's ticks the steps `x` of a series placed at `o` can touch: none before the first, and none from the
second on. The start is the steps before it credited and the end the steps to it charged, so the true ticks lie
between whatever the clock's rate was. -/
def Origin.bounds (o : Origin) (seconds : Ratio) (tick : Figure) (ticks : Nat) (drift : Option Figure)
    (x : Nat × Nat) : Nat × Nat :=
  (min ticks (o.tick + ticksCredited (x.1 - o.first) seconds tick drift),
   min ticks (o.tick + (ticksCharged (x.2 - o.first) seconds tick drift).getD ticks))

/-- The steps `x` surely lie in the period: none is before `o.first`, and the last surely ends by the period's last
tick. -/
def Origin.inside (o : Origin) (seconds : Ratio) (tick : Figure) (ticks : Nat) (drift : Option Figure)
    (x : Nat × Nat) : Bool :=
  decide (o.first ≤ x.1) && decide (x.2 ≤ o.first + stepsWithin (ticks - o.tick) seconds tick drift)

/-- **A monitoring period, as `rows` reads it**: its length in ticks, and where each series of steps lies in it
(`Origin`), by the series' name as an answer writes it: the compact JSON under its amount's `series`, or the empty text
where the amount names none. A series with no origin covers no tick and adds no amount. Both are the auditor's: no
answer states them. -/
structure Monitored where
  ticks : Nat
  origin : String → Option Origin

/-- The steps answer `a` names its span by: its first, and the one after its last. None where it does not hold the
keys, or names no step. -/
def Steps.read (name : Steps) (a : Answer) : Option (Nat × Nat) :=
  match name with
  | .index k => ((k.read a).bind natOf).map fun i => (i, i + 1)
  | .range first last =>
    ((first.read a).bind natOf).bind fun i => ((last.read a).bind natOf).bind fun j =>
      if i ≤ j then some (i, j + 1) else none
  | .run first count =>
    ((first.read a).bind natOf).bind fun i => ((count.read a).bind countOf).bind fun n =>
      if 0 < n then some (i, i + n) else none

/-- **An answer read by an amount's form**: none when the answer does not hold what the form names. An answer that does
not name the steps its form asks for, or the series they are numbered in, is read as one that names no span: it covers
no tick. The reading is of the whole site; `readings` gives it its device. -/
def Amount.read (m : Amount) (tick : Figure) (a : Answer) : Option Reading := do
  let ns : List Nat ← (m.key.read a).bind natsOf
  let es : List (Option Ratio) ← match m.share with
    | none => some (ns.map fun _ => some (Ratio.ofNat 0))
    | some k => (k.read a).bind sharesOf
  guard (es.length == ns.length)
  let error : Ratio ← (m.error.read a).bind ratioOf
  let certified : Bool ← match m.uncertified with
    | .flagged k => (k.read a).bind fun j => j.getBool?.toOption
    | _ => some true
  let series : Option String := match m.series with
    | none => some ""
    | some k => (k.read a).map fun j => j.compress
  let steps : Option (Nat × Nat) := match m.time, series with
    | .steps name _, some _ => name.read a
    | _, _ => none
  let ticks : Nat ← match m.time with
    | .moment => some 0
    | .unstated => some 0
    | .span k seconds => ((k.read a).bind countOf).map fun n => ticksOf n seconds tick
    | .steps _ seconds => some ((steps.map fun s => ticksOf (s.2 - s.1) seconds tick).getD 0)
  let capacity : Option Nat ← match m.capacity with
    | none => some none
    | some k => (k.read a).bind fun j => (natOf j).map fun n => some (n * m.unit.base)
  pure { certified, error, ticks, steps, capacity, series := series.getD "",
         amount := m.unit.base * ((ns.zip es).map fun x => kept x.1 x.2).sum }

/-- A row's standing: an amount certified, an error of 1 or more ("no bound at this period"), or a resource no accepted
answer covers ("not audited: charged at capacity"). -/
inductive Status where
  | certified
  | noBound
  | notAudited
  | unmediated
  deriving DecidableEq, Repr

def Status.name : Status → String
  | .certified => "certified"
  | .noBound => "no bound at this period"
  | .notAudited => "not audited: charged at capacity"
  | .unmediated => "egress not mediated: no bound"

/-- **An accounting row**: the amount (`metric`) of a part at a place, at one reading of the registration; the period's
row, or the row of its `session`-th accepted answer; how many accepted answers it reads; and the capacity, the verified
and the free amounts in the part's unit, with the error, the terms it names and does not price, and the premises it
rests on beyond its answers' own, by name (`premises`). A row that names a premise is no figure of record, and no total
of record counts it. An amount is none where there is no number to print: no bound, or no registered capacity. -/
structure Row where
  metric : String
  part : Part
  place : String
  reading : String
  session : Option Nat := none
  sessions : Nat := 0
  status : Status
  side : Option Side := none
  capacity : Option Nat
  verified : Option Nat
  free : Option Nat
  error : Ratio := ⟨0, 1⟩
  unpriced : List String := []
  premises : List String := []
  deriving DecidableEq, Repr

/-- **A drift taken on a premise**: how far the clock of the auditor's device `host` may run from real time, as a share
of it, where no data sheet bounds it and the hardware description states none for the host; `premise` is the name of the premise that
says so, as the row that rests on it prints it. It is the drift of every device of the auditor's in the host. The
three are the auditor's: no answer states them. -/
structure Premised where
  host : String
  drift : Figure
  premise : String
  deriving DecidableEq, Repr

private def whole : Ratio := ⟨1, 1⟩

private def plus (a b : Ratio) : Ratio := (Ratio.mk' (a.num * b.den + b.num * a.den) (a.den * b.den)).getD whole

/-- The largest total of the amounts of spans no two of which share a step. Each span is its first step, the step
after its last, and its amount. -/
private def disjointMost (xs : List (Nat × Nat × Nat)) : Nat :=
  let sorted : List (Nat × Nat × Nat) := xs.mergeSort fun a b => decide (a.2.1 ≤ b.2.1)
  let table : List (Nat × Nat) := sorted.foldl (fun t x =>
    let before : Nat := ((t.filter fun e => e.1 ≤ x.1).map fun e => e.2).foldl max 0
    let sofar : Nat := (t.map fun e => e.2).foldl max 0
    t ++ [(x.2.1, max sofar (x.2.2 + before))]) []
  (table.map fun e => e.2).foldl max 0

/-- The spans' union, as spans in order no two of which share a step or touch. Each span is its first step and the step
after its last. -/
private def merged (xs : List (Nat × Nat)) : List (Nat × Nat) :=
  (xs.mergeSort fun a b => decide (a.1 ≤ b.1)).foldl (fun (acc : List (Nat × Nat)) x =>
    match acc.getLast? with
    | some y => if x.1 ≤ y.2 then acc.dropLast ++ [(y.1, max y.2 x.2)] else acc ++ [x]
    | none => [x]) []

/-- The ticks two lists of spans of ticks can share: each pair's overlap, summed. -/
private def sharedTicks (xs ys : List (Nat × Nat)) : Nat :=
  (xs.flatMap fun a => ys.map fun b => min a.2 b.2 - max a.1 b.1).sum

/-- The ticks several series surely cover together. Each series gives the ticks it surely covers and the ticks its
spans can touch; the series' covers add, less what any two can share, and no less than the largest alone. -/
private def together (each : List (Nat × List (Nat × Nat))) : Nat :=
  let common : Nat :=
    (each.zipIdx.flatMap fun (a, i) => (each.drop (i + 1)).map fun b => sharedTicks a.2 b.2).sum
  max ((each.map fun e => e.1).foldl max 0) ((each.map fun e => e.1).sum - common)

/-- The row of amount `m` certified as `n` at `error`, against capacity `total`: the other amount follows, and neither
is printed at an error of 1 or more. A free amount is at most the capacity. -/
private def certifiedRow (m : Amount) (place reading : String) (total : Option Nat) (n : Nat) (error : Ratio)
    (sessions : Nat) (session : Option Nat) : Row :=
  let n : Nat := match m.side, total with
    | .free, some c => min n c
    | _, _ => n
  let other : Option Nat := total.map fun c => c - n
  let bounded : Bool := !whole.le error
  { metric := m.metric, part := m.part, place, reading, session, sessions, side := some m.side, error,
    status := if bounded then .certified else .noBound,
    capacity := total,
    verified := if bounded then (match m.side with | .verified => some n | .free => other) else none,
    free := if bounded then (match m.side with | .verified => other | .free => some n) else none,
    unpriced := m.unpriced }

/-- The rows of amount `m` witnessed by the auditor's device `witness` (none: of the whole site), from its accepted
answers' readings `rs`, at each reading of the capacity of the leaves that device reaches. None when the site holds no
such leaf.

A named span counts only where it surely lies in the period, which `origin` says for its series: a series with no
origin, one whose device has no drift under `clock`, a step before the period and a step that might end past its last
tick count for nothing. `clock` gives a device's drift: the hardware description's own for a row that takes no premise. A span that
names no steps cannot be placed, and that it is the period's is the caller's to hold; it covers its length less its
clock's drift.

A flow's amounts add only over spans shown disjoint. Its verified amount is the largest total over certified answers
whose named spans lie whole in the period, are of one series and are pairwise disjoint, or the largest amount of one
that names no span, whichever is more: two answers of one span, or of overlapping spans, count the larger once, and an
answer that names no span, or a span of another series, adds to none. The total is sound because each span's amount is
a lower bound on what its own steps did, and what disjoint steps did adds: of three spans in a chain, the two ends add
where they outweigh the middle. Its free amount is the amounts of the certified answers with a step surely in the
period, summed, plus the capacity of the period's ticks they do not surely cover. A series' cover is its steps surely
in the period, joined and counted once, their length less its clock's drift, rounded down once a series. Two series'
covers add less the ticks their spans can share, each span taken at the widest its clock's drift allows (`together`).
The longest span that names no steps counts instead where it is more. Where the registration holds no capacity for the
ticks not covered it prints no amount.

An amount at a moment has a row for each session and one for the period: the least verified, or the most free, of its
sessions. The period's error is its answers' as the amount's `pool` says, for a flow and for a moment alike. -/
def Amount.rows (m : Amount) (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (tick : Figure)
    (ticks : Nat) (origin : String → Option Origin) (clock : String → Option Figure) (witness : Option String)
    (rs : List Reading) : List Row :=
  let xs := m.part.leavesAt S witness
  let totals : List (String × Option Nat) :=
    match m.part.capacity S digest A ticks xs with
    | [] => [("", none)]
    | cs => cs.map fun c => (c.1, some c.2)
  let at_ : String := m.part.placeAt S witness
  let error : Ratio := match m.pool, rs with
    | .once, [r] => r.error
    | .once, _ => whole
    | .sum, _ => rs.foldl (fun e r => plus e r.error) ⟨0, 1⟩
  if xs.isEmpty then [] else totals.flatMap fun (reading, total) =>
    if m.part.flow then
      let good := rs.filter fun r => r.certified
      let unnamed : List Reading := good.filter fun r => r.steps.isNone
      let seconds : Ratio := match m.time with
        | .steps _ s => s
        | _ => ⟨0, 1⟩
      let series : List String := (good.map fun r => r.series).eraseDups
      let drift : String → Option Figure := fun s => (origin s).bind fun o => clock o.device
      let within : List (List (Nat × Nat × Nat)) := series.map fun s =>
        good.filterMap fun r => (origin s).bind fun o => r.steps.bind fun x =>
          if r.series = s ∧ o.inside seconds tick ticks (drift s) x then some (x.1, x.2, r.amount) else none
      let covers : List (Nat × List (Nat × Nat)) := series.map fun s =>
        match origin s with
        | none => (0, [])
        | some o =>
          let sure : List (Nat × Nat) :=
            (merged (good.filterMap fun r => if r.series = s then r.steps else none)).filterMap fun x =>
              o.clip seconds tick ticks (drift s) x
          (ticksCredited ((sure.map fun x => x.2 - x.1).sum) seconds tick (drift s),
           sure.map fun x => o.bounds seconds tick ticks (drift s) x)
      let reaching : List Reading := good.filter fun r =>
        ((origin r.series).bind fun o => r.steps.bind fun x => o.clip seconds tick ticks (drift r.series) x).isSome
      let cover : Nat :=
        max (together covers) ((unnamed.map fun r => ticksKept r.ticks (drift r.series)).foldl max 0)
      let uncovered : Nat := ticks - cover
      let charged : Nat := ((m.part.capacity S digest A uncovered xs).lookup reading).getD 0
      let n : Nat := match m.side with
        | .verified => max ((within.map disjointMost).foldl max 0) ((unnamed.map fun r => r.amount).foldl max 0)
        | .free => ((reaching ++ unnamed).map fun r => r.amount).sum + charged
      let row : Row := certifiedRow m at_ reading total n error rs.length none
      if m.side = .free ∧ total = none ∧ 0 < uncovered then
        [{ row with status := .notAudited, verified := none, free := none }]
      else [row]
    else
      let each : List (Nat × Ratio) := rs.map fun r =>
        let fits : Bool := r.certified && (r.capacity.all fun c => decide (c ≤ total.getD c))
        let rest : Nat := match r.capacity, total with
          | some c, some C => C - c
          | _, _ => 0
        match m.side, fits with
        | .verified, true => (r.amount, r.error)
        | .verified, false => (0, r.error)
        | .free, true => (r.amount + rest, r.error)
        | .free, false => (total.getD r.amount, r.error)
      let worst : Nat := match m.side with
        | .verified => each.foldl (fun n x => min n x.1) ((each.head?.map fun x => x.1).getD 0)
        | .free => each.foldl (fun n x => max n x.1) 0
      (each.zipIdx.map fun (x, i) => certifiedRow m at_ reading total x.1 x.2 1 (some i)) ++
        [certifiedRow m at_ reading total worst error rs.length none]

/-- The device an answer under account `c` was witnessed by, at `S` registered for auditor `A`: `some none` where the
account names no witness, the whole site; `some (some i)` where the key the answer names under `c.witness` is held by
the auditor's one device `i` (`HardwareDescription.holder`); none where it names no key, or one that no device or more than one
holds. -/
def witnessOf (S : HardwareDescription) (A : HardwareDescription.Registration.Auditor) (c : Account) (a : Answer) : Option (Option String) :=
  match c.witness with
  | none => some none
  | some k => (((k.read a).bind fun j => j.getStr?.toOption).bind (S.holder A)).map fun x => some x.id

/-- **What the accepted answers certify**, amount by amount, at `S` registered for auditor `A`. An answer counts for an
account when it names the account's protocol, accepts, rests only on accepted answers among `answers` (`Rests.held`),
and is witnessed as the account says (`witnessOf`); of such an answer, each amount of a form `rows` reads that the
answer holds, at the device that witnessed it. -/
def readings (S : HardwareDescription) (A : HardwareDescription.Registration.Auditor) (tick : Figure) (accounts : List Account)
    (answers : List Answer) : List (Amount × Reading) :=
  accounts.flatMap fun c =>
    let named : List (Answer × Option String) := answers.filterMap fun a =>
      if a.protocol == c.protocol && a.verdict == .accept && c.rests.all fun r => r.held a answers then
        (witnessOf S A c a).map fun w => (a, w)
      else none
    (c.amounts.filter fun m => m.Formed).flatMap fun m =>
      named.filterMap fun (a, witness) => (m.read tick a).map fun r => (m, { r with witness })

/-- The rows of what no counted answer covers: for each part, the leaves no reading's device reaches, where no reading
is of the whole site, charged at capacity over the period. Their capacity is none where the registration holds
none. -/
def unaudited (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (ticks : Nat)
    (cs : List (Amount × Reading)) : List Row :=
  Part.all.flatMap fun p =>
    let covered : List String := (cs.filter fun x => x.1.part.same p).flatMap fun x => x.1.part.leavesAt S x.2.witness
    let rest : List String := (p.leaves S).filter fun x => !covered.contains x
    let totals : List (String × Option Nat) :=
      match p.capacity S digest A ticks rest with
      | [] => [("", none)]
      | ks => ks.map fun k => (k.1, some k.2)
    if rest.isEmpty then [] else totals.map fun (reading, total) =>
      { metric := "not audited", part := p, place := ", ".intercalate rest, reading, status := .notAudited,
        capacity := total, verified := some 0, free := total }

/-- The rows of the device memory no leaf holds: a device's sheet states its memory, its memory leaves hold at most
that (`HardwareDescription.Entry.Capacity`), and an answer names leaves, so the bytes of the sheet beyond the leaves' are charged at
capacity. -/
def unregistered (S : HardwareDescription) (digest : Sheet → String) : List Row :=
  S.units.filterMap fun d => (S.sheetOf digest d).bind fun k =>
    let rest : Nat := 8 * (k.mem - S.held d)
    if rest = 0 then none
    else some { metric := "not audited", part := .memory [.hbm], place := d, reading := "registered",
                status := .notAudited, capacity := some rest, verified := some 0, free := some rest }

/-- **The accounting rows** of the site `S`, over the monitoring period `period` in the hardware description's units of time, from the
protocols' `answers` read by their `accounts`: the rows of each amount for each of the auditor's devices its answers
were witnessed by, or for the whole site, then the rows of what none covers and of the device memory no leaf holds.
`S` is the hardware description at the period's last head, and `answers` those of the windows whose records name a head of the period,
both the composite's: the registration only adds, so a device and a key registered at an earlier head of the period
are in `S` unchanged. A witness's key is read in `S`, so a key registered later in the period than an answer is still
found: that the key was registered at the head the answer's window fixed is the composite's to hold, a limit of this
file. `digest` and `A` are the registration's: the sheets' digest and the auditor, whose devices' keys
`HardwareDescription.holder` reads and whose estimate compute's `bound` reading reads. No row where the
hardware description states no unit of time. Where a link of the hardware description says no certifier splits it (`HardwareDescription.mediated` is false),
bits leave by a way no answer counts, so every row of a link prints no amount, a certified one too, and says why.

A row that takes no premise reads a device's drift from the hardware description alone: the drift the auditor's device it is in states
(`HardwareDescription.drift?`), and a device at the site, or in a host that states none, times nothing. `premised` lists drifts taken
on a premise, for auditor's devices whose locations state none. A flow's amount with a series timed on a device in such a
host has, after its rows that take no premise, the same rows with those series covered at the premised drifts; each
names the premises it rests on (`Row.premises`). The rows that take no premise are as they are without the list, so a
premised row adds to none of them and replaces none. A premise for a host that is no auditor's device of the hardware description is
refused, by the premise's name: a premise is taken for a clock the registration holds, and no row is printed beside
one for a clock it does not. -/
def rows (S : HardwareDescription) (digest : Sheet → String) (A : HardwareDescription.Registration.Auditor) (period : Monitored)
    (accounts : List Account) (answers : List Answer) (premised : List Premised := []) : Except String (List Row) := do
  if let some q := premised.find? fun q => S.kind? q.host ≠ some .auditorHost then
    throw s!"premise {q.premise}: {q.host} is no auditor's device of the hardware description"
  let some tick := S.timeUnit | pure []
  let cs := readings S A tick accounts answers
  let groups : List (Amount × Option String) := (cs.map fun x => (x.1, x.2.witness)).eraseDups
  let stated : String → Option Figure := S.drift?
  let taken : String → Option Premised := fun d =>
    if (stated d).isSome then none else (S.clock? d).bind fun h => premised.find? fun q => q.host == h
  let assumed : String → Option Figure := fun d => (stated d).orElse fun _ => (taken d).map fun q => q.drift
  let all : List Row :=
    (groups.flatMap fun g =>
        let rs : List Reading := (cs.filter fun x => x.1 = g.1 ∧ x.2.witness = g.2).map fun x => x.2
        let names : List String :=
          ((rs.filter fun r => r.certified).filterMap fun r =>
            (period.origin r.series).bind fun o => (taken o.device).map fun q => q.premise).eraseDups
        g.1.rows S digest A tick period.ticks period.origin stated g.2 rs ++
          (if g.1.part.flow && !names.isEmpty then
            (g.1.rows S digest A tick period.ticks period.origin assumed g.2 rs).map fun r =>
              { r with premises := names }
          else [])) ++
      unaudited S digest A period.ticks cs ++ unregistered S digest
  pure <| if S.mediated then all
    else all.map fun r =>
      if r.part = .egress then { r with status := .unmediated, capacity := none, verified := none, free := none } else r

/-- A row as JSON, under the shared column names: `metric`, `verified`, `capacity`, `free` and `error`, with the part,
its unit, the place, the premises, the reading, the session, the count of answers, the standing and the terms not
priced. An amount with no number is `null`, and its row's `status` says why. -/
def Row.toJson (r : Row) : Json :=
  let cell (n : Option Nat) : Json := match n with
    | some n => Lean.toJson n
    | none => .null
  Json.mkObj [("capacity", cell r.capacity), ("error", .str r.error.toString), ("free", cell r.free),
    ("metric", .str r.metric), ("part", .str r.part.name), ("place", .str r.place),
    ("premises", Json.arr (r.premises.map Json.str).toArray), ("reading", .str r.reading),
    ("session", cell r.session), ("sessions", Lean.toJson r.sessions), ("status", .str r.status.name),
    ("unit", .str r.part.unit), ("unpriced", Json.arr (r.unpriced.map Json.str).toArray), ("verified", cell r.verified)]

end Account

end Core
