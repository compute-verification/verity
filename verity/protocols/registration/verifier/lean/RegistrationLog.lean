module

public import CoreProtocol.Protocol
public import CoreHardware
public import CoreHardwareExample
public import RegistrationLog.HardwareCheck
public import Base.Hash
meta import CoreProtocol.Protocol
meta import CoreHardware
meta import CoreHardwareExample
meta import RegistrationLog.HardwareCheck
meta import Base.Hash

/-!
# The registration log

A deployment's registration is one append-only log of entries, each naming the head of the log before it
(`Entry.previous`): the digest of the log's last entry, or of its composite's genesis when the log is empty. So the head
names the whole log. An entry is one of three kinds, each under its own versioned format:

* **site** (`verity/registration/site/v1`): the hardware description's own registration entry (`Core.HardwareDescription.Registration.Entry`), the
  sheets, locations and links it adds to the hardware description (`Core.HardwareDescription`), its JSON, digest and check the hardware description's.
* **information** (`verity/registration/information/v1`): the items it registers, each once in the log (`Item.key`):
  θ, each registered value (weights, initial state, tables) by its committed root, and the registered compiler `B` that compiles
  advice into the circuit (its digest, its advice's format and its public cap `ℓ` on one execution phase's reported
  advice, in bits). Registration registers the site, θ and `B`, not the circuit `B` builds; a subprotocol's Program and
  parameters, and the proof system, are that protocol's public verifier parameters, not registration. An item may also
  name a run's configuration by its SHA-512 (`configuration`, its `digest`); the log has no coin and no run to hold
  it before, so the check refuses it (`configuration-unordered`).
* **declaration** (`verity/registration/declaration/v1`): a day's circuit (`Declared`, the spec's
  `Verity.Registration.Declared`): the day, by its index among the monitoring period's days, its program's digest, and
  its block Definitions by descriptor key. The prover declares one circuit a day, before the day's first coin, so a
  second declaration of a day is refused; a window's program is its day's (`View.declared?`).

An entry's digest is `SHA-512(format ‖ 0 ‖ canon(entry))` over the entry's canonical JSON, its format and `previous`
among its keys, and the genesis of a composite's log is the hardware description's (`Core.HardwareDescription.Registration.sha512`), so a log of site
entries alone has the hardware description's head. Registration is ASCII-only without DEL: a log or parameters holding any other
character, as itself or escaped, is refused (`ascii`, in `Core.canonicalJson`'s words) before any entry is read.

The check (`check`) holds each entry to the log before it, and refuses the first entry that fails by the first check it
fails: a site entry by the hardware description's checks (`Core.HardwareDescription.Registration.Entry.refusal`, `previous` first), an information
entry by `previous`, then `configuration-unordered`, then `duplicate-information`, no item registered twice, and a declaration by `previous` and then
`duplicate-declaration`, no day declared twice. A site entry's checks hold of an information entry or a declaration
whenever they held of the log before it, which it adds no hardware to.

A subprotocol reads its view of the log by projection (`View`): the hardware description, θ's values, the registered compiler and the days'
registered circuits, at the head. As a
core protocol (`protocol`, `verity/registration/log/v1`) the log is the commitment, its head the digest, and the
parameters the auditor's own: the composite and the hardware description's auditor (`Core.HardwareDescription.Registration.Auditor`: its data sheets,
the tolerance it allows a sheet's figures around their estimates, and its devices' keys).
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Core.Registration

open Lean (Json)
open Flock (V)
open Core.HardwareDescription.Registration (Composite Auditor)

def INFORMATION : String := "verity/registration/information/v1"
def DECLARATION : String := "verity/registration/declaration/v1"
def protocolId : String := "verity/registration/log/v1"

/-- One of θ's registered values (weights, initial state, tables) by its committed root: its name, the root as hex, its
rows (`leaves`) of `words` words of `wordBits` bits (16 or 32), the hex id of the domain its leaves are hashed under,
which binds no window, and for public weights their checkpoint's SHA-512. -/
structure Theta where
  value : String
  root : String
  leaves : Nat
  words : Nat
  wordBits : Nat := 16
  domain : String
  checkpoint : Option String := none
  deriving DecidableEq, Repr

/-- The registered compiler `B`: its digest, the format of the advice it compiles, and its public cap `ℓ` on one execution
phase's reported advice, in bits. -/
structure Builder where
  digest : String
  advice : String
  cap : Nat
  deriving DecidableEq, Repr

/-- An item of an information entry: one of θ's values, the registered compiler, or a run's configuration by its
SHA-512 as hex (`digest`). The log has no coin and no run to order a configuration item against, so the check refuses
every one (`configuration-unordered`). -/
inductive Item
  | theta (t : Theta)
  | builder (b : Builder)
  | configuration (digest : String)
  deriving DecidableEq, Repr

/-- What an item registers, which the log registers once: each θ value by its name, one registered compiler, and one
configuration. -/
def Item.key : Item → String
  | .theta t => "theta " ++ t.value
  | .builder _ => "builder"
  | .configuration _ => "configuration"

/-- A day's registered circuit: the day, by its index among the monitoring period's days, the digest of the circuit's
program as hex, and its block Definitions by descriptor key. -/
structure Declared where
  day : Nat
  program : String
  blocks : List String
  deriving DecidableEq, Repr

/-- **An entry of the registration log**: the hardware description's site entry, an information entry naming the head of the log it
follows and the items it registers, or a declaration naming that head and the day's circuit. -/
inductive Entry
  | site (e : HardwareDescription.Registration.Entry)
  | information (previous : String) (items : List Item)
  | declaration (previous : String) (d : Declared)
  deriving DecidableEq

/-- The head of the log the entry follows. -/
def Entry.previous : Entry → String
  | .site e => e.previous
  | .information p _ => p
  | .declaration p _ => p

/-- **The registration log**, oldest entry first. -/
abbrev Log := List Entry

/-! ## Canonical JSON -/

def Item.toJson : Item → Json
  | .theta t => Json.mkObj ((t.checkpoint.map fun c => [("checkpoint_sha512", Json.str c)]).getD [] ++
      [("domain", .str t.domain), ("kind", .str "theta"), ("leaves", Lean.toJson t.leaves), ("root", .str t.root),
       ("value", .str t.value)] ++ (if t.wordBits == 16 then [] else [("word_bits", Lean.toJson t.wordBits)]) ++
      [("words", Lean.toJson t.words)])
  | .builder b => Json.mkObj [("advice", .str b.advice), ("cap", Lean.toJson b.cap), ("digest", .str b.digest),
      ("kind", .str "builder")]
  | .configuration d => Json.mkObj [("digest", .str d), ("kind", .str "configuration")]

def Declared.toJson (d : Declared) : Json :=
  Json.mkObj [("blocks", .arr (d.blocks.map Json.str).toArray), ("day", Lean.toJson d.day), ("program", .str d.program)]

def Entry.format : Entry → String
  | .site _ => HardwareDescription.SITE
  | .information .. => INFORMATION
  | .declaration .. => DECLARATION

def Entry.toJson : Entry → Json
  | .site e => e.toJson
  | .information p items =>
    Json.mkObj [("format", .str INFORMATION), ("items", .arr (items.map Item.toJson).toArray), ("previous", .str p)]
  | .declaration p d =>
    Json.mkObj [("blocks", .arr (d.blocks.map Json.str).toArray), ("day", Lean.toJson d.day),
      ("format", .str DECLARATION), ("previous", .str p), ("program", .str d.program)]

/-- **An entry's digest**: `SHA-512(format ‖ 0 ‖ canon(entry))`, a site entry's the hardware description's. -/
def Entry.digest (e : Entry) : String := HardwareDescription.tagged e.format e.toJson

/-- The head of a composite's empty log, the hardware description's. -/
def genesis (c : Composite) : String := HardwareDescription.Registration.sha512.genesis c

/-- **The log's head**, which names it: its last entry's digest, or its composite's genesis when it is empty. -/
def head (c : Composite) (log : Log) : String :=
  match log.getLast? with
  | none => genesis c
  | some e => e.digest

/-- A site entry adding `s`, to chain. -/
def site (s : HardwareDescription.Entry) : String → Entry := fun p => .site (.site p s)

/-- An information entry registering `items`, to chain. -/
def information (items : List Item) : String → Entry := fun p => .information p items

/-- A declaration of `d`, to chain. -/
def declaration (d : Declared) : String → Entry := fun p => .declaration p d

/-- The log of `entries` in order, each following the head of the log before it. -/
def chain (c : Composite) (entries : List (String → Entry)) : Log :=
  (entries.foldl (fun (acc : Log × String) f =>
    let e := f acc.2
    (acc.1 ++ [e], e.digest)) ([], genesis c)).1

/-! ## Decoding: exactly what `toJson` writes -/

open Core.HardwareDescription (exactly)

def hex64 (j : Json) (what : String) : V String := do
  let s ← Flock.J.asStr j what
  let b ← (Flock.unhex s).mapError (s!"{what}: " ++ ·)
  if b.size != 64 then throw s!"{what}: not a SHA-512 digest (64 bytes)"
  pure s

def Item.ofJson (j : Json) : V Item := do
  match ← Flock.J.str j "kind" "an item" with
  | "theta" =>
    let has := fun k => (j.getObjVal? k).isOk
    exactly j ((if has "checkpoint_sha512" then ["checkpoint_sha512"] else []) ++
      ["domain", "kind", "leaves", "root", "value"] ++ (if has "word_bits" then ["word_bits"] else []) ++ ["words"])
      "a theta item"
    let wordBits ← if has "word_bits" then Flock.J.nat j "word_bits" "a theta item" else pure 16
    if has "word_bits" && wordBits != 32 then throw "a theta item: word_bits is 32 when present (16 is left out)"
    pure (.theta { value := ← Flock.J.str j "value" "a theta item",
                   root := ← hex64 (← Flock.J.get j "root" "a theta item") "a theta item's root",
                   leaves := ← Flock.J.nat j "leaves" "a theta item", words := ← Flock.J.nat j "words" "a theta item",
                   wordBits, domain := ← hex64 (← Flock.J.get j "domain" "a theta item") "a theta item's domain",
                   checkpoint := ← if has "checkpoint_sha512" then
                     some <$> hex64 (← Flock.J.get j "checkpoint_sha512" "a theta item") "a theta item's checkpoint"
                     else pure none })
  | "builder" =>
    exactly j ["advice", "cap", "digest", "kind"] "a builder item"
    pure (.builder { digest := ← hex64 (← Flock.J.get j "digest" "the builder") "the builder's digest",
                     advice := ← Flock.J.str j "advice" "the builder", cap := ← Flock.J.nat j "cap" "the builder" })
  | "configuration" =>
    exactly j ["digest", "kind"] "a configuration item"
    pure (.configuration (← hex64 (← Flock.J.get j "digest" "the configuration") "the configuration's digest"))
  | k => throw s!"an item: kind {k} is not one of [theta, builder, configuration]"

def Entry.ofJson (j : Json) : V Entry := do
  let format ← Flock.J.str j "format" "an entry"
  if format == HardwareDescription.SITE then Entry.site <$> HardwareDescription.Registration.Entry.ofJson j
  else if format == INFORMATION then
    exactly j ["format", "items", "previous"] "an information entry"
    pure (.information (← Flock.J.str j "previous" "an entry")
      (← (← Flock.J.arr j "items" "an information entry").toList.mapM Item.ofJson))
  else if format == DECLARATION then
    exactly j ["blocks", "day", "format", "previous", "program"] "a declaration"
    let previous ← hex64 (← Flock.J.get j "previous" "an entry") "an entry's previous"
    let day ← Flock.J.nat j "day" "a declaration"
    let program ← hex64 (← Flock.J.get j "program" "a declaration") "a declaration's program"
    let blocks ← (← Flock.J.arr j "blocks" "a declaration").toList.mapM (Flock.J.asStr · "a declaration's block")
    pure (.declaration previous { day, program, blocks })
  else throw s!"an entry: format {format} is not one of [{HardwareDescription.SITE}, {INFORMATION}, {DECLARATION}]"

/-- The log as committed: its composite and its entries, `{"composite": NAME, "entries": [...]}`. -/
structure Committed where
  composite : Composite
  log : Log

def Committed.toJson (c : Committed) : Json :=
  Json.mkObj [("composite", .str c.composite.name), ("entries", .arr (c.log.map Entry.toJson).toArray)]

def Committed.ofJson (j : Json) : V Committed := do
  exactly j ["composite", "entries"] "the log"
  pure { composite := ← HardwareDescription.Registration.Composite.ofJson (← Flock.J.get j "composite" "the log"),
         log := ← (← Flock.J.arr j "entries" "the log").toList.mapM Entry.ofJson }

/-! ## The check -/

/-- A refusal: a site entry's, by the hardware description's check that fails, `duplicate-information`, `duplicate-declaration`, or
`configuration-unordered`, an information entry that registers a configuration, which the log has no coin or run to
order against. -/
inductive Refusal
  | site (r : HardwareDescription.Registration.Refusal)
  | duplicateInformation
  | duplicateDeclaration
  | configurationUnordered
  deriving DecidableEq, Repr

def Refusal.name : Refusal → String
  | .site r => r.name
  | .duplicateInformation => "duplicate-information"
  | .duplicateDeclaration => "duplicate-declaration"
  | .configurationUnordered => "configuration-unordered"

def nodup : List String → Bool
  | [] => true
  | x :: xs => !xs.contains x && nodup xs

/-- The log so far, folded: its hardware description, its information items in order, its declarations in order, its head, its
length, and the head of each of its prefixes with the prefix's length, shortest first. -/
structure State where
  site : HardwareDescription
  items : List Item
  declared : List Declared := []
  head : String
  first : Option String := none
  entries : Nat
  heads : List (Nat × String)

def State.empty (c : Composite) : State :=
  { site := ⟨[], [], []⟩, items := [], head := genesis c, entries := 0, heads := [(0, genesis c)] }

/-- The first check the entry `e` fails against the log folded to `s`, or `none`: a site entry's the hardware description's, under its
deployed digests. -/
def Entry.refusal (A : Auditor) (c : Composite) (s : State) : Entry → Option Refusal
  | .site e => (e.refusal HardwareDescription.Registration.sha512 A c s.site s.head).map .site
  | .information p items =>
    if p ≠ s.head then some (.site .previous)
    else if items.any (fun | .configuration _ => true | _ => false) then some .configurationUnordered
    else if nodup ((s.items ++ items).map Item.key) then none else some .duplicateInformation
  | .declaration p d =>
    if p ≠ s.head then some (.site .previous)
    else if s.declared.any (·.day == d.day) then some .duplicateDeclaration else none

def State.add (s : State) (e : Entry) : State :=
  let s : State := { s with head := e.digest, first := s.first.orElse fun _ => some e.digest, entries := s.entries + 1,
                            heads := s.heads ++ [(s.entries + 1, e.digest)] }
  match e with
  | .site x => { s with site := s.site.add x.added }
  | .information _ items => { s with items := s.items ++ items }
  | .declaration _ d => { s with declared := s.declared ++ [d] }

/-- **The check**: the log folded entry by entry, each held to the log before it; or the first entry that fails, by its
index and the first check it fails; or, where every entry passes and the hardware description the log folds to is not complete against
the auditor's figures (`HardwareDescription.Registration.Complete`), `inventory` at the log's length. -/
def check (A : Auditor) (c : Composite) (log : Log) : Except (Nat × Refusal) State := do
  let s ← log.foldlM (fun s e => match e.refusal A c s with
    | some r => .error (s.entries, r)
    | none => .ok (s.add e)) (State.empty c)
  if HardwareDescription.Registration.Complete HardwareDescription.Registration.sha512 A s.site then pure s else .error (s.entries, .site .inventory)

/-! ## Views: what a subprotocol reads of the log -/

/-- What a subprotocol reads of an accepted log, at its head: the hardware description, θ's registered values in order, the registered
compiler, the days' registered circuits in order, the head, `first`, the head after the log's first entry (none for
an empty log): the log only appends, so every later head of this log has the same one, and a value bound to it is bound
to this log whatever is registered after; and the head of each prefix of the log with the prefix's length (`heads`,
shortest first), the heads an answer may name. -/
structure View where
  site : HardwareDescription
  theta : List Theta
  builder : Option Builder
  declarations : List Declared := []
  head : String
  first : Option String := none
  heads : List (Nat × String) := []

def State.view (s : State) : View :=
  { site := s.site, head := s.head, first := s.first,
    theta := s.items.filterMap fun | .theta t => some t | _ => none,
    builder := s.items.findSome? fun | .builder b => some b | _ => none,
    declarations := s.declared, heads := s.heads }

/-- θ's registered value named `value`. -/
def View.value? (v : View) (value : String) : Option Theta := v.theta.find? (·.value == value)

/-- **Day `day`'s registered circuit**, the spec's `Verity.Registration.declared`: the one declaration of the day in an
accepted log, or `none` when the log declares no circuit for it. A window of that day runs its program. -/
def View.declared? (v : View) (day : Nat) : Option Declared := v.declarations.find? (·.day == day)

def View.toJson (v : View) : Json :=
  Json.mkObj [("builder", match v.builder with | some b => Item.toJson (.builder b) | none => .null),
    ("declarations", .arr (v.declarations.map Declared.toJson).toArray),
    ("first", match v.first with | some h => .str h | none => .null), ("head", .str v.head),
    ("heads", .arr (v.heads.map fun (n, h) => Json.mkObj [("entries", Lean.toJson n), ("head", .str h)]).toArray),
    ("site", v.site.toJson), ("theta", .arr (v.theta.map (Item.toJson ∘ .theta)).toArray)]

/-! ## The core protocol -/

structure Params where
  composite : Composite
  auditor : Auditor

/-- Registration is ASCII without DEL, refused in `Core.canonicalJson`'s words: `j`'s strings, unescaped
(`Flock.canonUtf8`), hold no character from 0x7f up, so its digest is the same however a canonical JSON escapes the rest.
`Flock.canon` escapes such a character, so the bytes can't be the test: a `\u00e9` in the committed text is refused as
`é` is. -/
def ascii (j : Json) : V Unit :=
  if ((Flock.canonUtf8 j).toOption.getD "").all (fun (c : Char) => c.toNat < 0x7f) then pure ()
  else throw "not ASCII without DEL (a byte at or above 0x7f)"

def Params.ofJson (j : Json) : V Params := do
  ascii j
  exactly j ["auditor", "composite"] "the params"
  pure { composite := ← HardwareDescription.Registration.Composite.ofJson (← Flock.J.get j "composite" "the params"),
         auditor := ← HardwareDescription.Registration.Auditor.ofJson (← Flock.J.get j "auditor" "the params") }

/-- The log as committed, and its head as bytes. -/
structure Commitment where
  committed : Committed
  head : ByteArray

def commitmentOf (b : ByteArray) : V Commitment := do
  let j ← canonicalJson b
  ascii j
  let committed ← Committed.ofJson j
  pure { committed, head := ← Flock.unhex (head committed.composite committed.log) }

def evidenceOf (b : ByteArray) : V Unit := do
  exactly (← canonicalJson b) [] "the evidence"

def checkLog (p : Params) (c : Commitment) (_ : Unit) : Outcome Json Json :=
  if c.committed.composite != p.composite then
    .reject s!"composite: the log is {c.committed.composite.name}'s, not {p.composite.name}'s"
  else match check p.auditor p.composite c.committed.log with
    | .error (i, r) => .reject s!"entry {i}: {r.name}"
    | .ok s => .accept s.view.toJson (Json.mkObj [("entries", Lean.toJson s.entries)])

/-- **The registration log's check** as a core protocol, `verity/registration/log/v1`: the parameters are the auditor's
(`{"auditor": AUDITOR, "composite"}`, the auditor as `Core.HardwareDescription.Registration.Auditor.ofJson` reads it), the commitment
is the log (`{"composite", "entries": [ENTRY]}`) with its head as digest, the evidence is `{}`. It accepts a log the
check passes, making public its view (`View.toJson`: its site, θ, registered compiler (`builder`), declarations, head and its
prefixes' heads, each `{"entries", "head"}`) and keeping its
length, and rejects the first entry the check refuses as `entry I: REFUSAL`, and a log or parameters outside ASCII
without DEL as not ASCII. It is never undecided. -/
def protocol : Protocol where
  id := protocolId
  Params := Params
  Commitment := Commitment
  Evidence := Unit
  Public := Json
  Profile := Json
  params := Params.ofJson
  commitment := commitmentOf
  evidence := evidenceOf
  digest c := c.head
  check := checkLog
  publicJson := id
  profileJson := id

/-! ## An example: one node's onsite site, then its information -/

namespace Example

open Core.HardwareDescription (Sheet Loc Link Figure outside)

open Core.HardwareDescription.Example (fig sheet clocked rated keys lms auditor hex locs links)

def weights : Theta :=
  { value := "weights", root := hex 'a', leaves := 4, words := 64, domain := hex 'b', checkpoint := some (hex 'c') }

def items : List Item :=
  [.theta weights, .theta { value := "state", root := hex 'd', leaves := 1, words := 8, wordBits := 32, domain := hex 'e' },
   .builder { digest := hex 'f', advice := "verity/advice/v1", cap := 32 }]

/-- Day 0's circuit: its program's digest and its one block Definition. -/
def day0 : Declared := { day := 0, program := hex '1', blocks := ["block0"] }

def entries : List (String → Entry) := [site ⟨[sheet], locs, links⟩, information items, declaration day0]

/-- A site entry adding only `k`. -/
def stating (k : Sheet) : List (String → Entry) := [site ⟨[k], [], []⟩]

def refusal (c : Composite) (entries : List (String → Entry)) (A : Auditor := auditor) : Option (Nat × Refusal) :=
  match check A c (chain c entries) with
  | .ok _ => none
  | .error r => some r

/-- A tolerance of `n / d` around the auditor's sheets. -/
def at_ (n : Nat) (d : Nat := 1) : Auditor := { auditor with tolerance := fig n d }

#guard refusal .onsite entries == none
#guard ((check auditor .onsite (chain .onsite entries)).toOption.map (·.view.value? "weights")) == some (some weights)
#guard (chain .onsite entries).all fun e => match Entry.ofJson e.toJson with | .ok e' => e' == e | .error _ => false
-- a hardware description decodes from exactly what it encodes to, and from nothing with another key
#guard (HardwareDescription.ofJson (⟨[sheet], locs, links⟩ : HardwareDescription).toJson).toOption == some ⟨[sheet], locs, links⟩
#guard (HardwareDescription.ofJson (Json.mkObj [("links", .arr #[]), ("locs", .arr #[]), ("sheets", .arr #[]), ("tick", .null)])
  ).toOption == none
#guard head .onsite (chain .onsite entries) != head .remote (chain .remote entries)
-- a log of site entries alone is the hardware description's log, with the hardware description's head
#guard head .onsite (chain .onsite [site ⟨[sheet], locs, links⟩]) ==
  HardwareDescription.Registration.head HardwareDescription.Registration.sha512 .onsite [.site (genesis .onsite) ⟨[sheet], locs, links⟩]
-- a log chained for remote is not onsite's
#guard (match check auditor .onsite (chain .remote entries) with | .error r => some r | .ok _ => none) ==
  some (0, .site .previous)
-- onsite: an uplink no certifier splits; remote takes it
private def bare : List (String → Entry) :=
  [site ⟨[sheet], locs.take 4, [{ id := "up0", ends := ("node0", outside), β := some 100, latency := 1 }]⟩]
#guard refusal .onsite bare == some (0, .site .uncertified)
#guard refusal .remote bare == none
-- onsite: memory no challenger reaches
#guard refusal .onsite [site ⟨[sheet], locs.take 5, links.take 2⟩] == some (0, .site .challengerReach)
-- a sheet with no data sheet, a device's memory over its sheet's, a certifier without its key
#guard refusal .remote (stating { sheet with figures := { sheet.figures with sku := "sim-b" } }) ==
  some (0, .site .sheetDigest)
#guard refusal .remote bare { auditor with sheet := fun _ => none } == some (0, .site .sheetDigest)
-- a clock or a peak rate stated five percent off is within a twentieth either way; past it, slow or fast, is refused
#guard refusal .remote (stating (clocked 1900000000)) == none
private def fast : Sheet :=
  { sheet with figures := { (clocked 2100000000).figures with peakRate := (rated .zero 3800000000000000).figures.peakRate } }
#guard refusal .remote (stating fast) == none
#guard refusal .remote (stating (clocked 1899999999)) == some (0, .site .figures)
#guard refusal .remote (stating (rated .uniformS2 2100000000000001)) == some (0, .site .figures)
#guard refusal .remote (stating { sheet with mem := 1 }) == some (0, .site .figures)
-- at tolerance 0 only the sheet's figures; at 1 or more nothing below is refused
#guard refusal .remote (stating (clocked 1999999999)) (at_ 0) == some (0, .site .figures)
#guard refusal .remote (stating (clocked 0)) (at_ 1) == none
#guard refusal .remote (stating (clocked 4000000001)) (at_ 1) == some (0, .site .figures)
-- a zero peak rate is refused even where the tolerance allows it
#guard refusal .remote (stating (rated .uniformU4 0)) (at_ 1) == some (0, .site .figures)
private def over : Loc := { id := "hbm0", kind := .memory, parent := some "gpu0", tier := some .hbm, bytes := (64 <<< 30) + 1 }
#guard refusal .remote [site ⟨[sheet], locs.take 3 ++ [over], []⟩] == some (0, .site .capacity)
#guard refusal .onsite entries { auditor with key := fun _ => some "k1" } == some (0, .site .owner)
-- an auditor's device: the auditor's own, at the site, with its key and its time base; a certifier in it registers as
-- one at the site does; without the auditor's key or time base for the host, or with the host under the prover's,
-- the entry is refused
private def vm0 : Loc :=
  { id := "vm0", kind := .auditorHost, parent := some "site0", owner := .auditor, key := "k2", scheme := lms,
    timebase := some "tb0" }
private def inVm (host : Loc := vm0) : List (String → Entry) :=
  [site ⟨[sheet], (locs.map fun x => if x.id == "cert0" then { x with parent := some "vm0" } else x) ++ [host], links⟩]
private def withVm : Auditor :=
  { auditor with key := fun i => if i == "vm0" then some "k2" else auditor.key i,
                 scheme := fun i => if i == "vm0" then some lms else auditor.scheme i,
                 timebases := [("vm0", "tb0")] }
#guard refusal .onsite inVm withVm == none
#guard refusal .onsite inVm == some (0, .site .owner)
#guard refusal .onsite inVm { withVm with timebases := [("vm0", "tb1")] } == some (0, .site .owner)
#guard refusal .onsite (inVm { vm0 with parent := some "node0" }) withVm == some (0, .site .kind)
-- the auditor's inventory, held of the hardware description the log folds to: a card it lists for the host and the log leaves out, and
-- a memory leaf it has figures for and the log leaves out, are refused at the log's end; a leaf a later entry adds
-- under the registered host passes, and the log before that entry is then refused at its end; a host that states no
-- on-chip state is refused at its entry
private def listing (n : Nat) : Auditor :=
  { auditor with hosts := [("node0", { chip := 1 <<< 25, cards := [(sheet.sku, n)] })] }
#guard refusal .onsite entries (listing 1) == none
#guard refusal .onsite entries (listing 2) == some (3, .site .inventory)
private def withDram : Auditor := { auditor with memory := [("dram0", ⟨"node0", 6554, 1 <<< 31⟩)] }
private def later : String → Entry :=
  site ⟨[], [{ id := "dram0", kind := .memory, parent := some "node0", tier := some .dram, bytes := 1 <<< 31,
               bw := some 6554 }], []⟩
#guard refusal .onsite entries withDram == some (3, .site .inventory)
#guard refusal .onsite (entries ++ [later]) withDram == none
#guard refusal .onsite (entries ++ [later]) == some (3, .site .figures)
-- the head after the first entry: none for an empty log, the first entry's digest after it, and the same after every
-- later entry, where the head has moved
private def viewOf (n : Nat) : Option View :=
  (check auditor .onsite ((chain .onsite entries).take n)).toOption.map (·.view)
#guard (viewOf 0).map (·.first) == some none
#guard (viewOf 1).map (fun v => v.first == some v.head) == some true
#guard (viewOf 3).map (·.first) == (viewOf 1).map (·.first)
#guard (viewOf 3).map (fun v => v.first == some v.head) == some false
-- a way out the auditor lists for the host: registered as a link under its id at the host, at the auditor's rate; a
-- log that leaves it out, registers it at another rate, or under the id between two other ends, is refused at its end
private def withWay (id : String) (β : Option Nat) : Auditor :=
  { auditor with hosts := [("node0", { chip := 1 <<< 25, ways := [(id, β)] })] }
#guard refusal .onsite entries (withWay "up0" (some 100000000000)) == none
#guard refusal .onsite entries (withWay "up0" (some 400000000000)) == some (3, .site .inventory)
#guard refusal .onsite entries (withWay "eth0" (some 100000000000)) == some (3, .site .inventory)
#guard refusal .onsite entries (withWay "up1" (some 100000000000)) == some (3, .site .inventory)
#guard refusal .remote [site ⟨[], locs.take 2, []⟩] (withWay "up0" (some 100000000000)) == some (1, .site .inventory)
#guard refusal .remote [site ⟨[], locs.take 2, []⟩] == none
-- a way out the auditor lists with no rate: registered as a link that states none and says no certifier splits it; a
-- log that states a rate for it, or none where the auditor lists one, is refused at its end, and a link with no rate
-- that does not say so is refused where it is registered
private def eth0 (β : Option Nat) (why : Option String := some "no certifier splits it") : Link :=
  { id := "eth0", ends := ("node0", outside), β, latency := 0, unmediated := why }
#guard refusal .remote [site ⟨[], locs.take 2, [eth0 none]⟩] (withWay "eth0" none) == none
#guard refusal .remote [site ⟨[], locs.take 2, [eth0 (some 1000)]⟩] (withWay "eth0" none) == some (1, .site .inventory)
#guard refusal .remote [site ⟨[], locs.take 2, [eth0 none]⟩] (withWay "eth0" (some 1000)) == some (1, .site .inventory)
#guard refusal .remote [site ⟨[], locs.take 2, [eth0 none none]⟩] == some (0, .site .kind)
#guard refusal .remote [site ⟨[], locs.take 1 ++ [{ id := "node0", kind := .host, parent := some "site0" }], []⟩] ==
  some (0, .site .figures)
-- an id twice, a parent nobody registered, a host under a host
#guard refusal .remote [site ⟨[sheet], locs.take 2, []⟩, site ⟨[], locs.drop 1 |>.take 1, []⟩] == some (1, .site .duplicateId)
#guard refusal .remote [site ⟨[], [{ id := "node1", kind := .host, parent := some "site9" }], []⟩] ==
  some (0, .site .unknownRef)
#guard refusal .remote [site ⟨[], locs.take 2 ++ [{ id := "node1", kind := .host, parent := some "node0" }], []⟩] ==
  some (0, .site .kind)
-- θ's weights registered twice, and a second registered compiler; another θ value is a new item
#guard refusal .onsite (entries ++ [information (items.take 1)]) == some (3, .duplicateInformation)
#guard refusal .onsite (entries ++ [information (items.drop 2)]) == some (3, .duplicateInformation)
#guard refusal .onsite (entries ++ [information [.theta { weights with value := "tables" }]]) == none
-- a configuration item is read, and refused by name wherever it stands, alone or beside other items
#guard (Item.ofJson (Item.configuration (hex '9')).toJson).toOption == some (.configuration (hex '9'))
#guard refusal .onsite (entries ++ [information [.configuration (hex '9')]]) == some (3, .configurationUnordered)
#guard refusal .onsite [information (.configuration (hex '9') :: items)] == some (0, .configurationUnordered)
#guard Refusal.configurationUnordered.name == "configuration-unordered"
-- day 0 declared twice, even with the same circuit; day 1 is a new day; the view reads each day's circuit
#guard refusal .onsite (entries ++ [declaration { day0 with program := hex '2' }]) == some (3, .duplicateDeclaration)
#guard refusal .onsite (entries ++ [declaration day0]) == some (3, .duplicateDeclaration)
#guard refusal .onsite (entries ++ [declaration { day0 with day := 1, program := hex '2' }]) == none
#guard ((check auditor .onsite (chain .onsite entries)).toOption.map fun s => (s.view.declared? 0, s.view.declared? 1)) ==
  some (some day0, none)
#guard (match Entry.ofJson (Json.mkObj [("blocks", .arr #[]), ("day", Lean.toJson (0 : Nat)),
    ("format", .str DECLARATION), ("previous", .str (hex 'a')), ("program", .str "1")]) with
  | .ok _ => false | .error _ => true)

private def bytes (j : Json) : ByteArray := ((Flock.canon j).toOption.getD "").toUTF8

private def params (c : Composite) : Json :=
  Json.mkObj [("auditor", Json.mkObj [("drift", .arr #[]), ("hosts", .arr #[Json.mkObj [("cards", .arr #[]),
      ("chip", (33554432 : Nat)), ("id", "node0"), ("shared", .arr #[]),
      ("ways", .arr #[])]]),
      ("keys", .arr #[Json.mkObj [("id", "cert0"), ("key", "k0"), ("scheme", .str lms)],
        Json.mkObj [("id", "chal0"), ("key", "k1"), ("scheme", .str lms)]]),
      ("memory", .arr #[]), ("sheets", .arr #[sheet.toJson]), ("timebases", .arr #[]),
      ("tolerance", "1/20")]),
    ("composite", .str c.name)]

private def answer (c : Composite) (log : Committed) : Answer :=
  protocol.answer (bytes (params c)) (bytes log.toJson) "{}".toUTF8

#guard (answer .onsite { composite := .onsite, log := chain .onsite entries }).verdict == .accept
#guard (answer .onsite { composite := .onsite, log := chain .onsite entries }).digest ==
  (Flock.unhex (head .onsite (chain .onsite entries))).toOption
#guard (answer .onsite { composite := .remote, log := chain .remote entries }).reason ==
  some "composite: the log is remote's, not onsite's"
#guard (answer .onsite { composite := .onsite, log := chain .onsite bare }).reason == some "entry 0: uncertified"
private def accented : Committed :=
  { composite := .onsite, log := chain .onsite [information [.theta { weights with value := "poids\u00e9" }]] }
-- a log or parameters outside ASCII without DEL is refused before any entry is read (`ascii`)
#guard (protocol.answer (bytes (params .onsite)) accented.toJson.compress.toUTF8 "{}".toUTF8).reason ==
  some "commitment: not ASCII without DEL (a byte at or above 0x7f)"
private def deleted : Committed :=
  { composite := .onsite, log := chain .onsite [information [.theta { weights with value := "poids\x7f" }]] }
#guard (protocol.answer (bytes (params .onsite)) deleted.toJson.compress.toUTF8 "{}".toUTF8).reason ==
  some "commitment: not ASCII without DEL (a byte at or above 0x7f)"
-- escaped (`Flock.canon`, `\u00e9`) or as itself in UTF-8 (`Flock.canonUtf8`), it is refused the same
private def raw (j : Json) : ByteArray := ((Flock.canonUtf8 j).toOption.getD "").toUTF8
#guard [accented, deleted].all fun l => [bytes l.toJson, raw l.toJson].all fun b =>
  (protocol.answer (bytes (params .onsite)) b "{}".toUTF8).reason ==
    some "commitment: not ASCII without DEL (a byte at or above 0x7f)"

end Example

end Core.Registration
