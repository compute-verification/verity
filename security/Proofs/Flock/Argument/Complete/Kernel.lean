import Proofs.Flock.Argument.Complete.Decision
import Proofs.Flock.Argument.Complete.Reps
import Proofs.Flock.Argument.Headline

/-!
# The objects completeness at Core's run is about

Completeness at Core's run rests on the honest session, on the record Core's verifier writes from its messages, and on
the kernel's verdict on that record. This module names every object those read, each by a function of the setting, the
statement, the witness, the tape and the live coins. `Complete/Assembly.lean` proves the kernel's accept.

* **The setting** (`Built`): what a proof reads of a setting `Session.setting` built. Two more conditions are the
  setting's alone and are not proved of it: `FramesFit`, that the proof files fit the frame length it was given, and
  `Served`, that the refusals the executable runs after `Flock.verify` take its files.
* **The honest prover's objects**: the schedule (`levelsOf`), the level-0 commitment (`honestCommit`) and its root, the
  link points and extra claims, and each repetition's run from the sends before it (`honestRep`): its proof and rounds.
* **The recorded session** (`recordSess`): what `Record.decode` reads of the record Core's verifier writes, on the
  bytes of the messages alone.
* **The replay** (`repStart`, `repZc`, `repLc`, `repSw`, `repLg`): each step of a repetition's check on the prover's own
  rounds, from the transcript the step before it left.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockDeploy (sha512 linkBody)
open FlockComplete (Tape Trace val flat packed coinOf)
open _root_.Flock (F128 Proof Transcript Claim ZcOut LcOut Switched RunRecord V)
open Rounds (Message)

/-! ## The setting -/

/-- **What a completeness proof reads of a setting**: the plain circuit profile's tag class and one table, the setup's
accept, a schedule for the statement's size, the verifier's `Hello` parsed, the plan the executable's round schedule
gives and its agreement with the game's coins (`PlanAgrees`), and a printable sample. -/
structure Built (s : Setting) (t : _root_.Flock.Stmt) : Prop where
  tags : PlainTags s.profile.files.tags
  count : s.profile.files.count ≤ 1
  setup : Plain.setup s.profile s.sample = .ok (s.spec, t)
  sch : (_root_.Flock.fast100 t.m).isSome = true
  hello : _root_.Flock.JsonParse.parse s.spec.hello = .ok s.hello
  plan : ∃ rounds, _root_.Flock.RecVStar.repRounds t.m t.c.kLog (2 + s.spec.points * t.regions.size) = some rounds ∧
    s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList
  agrees : PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size)
  good : Claims.Json.Good s.sample

/-- **What a completeness proof reads of a setting's statement, in either mode**: at the tags `tg` the mode sets up
with, of the plain circuit profile's class and naming the profile's table, the statement `t` is `Stmt.setupHidden`'s on
the profile's files and the rebuilt sample, the session is the statement's, the verifier's `Hello` parsed and the
sample is printable. The plain mode's are the profile's tags (`Built.stated`), the masked one's `Masked.tags`. -/
structure Stated (tg : _root_.Flock.Tags) (s : Setting) (t : _root_.Flock.Stmt) : Prop where
  tags : PlainTags tg
  name : tg.table = s.profile.files.tags.table
  hidden : _root_.Flock.Stmt.setupHidden tg s.profile.files.circuitFile s.profile.files.publicFile
    (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) s.profile.files.tables
    (some (_root_.Flock.norm s.sample)) s.profile.files.partition s.profile.files.program = .ok t
  spec_eq : s.spec = t.spec
  hello : _root_.Flock.JsonParse.parse s.spec.hello = .ok s.hello
  good : Claims.Json.Good s.sample

/-- **The witness satisfies the table's statement**: the hidden values, read as the table's witness, satisfy
the model statement of `t`, the one soundness at Core's run is about (`Scope.statement`). -/
def Traced (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : Prop :=
  ∃ wf : StmtWF t, (stmtOf t wf (regionsOf t)).Satisfies (_root_.Flock.Readable.zOf 1 w 0 t.m)

/-- **The honest proof files fit the setting's frames**: a condition on `s.schedule.bound`, the frame length the caller
gives `Session.setting`, which checks it against nothing. A frame holds a tag byte, the table's name, the repetition,
three four-byte words and the file, in `bound` bytes; the default bound is `5 · 2^17 = 655,360`. -/
def FramesFit (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
    ((honestSession sha512 s t w ρ ω).frame s r).isSome = true

/-- The setting's circuit, as the refusals after `Flock.verify` parse it. -/
def parsedOf (p : Plain.Profile) : V _root_.Flock.Circuit :=
  _root_.Flock.ProvedScope.circuitOf p.files.tags p.files.circuitFile p.files.tables

/-- Every character of a string is printable ASCII. -/
def Printable (x : String) : Prop := ∀ c ∈ x.toList, 0x20 ≤ c.toNat ∧ c.toNat < 0x7f

/-- **A JSON value of printable ASCII**: a printable value (`Claims.Json.Good`) whose strings and keys are `Printable`. -/
inductive PrintableJson : Lean.Json → Prop
  | null : PrintableJson .null
  | bool (b : Bool) : PrintableJson (.bool b)
  | num (m : Int) : PrintableJson (.num ⟨m, 0⟩)
  | str {x : String} (h : Printable x) : PrintableJson (.str x)
  | arr {a : Array Lean.Json} (h : ∀ x ∈ a, PrintableJson x) : PrintableJson (.arr a)
  | obj {m : Std.TreeMap.Raw String Lean.Json} (hm : m.WF) (hk : ∀ k v, m.get? k = some v → Printable k)
      (h : ∀ k v, m.get? k = some v → PrintableJson v) : PrintableJson (.obj m)

instance (x : String) : Decidable (Printable x) :=
  decidable_of_iff ((x.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true) (by simp [Printable])

/-- **What `Plain.verify` checks of a setting that `Plain.setup` does not.** A setting can be built that `Plain.verify`
refuses at every record, because `Plain.setup` does not run these. Files are in `verity/protocols/proof/flock/verifier/`.

The last three ask for printable ASCII in what a record writes of the setting. A record is `canon`'s text, which escapes
every character from `0x7f` on, and the canonical-text check (`RecordText.check`, `Flock/RecordText.lean:66`) compares it
with a printer that escapes only the quote, the backslash and what is below `0x20`, so it refuses such a record. -/
structure Served (s : Setting) : Prop where
  /-- The statement's form is one a claim covers: `ProvedScope.checkOf`, `Flock/ProvedScope.lean:395`. -/
  scope : _root_.Flock.ProvedScope.checkOf (parsedOf s.profile) s.profile.files.tags false s.profile.files.publicFile
    s.profile.files.count false false = .ok ()
  /-- The verifier holds a program: `ProvedScope.programHeld`, `Flock/ProvedScope.lean:581`. -/
  held : _root_.Flock.ProvedScope.programHeld s.profile.files.program = .ok ()
  /-- The program is the one the circuit file names: `ProvedScope.programBound`, `Flock/ProvedScope.lean:623`. -/
  bound : _root_.Flock.ProvedScope.programBound (parsedOf s.profile)
    (s.profile.files.program.map _root_.Flock.ProvedScope.programDigest) = .ok ()
  /-- The statement's version is served: `ProvedScope.versionWhy`, `Flock/ProvedScope.lean:739`. -/
  version : _root_.Flock.ProvedScope.versionWhy s.profile.files.tags = none
  /-- The table's name is printable ASCII. Confirmed by running: a record with another is refused. -/
  table : Printable s.profile.files.tags.table
  /-- The rounds' domain prefix is printable ASCII; `RecordText.check` refuses a record with another. -/
  domain : Printable s.profile.files.tags.domainPrefix
  /-- The sample is a JSON value of printable ASCII. A subset sample is (`printable_subset`); a stratified sample, which
  `ProvedScope.samplingDesignWhy` also takes, writes its templates' names. -/
  sample : PrintableJson s.sample

/-- **What a record writes of a setting is printable ASCII**, at the tags `tags` a mode sets up with: the table's name,
the rounds' domain prefix and the sample (`Served`'s last three fields). -/
structure Written (tags : _root_.Flock.Tags) (s : Setting) : Prop where
  table : Printable s.profile.files.tags.table
  domain : Printable tags.domainPrefix
  sample : PrintableJson s.sample

theorem Served.written {s : Setting} (V : Served s) : Written s.profile.files.tags s := ⟨V.table, V.domain, V.sample⟩

/-- The refusals `Plain.verify` runs after `Flock.verify`, on a record. -/
def afterOf (p : Plain.Profile) (sample : Lean.Json) (t : _root_.Flock.Stmt) (record : String) : V Unit :=
  let i := p.files
  let parsed := parsedOf p
  let ks := if i.tags.hiddenOutputs then parsed else _root_.Flock.HmOut.parse i.tags i.circuitFile i.tables
  _root_.Flock.Refusals.after (_root_.Flock.ProvedScope.checkOf parsed i.tags false i.publicFile i.count false false)
    false false i.tags i.tags #[(_root_.Flock.Setup.ofCircuit t).m] (some (_root_.Flock.norm sample)) (pure ())
    i.program parsed ks
    (i.program.map _root_.Flock.ProvedScope.programDigest) record (pure ()) false i.publicFile i.count
    (some (.tree (_root_.Flock.Zk.coinSpec #[i.tags.table])))

/-! ## The honest prover's objects -/

/-- The statement's `fast100` schedule. -/
def levelsOf (t : _root_.Flock.Stmt) : _root_.Flock.Schedule := (_root_.Flock.fast100 t.m).getD default

section Objects

variable (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s)

/-- The table's trace on the witness. -/
def honestTrace : Trace := (FlockComplete.tracesOf #[t] w)[0]!

/-- The table's level-0 commitment. -/
def honestCommit : FlockComplete.Commit :=
  val (FlockComplete.commitP _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle
    ((levelsOf t).levels.getD 0 default) (packed (honestTrace t w) t.m) (ρ.2.salt 0 0 0))

/-- The committed root. -/
def honestRoot : ByteArray := flat (honestCommit t w ρ).cap

/-- The link points the live coins give. -/
def linkPoints : Array (Array F128) := FlockComplete.JsonRT.ptsOf s.spec (coinOf (liveAnswers s ω 0))

/-- The table's extra claims at the link points. -/
def honestExtras : Array Claim := val ((_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω))

/-- Repetition `r`'s run from the sends `l`. -/
def runRep (r : ℕ) (l : Array Hash.Msg) : Except String (Proof × Transcript) × Array Hash.Msg :=
  ((FlockComplete.repP (FlockComplete.asksS (liveAnswers s ω)) (_root_.Flock.Hashes.ofSha512 _root_.Flock.Sha512.hash)
    (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestTrace t w) (packed (honestTrace t w) t.m) (honestCommit t w ρ)
    (honestExtras s t ω) (ρ.2.salt 0 r) (ρ.2.nonce 0 r)).run
    (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8)).go l

/-- **The sends before repetition `r`**: the link message, then the earlier repetitions'. -/
def sendsBefore : ℕ → Array Hash.Msg
  | 0 => #[linkBody [honestRoot t w ρ] [ByteArray.empty]]
  | r + 1 => (runRep s t w ρ ω r (sendsBefore r)).2

/-- Repetition `r`'s run in the honest session. -/
def honestRep (r : ℕ) : Except String (Proof × Transcript) × Array Hash.Msg :=
  runRep s t w ρ ω r (sendsBefore s t w ρ ω r)

/-- Repetition `r`'s proof. -/
def honestProof (r : ℕ) : Proof := (val (honestRep s t w ρ ω r).1).1

/-- Repetition `r`'s rounds: each round's coins and framed bytes, as the prover's transcript keeps them. -/
def honestRounds (r : ℕ) : Array _root_.Flock.Round := (val (honestRep s t w ρ ω r).1).2.rounds

/-! ## The recorded session -/

/-- **Repetition `r`'s rounds as the messages' bytes hold them**: round `k`'s message, and as many elements of the
coins after it as the plan says. -/
def recordRounds (m : Array ByteArray) (r : ℕ) : Array _root_.Flock.Round :=
  s.schedule.plan.toArray.mapIdx fun k n =>
    ⟨n, ByteArray.empty, (Array.range n).map (coinOf (Claims.toMsg (m.getD (s.schedule.place r k + 1) .empty))),
      some (m.getD (s.schedule.place r k) .empty)⟩

/-- **The session `Record.decode` is to read of the record `record s m files`**: the root at position 2, the link points
at position 3, each repetition's rounds with the digests of their bytes, and the digests of the files. -/
def recordSess (m : Array ByteArray) (files : Array ByteArray) : RunRecord :=
  FlockComplete.JsonRT.sessOf s.spec _root_.Flock.Sha512.hash #[m.getD 2 .empty]
    (FlockComplete.JsonRT.ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1]
    files

/-- The session decoded from the honest run's record. -/
def honestSess (first : Message) : RunRecord :=
  recordSess s (honestBytes sha512 s t w ρ first ω) (honestSession sha512 s t w ρ ω).files

/-- The record written from the honest run's bytes and the session's two proof files. -/
def honestRecord (first : Message) : V String :=
  record s (honestBytes sha512 s t w ρ first ω) (honestSession sha512 s t w ρ ω).files

/-! ## The replay of a repetition

Each step's value where it returns, `default` where it refuses; the statements below say it returns. -/

/-- The transcript repetition `r`'s check starts from: the prover's rounds as a record's reader holds them. -/
def repStart (r : ℕ) : Transcript :=
  _root_.Flock.Transcript.init
    ((honestRounds s t w ρ ω r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash))
    (s.spec.domain s.spec.tables[0]! r).toUTF8

/-- The zerocheck's replay. -/
def repZc (r : ℕ) : ZcOut × Transcript :=
  val ((_root_.Flock.bindAndZerocheckWith _root_.Flock.With.std t.m (_root_.Flock.Setup.ofCircuit t).digest
    (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck).run (repStart s t w ρ ω r))

/-- The lincheck's replay. -/
def repLc (r : ℕ) : LcOut × Transcript :=
  val ((_root_.Flock.lincheckWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).fold (repZc s t w ρ ω r).1
    (honestProof s t w ρ ω r).lincheck).run (repZc s t w ρ ω r).2)

/-- The claims the ring switch batches. -/
def repClaims (r : ℕ) : Array Claim :=
  _root_.Flock.abcClaims t.m t.c.kLog (repZc s t w ρ ω r).1 (repLc s t w ρ ω r).1 ++ honestExtras s t ω

/-- The ring switch's replay: the batched value, the switched claims and the transcript. -/
def repSw (r : ℕ) : (F128 × Array Switched) × Transcript :=
  val ((_root_.Flock.ringSwitchWith _root_.Flock.With.std t.m (repClaims s t w ρ ω r)
    (honestProof s t w ρ ω r).ringSwitches).run (repLc s t w ρ ω r).2)

/-- Ligerito's replay. -/
def repLg (r : ℕ) : Unit × Transcript :=
  val ((_root_.Flock.ligeritoWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)
    (repSw s t w ρ ω r).1.1 (honestProof s t w ρ ω r).cap (honestProof s t w ρ ω r).ligerito
    (_root_.Flock.basis (repSw s t w ρ ω r).1.2)).run (repSw s t w ρ ω r).2)

end Objects

end FlockArgument
