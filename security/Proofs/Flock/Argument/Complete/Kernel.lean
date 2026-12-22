import Proofs.Flock.Argument.Complete.Decision
import Proofs.Flock.Argument.Complete.Reps
import Proofs.Flock.Argument.Headline

/-!
# What is left to prove of completeness at Core's run, piece by piece

Completeness at Core's run rests on the honest session, on the record Core's verifier writes from its messages, and on
the kernel's verdict on that record. This module names every object those read, each by a function of the setting, the
statement, the witness, the tape and the live coins, and states each step that is not proved as a `Prop` of its own.
The steps are independent: no statement here takes another as a hypothesis. `Complete/Assembly.lean` proves the
kernel's accept from them.

* **The setting** (`Built`): what a proof reads of a setting `Session.setting` built. Two more conditions are the
  setting's alone and are not proved of it: `FramesFit`, that the proof files fit the frame length it was given, and
  `Served`, that the refusals the executable runs after `Flock.verify` take its files.
* **The honest prover's objects**: the schedule (`levelsOf`), the level-0 commitment (`honestCommit`) and its root, the
  link points and extra claims, and each repetition's run from the sends before it (`honestRep`): its proof and rounds.
* **The recorded session** (`recordSess`): what `Record.decode` is to read of the record Core's verifier writes, on the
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

/-- **What the refusals after `Flock.verify` need of a setting**, beside the record's checks: they take the statement's
form (`checkOf`), the program is held and bound to the circuit, and the statement version is served. `Plain.setup` runs
none of them, so a setting can be built that `Plain.verify` refuses at every record; for such a setting the argument is
not complete. Each is a computation on the setting.

The last three ask that what a record writes be printable ASCII: the table's name, its rounds' domain and the sample. A
record is `canon`'s text, which escapes every other character, and the canonical-text check (`RecordText.check`) refuses
that escape of one from `0x7f` on, so a setting with such a name has no accepted record. -/
structure Served (s : Setting) : Prop where
  scope : _root_.Flock.ProvedScope.checkOf (parsedOf s.profile) s.profile.files.tags false s.profile.files.publicFile
    s.profile.files.count false false = .ok ()
  held : _root_.Flock.ProvedScope.programHeld s.profile.files.program = .ok ()
  bound : _root_.Flock.ProvedScope.programBound (parsedOf s.profile)
    (s.profile.files.program.map _root_.Flock.ProvedScope.programDigest) = .ok ()
  version : _root_.Flock.ProvedScope.versionWhy s.profile.files.tags = none
  table : Printable s.profile.files.tags.table
  domain : Printable s.profile.files.tags.domainPrefix
  sample : PrintableJson s.sample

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

/-! ## The session -/

section Pieces

variable (s : Setting) (t : _root_.Flock.Stmt)

/-- Unproved. Says: on a witness that satisfies the statement, at every tape and live coins, the honest session returns
its record and proof files. Deployed analogue: `FlockComplete.JsonRT.sessionRuns_of` (`Claims/Complete/Runs.lean`).
Reusable below it: `Runs.bind`, `Runs.mapM_singleton`, `Runs.forIn_array`, `commitP_ok`, `extraClaims_ok`, `repP_tot`,
and `recordJson_returns` (`Complete/Reps.lean`) for the record's `hello`. -/
def SessionReturns : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
    ∃ record proofs, (honestSession sha512 s t w ρ ω).1 = .ok (record, proofs)

/-- Unproved. Says: the honest session sends the link message and one body per round of `rounds s`. Deployed analogue:
`FlockComplete.sendCount_goal` (`Claims/Complete/Count.lean`). Reusable below it: `Replay.repP_count` at each
repetition, `PlanAgrees.plan`, `rounds_length` and `extraClaims_size`. -/
def SessionSends : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
    (honestSession sha512 s t w ρ ω).2.size = 1 + (rounds s).length

/-- Unproved. Says: the honest session's link message holds the level-0 commitment's root. Deployed analogue:
`FlockComplete.linkFirst_goal` (`Claims/Complete/Link.lean`). Reusable below it: `linkOf_linkBody`, `Replay.commitP_cap`,
`sessionP_reps_keyed`. -/
def SessionRoot : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
    (honestSession sha512 s t w ρ ω).root = some (honestRoot t w ρ)

/-- Unproved. Says: the session's two proof files are the encodings of the repetitions' proofs at the shape the verifier
decodes with, and the statement's extra claims evaluate at the link points. Deployed analogue: the session walk of
`FlockComplete.Run.walk` (`Claims/Complete/Walk.lean`). Reusable below it: `sessionP_reps_keyed`, which has both at a
returning session. -/
def SessionFiles : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s),
    (_root_.Flock.Setup.ofCircuit t).extra (linkPoints s ω) = .ok (honestExtras s t ω) ∧
      ∀ r < 2, (honestSession sha512 s t w ρ ω).files[r]! =
        FlockVBridge.Family.encodeProof (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
          (honestExtras s t ω).size) (honestProof s t w ρ ω r)

/-! ## The record -/

/-- Unproved. Says: at every first message of its turn's length, Core's record of the honest run is written, and
`Record.decode` reads it as `honestSess`, the session its messages' bytes hold. Deployed analogue:
`FlockComplete.JsonRT.decode_recordObj` (`Claims/Complete/Json/Decode.lean`) at no coin tree, with `checkHello_ok` and
`checkRecord_ok` (`Claims/Complete/Zk/Json/Record.lean`) for the masked record's. Reusable below it: `record_eq`,
`good_recordL` and the `…L_distinct` lemmas, `parse_canon`, `f128s_elementsJ` (`Run/Record.lean`), `f128OfBytes_reverse`
(`Complete/Outer.lean`), `honestBytes_getD`. -/
def RecordDecodes : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ ω : Live s,
    (honestRecord s t w ρ ω first >>= _root_.Flock.Record.decode s.spec) = .ok (honestSess s t w ρ ω first)

/-- Unproved. Says: the session read of the honest record passes `Flock.verify`'s own checks, before any repetition: the
public words are none, and the proof digests are the two repetitions' files', in their streams' names. Deployed
analogue: `FlockComplete.JsonRT.publics_goal`, `proofList_goal`, `proofDigests_goal` (`Claims/Complete/Json/Goals.lean`).
Reusable below it: `JsonRT.repStreams_one`. -/
def SessChecks : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ ω : Live s,
    let sess := honestSess s t w ρ ω first
    let files := (honestSession sha512 s t w ρ ω).files
    (∀ q ∈ ((#[_root_.Flock.Setup.ofCircuit t]).zip sess.publics).toList, q.1.publics q.2 = .ok ()) ∧
      (files.size != s.spec.repStreams.size) = false ∧
      (sess.proofSha.size != s.spec.repStreams.size ||
        !s.spec.repStreams.all fun a => sess.proofSha.any fun x => x.1 == a.2.2) = false ∧
      ∀ q ∈ (s.spec.repStreams.zip files).toList,
        ((sess.proofSha.find? (·.1 == q.1.2.2)).map (·.2) !=
          some (_root_.Flock.hexOf (FlockComplete.dgOf s.spec _root_.Flock.Sha512.hash q.2))) = false

/-- Unproved. Says: the messages' bytes hold each repetition's rounds as the prover's transcript keeps them: read as a
record's reader reads a round (`roundRec`: its coin count, its bytes, their digest and its coins), the two are one
array. Deployed analogue: `FlockComplete.Run.walk` (`Claims/Complete/Walk.lean`). Reusable below it: `JsonRT.repP_rec` (a
repetition's rounds are its sends), `honestBytes_getD`; new is that round `k` draws the plan's `k`-th count: `Zc.tEnd`,
`Lc.tEnd`, `Rs.tEnd` and `Lg.out` against `PlanAgrees`. -/
def RoundsRecorded : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ (ω : Live s), ∀ r < 2,
    (recordRounds s (honestBytes sha512 s t w ρ first ω) r).map
        (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) =
      (honestRounds s t w ρ ω r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash)

/-! ## One repetition -/

/-- Unproved. Says: a repetition's encoded proof decodes to it at the verifier's shape. Deployed analogue:
`FlockComplete.JsonRT.repDecodes_goal` (`Claims/Complete/Shaped.lean`). Reusable below it:
`FlockVBridge.Family.decodeProof_encodeProof`, and the walk that shapes a returning repetition's proof
(`Claims/Complete/Shaped/Walk.lean`). -/
def RepDecodes : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
    let shape := FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestExtras s t ω).size
    _root_.Flock.decodeProof shape (FlockVBridge.Family.encodeProof shape (honestProof s t w ρ ω r)) =
      .ok (honestProof s t w ρ ω r)

/-- Unproved. Says: a repetition's proof names the pinned PCS parameters. Deployed analogue:
`FlockComplete.JsonRT.repParams_goal` (`Claims/Complete/Files.lean`). Reusable below it: `Ret.go` on `repP`. -/
def RepParams : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
    ((honestProof s t w ρ ω r).params != _root_.Flock.pcsParams (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)) =
      false

/-- Unproved. Says: where no zerocheck outer coin is one, the zerocheck replays on a repetition's rounds. Deployed
analogue: `FlockComplete.Replay.zerocheck_goal'` (`Claims/Complete/Replay/Trace.lean`). Reusable below it:
`Replay.repP_zerocheck`, `Replay.zerocheck_replay`, `Replay.repP_prefix`, `Replay.traceOf_z`; the trace's R1CS from
`Traced`, and `¬ outerOne` at the send after the repetition's first, through `Replay.repP_count`. -/
def RepZerocheck : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
    (_root_.Flock.bindAndZerocheckWith _root_.Flock.With.std t.m (_root_.Flock.Setup.ofCircuit t).digest
      (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck).run (repStart s t w ρ ω r) =
        .ok (repZc s t w ρ ω r)

/-- Unproved. Says: where no zerocheck outer coin is one, the lincheck replays from where the zerocheck stopped.
Deployed analogue: `FlockComplete.Replay.lincheck_relation` (`Claims/Complete/Replay/LincheckAlgebra.lean`). Reusable
below it: `Replay.repP_fold`, `Replay.repP_lincheck`, `Replay.Lc.lincheckWith_of`, `Replay.Lc.lcAlgebra_of`. -/
def RepLincheck : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
    (_root_.Flock.lincheckWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).fold (repZc s t w ρ ω r).1
      (honestProof s t w ρ ω r).lincheck).run (repZc s t w ρ ω r).2 = .ok (repLc s t w ρ ω r)

/-- Unproved. Says: where no zerocheck outer coin is one, the ring switch replays on the zerocheck's, the lincheck's and
the extra claims. Deployed analogue: `FlockComplete.Replay.ringSwitch_relation`
(`Claims/Complete/Replay/RingSwitchAlgebra.lean`). Reusable below it: `Replay.repP_ringSwitch`,
`Replay.Rs.ringSwitchWith_of`, `Replay.claims_switch`. -/
def RepRingSwitch : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
    (_root_.Flock.ringSwitchWith _root_.Flock.With.std t.m (repClaims s t w ρ ω r)
      (honestProof s t w ρ ω r).ringSwitches).run (repLc s t w ρ ω r).2 = .ok (repSw s t w ρ ω r)

/-- Unproved. Says: where no zerocheck outer coin is one, Ligerito replays on the batched claim, its Merkle openings
against the committed rows. Deployed analogue: `FlockComplete.Replay.ligerito_walkP`
(`Claims/Complete/Replay/LigeritoHonestRun.lean`). Reusable below it: `Replay.Lg.ligeritoWith_of`, `Replay.repP_ligerito`,
`Replay.repP_opens`, `Replay.repP_lig`, `Replay.Lg.merkleOk_of_opens`, `Replay.Lg.honest`, `Replay.opsWith_widths`. -/
def RepLigerito : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
    (_root_.Flock.ligeritoWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)
      (repSw s t w ρ ω r).1.1 (honestProof s t w ρ ω r).cap (honestProof s t w ρ ω r).ligerito
      (_root_.Flock.basis (repSw s t w ρ ω r).1.2)).run (repSw s t w ρ ω r).2 = .ok (repLg s t w ρ ω r)

/-- Unproved. Says: where no zerocheck outer coin is one, a repetition's check consumes every round. Deployed analogue:
`FlockComplete.Replay.consumed_walkP` (`Claims/Complete/Replay/LigeritoHonestRun.lean`). Reusable below it:
`Replay.repP_ligerito`, `Replay.Lg.done_out`. -/
def RepConsumed : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
    ((repLg s t w ρ ω r).2.k != (honestRounds s t w ρ ω r).size) = false

/-- Unproved. Says: a repetition's proof carries the committed root as its cap. Deployed analogue:
`FlockComplete.JsonRT.capCommitted_goal` (`Claims/Complete/Files.lean`). Reusable below it: `Replay.repP_zerocheck`, whose
second half is this at a returning repetition. -/
def RepCap : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
    flat (honestProof s t w ρ ω r).cap = honestRoot t w ρ

/-! ## After the kernel -/

/-- Unproved. Says: Core's record of the honest run is in its canonical text. Deployed analogue:
`FlockComplete.JsonRT.canonical_goal` (`Claims/Complete/Json/Goals.lean`). Reusable below it: `record_eq`, `good_recordL`
(`Run/Record.lean`), `check_printJ`, `RecordText.check_of`; new is that `canon`'s text is the printer's on a
value of printable ASCII (`PrintableJson`), which `Served` asks of the names and the sample a record writes. -/
def RecordCanonical : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ (ω : Live s)
    (text : String), honestRecord s t w ρ ω first = .ok text → _root_.Flock.RecordText.check text = .ok ()

/-- **The record's sample compares equal to the setting's.** Unproved. Says: on the honest record, `Plain.verify`'s
`Plain.sameSample (Witness.recordDraw record) (some (norm sample))` returns true. Deployed analogue: none. Reusable
below it: `Plain.sameSample_iff`, `record_eq` (`Run/Record.lean`), `Claims.Json.parse_canon`. -/
def SampleReads : Prop :=
  ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (first : Message) (ω : Live s) (text : String),
    honestRecord s t w ρ ω first = .ok text →
      Plain.sameSample (_root_.Flock.Witness.recordDraw text) (some (_root_.Flock.norm s.sample)) = true

end Pieces

end FlockArgument
