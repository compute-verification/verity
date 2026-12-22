import Proofs.Flock.Argument.Complete.Decision
import Proofs.Flock.Argument.Complete.Run
import Proofs.Flock.Argument.Headline

/-!
# Completeness of the plain argument at Core's run, from what is left to prove

`complete_of_setting`: for a setting `Session.setting` builds, Core's run against the honest replies is accepted
on every witness that satisfies the table's statement (`Traced`), at every first message of its turn's length,
except with probability `2 (m - 13) / 2^128` over the live coins: the probability that a zerocheck outer coin is
one (`pr_outerOne_le`). It rests on the coin bound, on the run read as one session (`accepts_honest_verify`), and
on four named statements about the honest session, each **unproved** and taken as a hypothesis:

* `SessionRuns`: the honest session returns, sends one body per round, and its proof files fit their frames.
* `SampleReads`: `Plain.verify`'s comparison of the record's sample with the setting's returns true. The
  comparison is `Plain.sameSample`, the equality of the two samples' canonical texts (`Plain.sameSample_iff`).
* `KernelAccepts`: `Flock.verify` accepts the record and the proof files, where no outer coin is one.
* `AfterAccepts`: the refusals `Plain.verify` runs after `Flock.verify` pass on that record.

`verify_of` is `Plain.verify`'s accept from its four steps.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockDeploy (sha512)
open Rounds (Message)

/-- **The witness satisfies the table's statement**: the hidden values, read as the table's witness, satisfy
the model statement of `t`, the one soundness at Core's run is about (`Scope.statement`). -/
def Traced (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : Prop :=
  ∃ wf : StmtWF t, (stmtOf t wf (regionsOf t)).Satisfies (_root_.Flock.Readable.zOf 1 w 0 t.m)

/-- The refusals `Plain.verify` runs after `Flock.verify`, on a record. -/
def afterOf (p : Plain.Profile) (sample : Lean.Json) (t : _root_.Flock.Stmt) (record : String) :
    _root_.Flock.V Unit :=
  let i := p.files
  let parsed := _root_.Flock.ProvedScope.circuitOf i.tags i.circuitFile i.tables
  let ks := if i.tags.hiddenOutputs then parsed else _root_.Flock.HmOut.parse i.tags i.circuitFile i.tables
  _root_.Flock.Refusals.after (_root_.Flock.ProvedScope.checkOf parsed i.tags false i.publicFile i.count false false)
    false false i.tags i.tags #[(_root_.Flock.Setup.ofCircuit t).m] (some (_root_.Flock.norm sample)) (pure ())
    i.program parsed ks
    (i.program.map _root_.Flock.ProvedScope.programDigest) record (pure ()) false i.publicFile i.count
    (some (.tree (_root_.Flock.Zk.coinSpec #[i.tags.table])))

/-- **`Plain.verify` accepts when its four steps do**: the sample comparison, the setup, `Flock.verify` and the
refusals after it. -/
theorem verify_of {p : Plain.Profile} {sample : Lean.Json} {record : String} {proofs : Array ByteArray}
    {spec : _root_.Flock.SessionSpec} {t : _root_.Flock.Stmt}
    (hD : Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) = true)
    (hs : Plain.setup p sample = .ok (spec, t))
    (hK : _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] record proofs = .ok ())
    (hR : afterOf p sample t record = .ok ()) :
    Plain.verify p sample record proofs = .ok () := by
  unfold Plain.verify
  simp only [hs, bind, Except.bind, pure, Except.pure]
  rw [ite_eq_left hD, hK]
  exact hR

/-- The record written from the honest run's bytes and the session's two proof files. -/
def honestRecord (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape)
    (first : Message) (ω : Live s) : _root_.Flock.V String :=
  record s (honestBytes sha512 s t w ρ first ω) (honestSession sha512 s t w ρ ω).files

/-- **The honest session runs** (unproved): on a witness that satisfies the statement, at every tape and live
coins, the session returns its record and proof files, sends the link message and one body per round of the
schedule, its link message holds a root, and each proof file fits its frame of `s.schedule.bound` bytes. -/
def SessionRuns (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × FlockComplete.Tape) (ω : Live s), Ran s (honestSession sha512 s t w ρ ω)

/-- **The record's sample compares equal to the setting's** (unproved): on the honest record, `Plain.verify`'s
`Plain.sameSample (Witness.recordDraw record) (some (norm sample))` returns true. -/
def SampleReads (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (first : Message) (ω : Live s) (text : String),
    honestRecord s t w ρ first ω = .ok text →
      Plain.sameSample (_root_.Flock.Witness.recordDraw text) (some (_root_.Flock.norm s.sample)) = true

/-- **`Flock.verify` accepts the honest record and proof files** (unproved): on a witness that satisfies the
statement, at every tape, every first message of its turn's length and every live coins at which no zerocheck
outer coin is one, the record is written and `Flock.verify` accepts it with the session's two proof files. -/
def KernelAccepts (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × FlockComplete.Tape) (first : Message), first.length = 8 * 320 - 1 →
    ∀ ω : Live s, ¬ outerOne s t ω →
      (honestRecord s t w ρ first ω >>= fun text =>
        _root_.Flock.verify s.spec #[_root_.Flock.Setup.ofCircuit t] text
          (honestSession sha512 s t w ρ ω).files) = .ok ()

/-- **The refusals after `Flock.verify` pass on the honest record** (unproved). -/
def AfterAccepts (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × FlockComplete.Tape) (first : Message), first.length = 8 * 320 - 1 →
    ∀ (ω : Live s) (text : String), honestRecord s t w ρ first ω = .ok text →
      afterOf s.profile s.sample t text = .ok ()

/-- **Completeness of the plain argument at Core's run**, from the four statements left to prove. Hypotheses:
`Session.setting` built the setting `s` (`h`), whose profile's tags are the plain circuit profile's class (`hT`)
with one table (`hc`). Then, for the statement `t` the setup returned: if the honest session runs
(`SessionRuns`), the record's sample compares equal (`SampleReads`), `Flock.verify` accepts where no outer coin is
one (`KernelAccepts`) and the later refusals pass (`AfterAccepts`), then at every first message of its turn's
length, on every witness that satisfies the statement and every tape, Core's run against the honest replies is
accepted with probability at least `1 - 2 (m - 13) / 2^128` over the live coins. A first message of another
length is not delivered and no run at it is accepted (`RunComplete.one_le_of_refused`). -/
theorem complete_of_setting {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (SessionRuns s t → SampleReads s t → KernelAccepts s t → AfterAccepts s t →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨t, sch, hs, -, hp, hw⟩ := setting_schedule h
  have hp2 : s.schedule.points = 2 := hp.trans (plain_linkLayout hT.hidden hT.hm96 hc hs).2.1
  refine ⟨t, hs, fun hS hD hK hR first hfirst => ?_⟩
  refine RunComplete.of_refused (outerOne s t) (pr_outerOne_le s t) fun z hz x ω hω => ?_
  refine (accepts_honest_verify hp2 hw hfirst (hS z hz x ω)).2 ?_
  have hk := hK z hz x first hfirst ω hω
  unfold honestRecord at hk
  cases hrec : record s (honestBytes sha512 s t z x first ω) (honestSession sha512 s t z x ω).files with
  | error e => rw [hrec] at hk; cases hk
  | ok text =>
    rw [hrec] at hk
    exact ⟨text, rfl, verify_of (hD z x first ω text hrec) hs hk (hR z hz x first hfirst ω text hrec)⟩

end FlockArgument
