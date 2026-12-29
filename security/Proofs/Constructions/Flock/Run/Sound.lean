module

public import Proofs.Constructions.Flock.Run.Session
public import Proofs.Constructions.Flock.Run.Ops
public import Proofs.Constructions.Flock.Run.Knowledge
public import Proofs.Constructions.Flock.Run.Live
public import Proofs.Constructions.Flock.Table.Family
public import Proofs.Flock.Soundness.Refine.Table
public import Proofs.Flock.Soundness.Refine.Salted
public import Proofs.Flock.Soundness.Discharge.Exec.Decode
public import Proofs.Flock.Soundness.Instance

/-!
# Soundness of the code at Core's run

`session_sound` and `session_knowledge_sound_family`: the table's errors at a run of Core's rounds, at every first
message, which binds nothing because no check opens a coin against it. Both rest on `Scope`, `Hm96` leaves and two facts
about codecs, `RecordReads` and `TapesDecode`, with no assumption on the hash.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (SessionSpec Setup RunRecord StreamRec Proof MerkleScheme decodeProof PT_LOCAL)
open Rounds (Message History Protocol mapM_get)
open FlockSoundness.Discharge.Exec (capOfRoot verify_cap_hm96)

local notation "𝔽" => FlockLevel3.GF128

instance digInhabited : Inhabited Dig := ⟨H512 []⟩

open Classical in
/-- Knowledge soundness of a run by rerunning the prover, one extractor for every first message. The extractor is fixed
first; then come any prover `P`, a prover for each first message, and the first message `first`, which is no coin and
which the reruns hold fixed. It reruns `P first` exactly `reruns` times on coins of its own. `within P first bounded`
says which `ε` are `bounded`: over the uniform live coins of ONE execution and of the reruns, that execution is accepted
while the extractor returns no witness in `R` with probability at most `ε`, whatever the coins at other messages.
At one message it is `RerunKnowledgeAt`; `KnowledgeSound.family` leads from that at every message to this. -/
def RerunKnowledgeWithin {s : Setting} {Prover : Type*} {T W : Type} (run : Message → Prover → Live s → T)
    (accepted : T → Prop) (R : W → Prop) (reruns : ℕ)
    (within : (Message → Prover) → Message → (ℝ → Prop) → Prop) : Prop :=
  Security.KnowledgeSound (Statement := Message) (Prover := Message → Prover) (Seed := Message → Fin reruns → Live s)
    (fun _ wit => R wit) id (fun P (c : Message → Live s) first => run first (P first) (c first))
    (fun _ out => accepted out) (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (fun P first ev => within P first fun ε => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
      Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
          ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
            @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤ ε)

/-- `RerunKnowledgeWithin` with one error, `error P first`: the probability that one execution is accepted while the
extractor returns no witness in `R` is at most that. -/
abbrev RerunKnowledge {s : Setting} {Prover : Type*} {T W : Type} (run : Message → Prover → Live s → T)
    (accepted : T → Prop) (R : W → Prop) (reruns : ℕ) (error : (Message → Prover) → Message → ℝ) : Prop :=
  RerunKnowledgeWithin run accepted R reruns fun P first bounded => bounded (error P first)

open Classical in
/-- Knowledge soundness is soundness at a statement no witness satisfies: any prover's run is accepted with probability
at most what bounds the extractor's failure. -/
theorem RerunKnowledgeWithin.sound {s : Setting} {Prover : Type*} {T W : Type} {run : Message → Prover → Live s → T}
    {accepted : T → Prop} {R : W → Prop} {reruns : ℕ} {within : (Message → Prover) → Message → (ℝ → Prop) → Prop}
    (know : RerunKnowledgeWithin run accepted R reruns within) (hno : ¬∃ w, R w) (P : Prover) (first : Message) :
    within (fun _ => P) first fun ε => Claims.Pr (fun ω => accepted (run first P ω)) ≤ ε := by
  obtain ⟨Ex, -, bounded⟩ := know
  have none (o : Option W) : ¬∃ w, o = some w ∧ R w := fun ⟨w, _, h⟩ => hno ⟨w, h⟩
  have fst := Claims.Pr_fst (β := Fin reruns → Live s) fun ω : Live s => accepted (run first P ω)
  simpa only [Security.Sound, id, Function.update_self, none, not_false_iff, and_true, fst, forall_const]
    using bounded (fun _ => P) first

/-- An extractor at each first message gives one for them all. -/
theorem RerunKnowledge.family {s : Setting} {Prover : Type*} {T W : Type} {run : Message → Prover → Live s → T}
    {accepted : T → Prop} {R : W → Prop} {reruns : ℕ} {error : Message → Prover → ℝ}
    (know : ∀ first, RerunKnowledgeAt (run first) accepted R reruns (error first)) :
    RerunKnowledge run accepted R reruns fun P first => error first (P first) :=
  Security.KnowledgeSound.family (Pv := fun _ => Prover) (Co := fun _ => Live s) (Sd := fun _ => Fin reruns → Live s)
    (fun _ wit => R wit) run (fun _ out => accepted out) reruns (fun first P ev => Claims.Pr ev ≤ error first P) know

/-- What a setting fixes before the run: the statement `t` its setup returns, two link points of `t`'s width, `t`'s
`fast100` schedule with its levels named, the link layout, and that `t` is well formed. -/
structure Scope (s : Setting) (t : Flock.Stmt) (sch : Flock.Schedule) (m k0 : ℕ) (l₀ l₁ : Accounting.Level)
    (rest : List Accounting.Level) (ext : ℕ) : Prop where
  setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)
  points : s.schedule.points = 2
  width : s.schedule.mPts = s.spec.mPts
  mPts : s.spec.mPts = t.mPts
  schedule : Flock.fast100 t.m = some sch
  levels : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  wf : StmtWF t
  regions : RegionsWF t
  layout : (stmtOf t wf (regionsOf t)).LinkLayout PT_LOCAL s.spec.mPts

/-- The statement's Merkle leaves are `hm96-sha512/v1`, which are salted. -/
def Hm96 (t : Flock.Stmt) : Prop := t.merkle = MerkleScheme.hm96Sha512

variable {s : Setting} {t : Flock.Stmt} {sch : Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ}

theorem Scope.m_ge (sc : Scope s t sch m k0 l₀ l₁ rest ext) : 13 ≤ t.m := by
  have := exec_fast100_ge sc.schedule
  omega

/-- The table statement of the setting. -/
def Scope.statement (sc : Scope s t sch m k0 l₀ l₁ rest ext) : Model.Statement := stmtOf t sc.wf (regionsOf t)

theorem Scope.fast100 (sc : Scope s t sch m k0 l₀ l₁ rest ext) :
    Accounting.fast100 sc.statement.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ := by
  rw [← sc.levels, ← fast100_schedOf]
  exact congrArg (Option.map schedOf) sc.schedule

/-- The setting's table, whose game the code's run is compared with. -/
def Scope.table (sc : Scope s t sch m k0 l₀ l₁ rest ext) : FlockTable execArith where
  S := sc.statement
  m := m
  k0 := k0
  l₀ := l₀
  l₁ := l₁
  rest := rest
  ext := ext
  hsch := sc.fast100
  hm := sc.m_ge
  ptLocal := PT_LOCAL
  mPts := s.spec.mPts
  hlay := sc.layout

/-- One compiled repetition of the setting's table at given link points. -/
noncomputable def Scope.rep (sc : Scope s t sch m k0 l₀ l₁ rest ext) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Game (PendL 𝔽 Dig) :=
  repC execArith r.val sc.table.S sc.table.sch sc.table.hm (extraClaims sc.table.S PT_LOCAL s.spec.mPts pts)

/-- A decoded record holds a live outcome: its root, its two link points and each repetition's rounds are the
outcome's. -/
def Recorded (spec : SessionSpec) {mPts : ℕ} (sess : RunRecord) (o : LiveOut mPts) : Prop :=
  sess.rootB[0]! = o.rootB ∧ sess.points.size = 2 ∧ (∀ p ∈ sess.points.toList, p.size = mPts) ∧
    ptsOf mPts sess.points = o.pts ∧
    ∀ r : Fin 2, ∀ st : StreamRec,
      sess.streams.find? (fun x => x.name == toString spec.tables[0]! ++ toString "/rep" ++ toString r.val) = some st →
        st.rounds.toList = pick (o.rep0, o.rep1) r

/-- The code's verdict on a live outcome: `Flock.verify` accepts its proof files with a record that holds it. -/
def Verified (s : Setting) (t : Flock.Stmt) (o : LiveOut s.spec.mPts) : Prop :=
  ∃ text sess, Flock.Record.decode s.spec text = .ok sess ∧ Recorded s.spec sess o ∧
    Flock.verify s.spec #[Setup.ofCircuit t] text o.proofs = .ok ()

/-- The record reads back: a record `record s` wrote from a session's messages decodes only to a session that holds
them, the coins read through `w` and each round's digest computed by `dg`. -/
def RecordReads (dg : ByteArray → ByteArray) (s : Setting) (w : Wire s.spec.mPts) : Prop :=
  ∀ (get : ℕ → Option Message) (messages : List Message) (m : List ByteArray) (proofs : Array ByteArray)
    (text : String) (sess : RunRecord),
    (List.range s.schedule.turns.length).mapM get = some messages → bytes messages = some m →
    record s m.toArray proofs = .ok text → Flock.Record.decode s.spec text = .ok sess →
    Recorded s.spec sess (sessionOut dg s w get)

/-- A message the session holds, with its bytes as `decision` reads them, at every position but the verifier's first
message. -/
theorem get_bytes {get : ℕ → Option Rounds.Message} {n : ℕ} {messages : List Rounds.Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : bytes messages = some m) {i : ℕ}
    (hi : i < n) (h1 : i ≠ 1) : ∃ msg, get i = some msg ∧ toBytes msg = some (m.toArray.getD i .empty) := by
  obtain ⟨y, hy, hm⟩ := mapM_get arrived i (by simpa using hi)
  obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hm
  obtain ⟨b, hb, hmb⟩ := mapM_get whole i (by simpa using hlt)
  rw [List.getElem_range] at hy
  have hb : toBytes messages[i] = some b := by simpa [List.getElem_modify, Ne.symm h1] using hb
  refine ⟨_, hy, ?_⟩
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, hmb]
  exact hb

/-- The bytes of a message the session holds are the bytes `decision` reads at its position, at every position but the
verifier's first message. -/
theorem bytesOf_get {get : ℕ → Option Rounds.Message} {n : ℕ} {messages : List Rounds.Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : bytes messages = some m) {i : ℕ}
    (hi : i < n) (h1 : i ≠ 1) : m.toArray.getD i .empty = bytesOf (get i) := by
  obtain ⟨msg, hg, hb⟩ := get_bytes arrived whole hi h1
  simp [bytesOf, hg, hb]

/-- `Plain.verify` accepts only if `Flock.verify` accepts the setup's statement. -/
theorem plain_verify {text : String} {proofs : Array ByteArray} (sc : Scope s t sch m k0 l₀ l₁ rest ext)
    (h : Verity.Flock.Plain.verify s.profile s.sample text proofs = .ok ()) :
    Flock.verify s.spec #[Setup.ofCircuit t] text proofs = .ok () := by
  rw [Verity.Flock.Plain.verify_eq] at h
  exact verifyWith_ok h sc.setup

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) {prover : Rounds.Reply Ask} {first : Rounds.Message} {ω : Live s}

/-- **If Core's run of a mode is accepted**, the mode's verifier accepts a record, with the proof files of the outcome of
the prover's play of the live table at the run's coins, and what the record decodes to holds that outcome. -/
theorem accepted_record (o : Ops) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hread : RecordReads dg s w) (hacc : Accepted s (runAtWith o s first prover ω)) :
    ∃ text, o.verify s.profile s.sample text (Draws.out _ _ (draws dg prover s w first) ω).proofs = .ok () ∧
      ∀ sess, Flock.Record.decode s.spec text = .ok sess →
        Recorded s.spec sess (Draws.out _ _ (draws dg prover s w first) ω) := by
  obtain ⟨_, messages, -, arrived, -, ok, hout⟩ := acceptsWith_out dg w o hp hw hacc
  obtain ⟨m, text, whole, written, hv⟩ := decisionWith_verify o ok
  have hlen := turns_length (s := s)
  have hplace : s.schedule.place 2 0 = 5 + 2 * (rounds s).length := by
    simp [Schedule.place, rounds]
    omega
  rw [hplace, bytesOf_get arrived whole (by omega) (by omega),
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega,
    bytesOf_get arrived whole (by omega) (by omega)] at written hv
  rw [hout]
  exact ⟨text, hv, fun sess hsess => hread _ messages m _ text sess arrived whole written hsess⟩

/-- If Core's run is accepted, `Flock.verify` accepts the outcome of the prover's play of the live table at the run's
coins. -/
theorem accepts_verified (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hread : RecordReads dg s w) (hacc : accepts s prover first ω) :
    Verified s t (Draws.out _ _ (draws dg prover s w first) ω) := by
  obtain ⟨text, hv, holds⟩ := accepted_record dg w Verity.Flock.Plain.ops sc.points sc.width hread hacc
  have hv := plain_verify sc hv
  obtain ⟨sess, -, -, hsess, -⟩ := verify_one_ok hv
  exact ⟨text, sess, hsess, holds sess hsess, hv⟩

/-- The shape of one repetition's proof file. -/
def Scope.shape (sc : Scope s t sch m k0 l₀ l₁ rest ext) : Flock.Shape :=
  shapeOf (Setup.ofCircuit t) sch (2 * sc.statement.regions.length)

/-- A proof file decoded at the setting's shape, the empty proof when it does not decode. -/
def Scope.proof (sc : Scope s t sch m k0 l₀ l₁ rest ext) (file : ByteArray) : Proof :=
  match decodeProof sc.shape file with
  | .ok p => p
  | .error _ => default

/-- The openings and salts the proof files hold, each repetition's from its own file. -/
def Scope.opens (sc : Scope s t sch m k0 l₀ l₁ rest ext) (proofs : Array ByteArray) :
    Opens 𝔽 Dig × Salts (List UInt8) :=
  (opensOf (sc.proof proofs[0]!) (sc.proof proofs[1]!) sch, saltsOf (sc.proof proofs[0]!) (sc.proof proofs[1]!) sch)

/-- On a verified outcome, a repetition's run on its proof's messages and its stream's coins is also its run on the tape
decoded from the stream's rounds (`dec`, `one`) and the proof file's end (`fin`). -/
def TapesDecode (sc : Scope s t sch m k0 l₀ l₁ rest ext) (dec : ℕ → ByteArray → List Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List Game.Msg) : Prop :=
  ∀ (o : LiveOut s.spec.mPts) (r : Fin 2) (p : Proof) (st : StreamRec) (pend : PendL 𝔽 Dig),
    Verified s t o → decodeProof sc.shape o.proofs[r.val]! = .ok p → st.rounds.toList = pick (o.rep0, o.rep1) r →
    Game.Plays fOf (sc.rep o.pts r) (repMsgs (Setup.ofCircuit t) sch (2 + 2 * sc.statement.regions.length) p capDig)
      (st.rounds.toList.map (·.coins)) pend →
    Game.PlaysT (sc.rep o.pts r) (repTape dec one fin o r) pend

variable {dec : ℕ → ByteArray → List Game.Msg} {one : ℕ → Bool} {fin : Fin 2 → Array ByteArray → List Game.Msg}

/-- The decoder is right on verified outcomes of the setting's table. -/
theorem decodes (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hleaf : Hm96 t) (htape : TapesDecode sc dec one fin) :
    Decodes (tableOut H512 enc512 leaf512) (Verified s t) (·.accepted = true) sc.opens dec one fin capOfRoot sc.rep := by
  intro o hv
  obtain ⟨text, sess, hsess, ⟨hroot, hsize, hwidth, hpts, hstreams⟩, hver⟩ := id hv
  have hms : t.merkle = MerkleScheme.hm96Sha512 := hleaf
  have hext : ∀ sess', Flock.Record.decode s.spec text = .ok sess' →
      ExtraRealizes (Setup.ofCircuit t) sc.statement sess'.points
        (extraClaims sc.statement PT_LOCAL s.spec.mPts (ptsOf s.spec.mPts sess'.points)) := by
    intro sess' h'
    obtain rfl := Except.ok.inj (hsess.symm.trans h')
    have := ofCircuit_extra t sc.wf sc.regions sess.points hsize (by rw [← sc.mPts]; exact hwidth)
    rw [← sc.mPts] at this
    exact this
  obtain ⟨sess', sch', p₀, p₁, s₀, s₁, pend₀, pend₁, hsess', hf, hp₀, hp₁, hs₀, hs₁, hpl₀, hpl₁, hv₀, hv₁, hok₀, hok₁⟩ :=
    verify_refines_hm96 s.spec (Setup.ofCircuit t) sc.statement sc.m_ge rfl rfl (ofCircuit_fold t sc.wf _) hms _ text
      o.proofs hext hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hsess')
  obtain rfl := Option.some.inj (sc.schedule.symm.trans hf)
  obtain ⟨sess'', sch'', p₀', hsess'', hf'', hp₀', hcap⟩ := verify_cap_hm96 s.spec (Setup.ofCircuit t) sc.statement
    sc.m_ge rfl rfl (ofCircuit_fold t sc.wf _) hms _ text o.proofs hext hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hsess'')
  obtain rfl := Option.some.inj (sc.schedule.symm.trans hf'')
  obtain rfl := Except.ok.inj (hp₀.symm.trans hp₀')
  rw [hpts, extraClaims_length] at hp₀ hp₁ hpl₀ hpl₁
  rw [sc.levels] at hpl₀ hpl₁
  have hopn : sc.opens o.proofs = (opensOf p₀ p₁ sch, saltsOf p₀ p₁ sch) := by
    simp only [Scope.opens, Scope.proof, Scope.shape, hp₀, hp₁]
  refine ⟨(pend₀, pend₁), htape o 0 p₀ s₀ pend₀ hv hp₀ (hstreams 0 s₀ hs₀) hpl₀,
    htape o 1 p₁ s₁ pend₁ hv hp₁ (hstreams 1 s₁ hs₁) hpl₁, ?_⟩
  show (tableOut H512 enc512 leaf512 (capOfRoot o.rootB) (pend₀, pend₁) (sc.opens o.proofs)).accepted = true
  rw [hopn, ← hroot, ← hcap]
  simp [tableOut, hv₀, hv₁, hok₀, hok₁]

section AtRun

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext)
  (hleaf : Hm96 t) (htape : TapesDecode sc dec one fin) (prover : Rounds.Reply Ask) (first : Rounds.Message)

/-- The table game's strategy the code's prover gives: it sends the cap the prover's root concatenates, follows the
prover round by round, and ends with the openings the proof files hold. -/
noncomputable def Scope.strategy : Strategy (sc.table.game H512 enc512 leaf512) :=
  (simTable (tableOut H512 enc512 leaf512) (Verified s t) (·.accepted = true) sc.opens dg dec one fin capOfRoot (rounds s).length
    sc.rep (fun _ _ => allInh_repC execArith _ sc.table.S _ sc.table.hm _) (decodes sc hleaf htape)).strategy
    (FlockArgument.strategy dg prover s w first)

/-- For any prover and any first message, over the live coins, Core's run accepts a table statement no witness satisfies
with probability at most the soundness error at the strategy the prover gives. -/
theorem session_sound (hread : RecordReads dg s w) (hno : ∀ z : Witness sc.table.S.m, ¬ sc.table.S.Satisfies z) :
    Claims.Pr (accepts s prover first) ≤
      sc.table.soundError H512 enc512 leaf512 (sc.strategy dg w hleaf htape prover first) := by
  refine (Claims.Pr_mono fun ω h => accepts_verified dg w sc hread h).trans ?_
  rw [Draws.pr_out]
  exact live_sound execArith_correct H512 enc512 leaf512 sc.table (Verified s t) sc.opens dg dec one fin capOfRoot
    (rounds s).length (decodes sc hleaf htape) (FlockArgument.strategy dg prover s w first) hno

open Classical in
/-- Knowledge soundness at Core's run and one first message, from a simulation: a probability over the live coins and
the coins of `reruns` reruns of the same prover. -/
theorem session_knowledge_sound {W : Type} (R : W → Prop)
    (f : Witness sc.table.S.m → W) (hf : ∀ z, sc.table.S.Satisfies z → R (f z))
    (sim : Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    RerunKnowledgeAt (runAt s first) (Accepted s) R reruns fun prover =>
      sc.table.knowledgeError H512 enc512 leaf512 (sim.strategy prover) reruns :=
  knowledge_sound_code execArith_correct H512 enc512 leaf512 sc.table R f hf (runAt s first) (Accepted s) sim reruns hK

/-- Knowledge soundness at Core's run, one extractor for every first message. -/
theorem session_knowledge_sound_family {W : Type} (R : W → Prop)
    (f : Witness sc.table.S.m → W) (hf : ∀ z, sc.table.S.Satisfies z → R (f z))
    (sim : ∀ first, Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    RerunKnowledge (runAt s) (Accepted s) R reruns fun P first =>
      sc.table.knowledgeError H512 enc512 leaf512 ((sim first).strategy (P first)) reruns :=
  .family fun first => session_knowledge_sound sc first R f hf (sim first) reruns hK

end AtRun

end FlockArgument
