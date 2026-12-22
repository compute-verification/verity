import Proofs.Flock.Chain.RefineSession
import Proofs.Flock.Chain.RefineKnowledge
import Proofs.Flock.Chain.Code
import Proofs.Flock.Chain.Uniform
import Proofs.Flock.Soundness.Refine.Table
import Proofs.Flock.Soundness.Refine.Salted
import Proofs.Flock.Soundness.Discharge.Exec.Decode
import Proofs.Flock.Soundness.Instance

/-!
# Soundness of the code at Core's run

`live_sound` (`Code.lean`) bounds the code's verdict on the deployed live session `liveTable`, given the
decoder premise `Decodes`. This module makes it a theorem about `Flock.verify … = .ok ()` in a run of Core's
rounds (`RefineSession.lean`), for every prover `reply` and every first message of the verifier.

1. **Statement.** `Scope` holds what the setting fixes: the statement `t` it sets up, its schedule and
   levels, its link layout, and that `t` is well formed; it says nothing of the Merkle leaves. `Scope.table`
   is its `PlainTable`: the statement `stmtOf t`, by the deployed `ofCircuit_fold` and `ofCircuit_extra`.
2. **Leaves.** `Hm96 t`, a hypothesis of `decodes` alone: the statement's leaves are `hm96-sha512/v1`, so the
   game is the table's at the leaf scheme `Refine.leaf512`, with the salts the proof files hold in the openings'
   message. The deployed `verify_refines_hm96` gives each repetition's run and the salted paths' verdict, and
   `verify_cap` that the root the prover sent before any coin is the cap those paths verify against. A statement
   under unsalted leaves has no crossing here.
3. **Coins.** `accepts_out` and `Draws.pr_out`: the live coins are the play's draws, each read once through a
   bijection, so the play has the live session's distribution. The verifier's first message is no draw.
4. **Messages.** Two statements about deterministic codecs, neither about a hash:
   * `RecordReads`, a hypothesis: the record `record s` writes from a session's messages decodes to those
     messages.
   * `TapesDecode`: for an accepted session, the tape decoded from the rounds' retained bytes and the
     proof file is the run `verify_refines_hm96` gives. `tapesDecode` (`RefineDecode.lean`) proves it at the
     deployed decoder for a session spec that retains rounds (`s.spec.retainRounds = true`).

So soundness at the run rests on `Scope`, `Hm96 t`, retained rounds and `RecordReads`.

`session_sound` is the composition. `session_knowledge_sound` is `knowledge_sound_code`
(`RefineKnowledge.lean`) at Core's run, from a `Simulates`, which the simulation of `live_sound` does not
give; `session_knowledge_sound_family` is one extractor for every first message.

The verifier's first message (position 1, the coin tree's root and key) binds nothing: `Flock.verify` checks
its format and opens no coin against it, so every theorem here holds at each value of it, and the protocol
would lose no soundness by dropping it.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (SessionSpec Setup RunRecord StreamRec Proof MerkleScheme decodeProof PT_LOCAL)
open Rounds (Message History Protocol mapM_get)
open FlockSoundness.Discharge.Exec (capOfRoot capOfRoot_eq)

local notation "𝔽" => FlockLevel3.GF128

local instance : Inhabited Dig := ⟨H512 []⟩

/-! ## The setting's statement -/

/-- **What a setting fixes before the run**: the statement `t` its setup returns with its session, two link
points of `t`'s width, `t`'s `fast100` schedule with its levels named, the link layout, and that `t` is well
formed. -/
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

/-- **The statement's Merkle leaves are `hm96-sha512/v1`**: salted, the leaf scheme `Refine.leaf512`. -/
def Hm96 (t : Flock.Stmt) : Prop := t.merkle = MerkleScheme.hm96Sha512

variable {s : Setting} {t : Flock.Stmt} {sch : Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ}

theorem Scope.m_ge (sc : Scope s t sch m k0 l₀ l₁ rest ext) : 13 ≤ t.m := by
  have := exec_fast100_ge sc.schedule
  omega

/-- **The table statement of the setting.** -/
def Scope.statement (sc : Scope s t sch m k0 l₀ l₁ rest ext) : Model.Statement := stmtOf t sc.wf (regionsOf t)

theorem Scope.fast100 (sc : Scope s t sch m k0 l₀ l₁ rest ext) :
    Accounting.fast100 sc.statement.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ := by
  rw [← sc.levels, ← fast100_schedOf]
  exact congrArg (Option.map schedOf) sc.schedule

/-- **The setting's table**, whose game the code's run is compared with. -/
def Scope.table (sc : Scope s t sch m k0 l₀ l₁ rest ext) : PlainTable execArith where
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

/-! ## The code's verdict on a live outcome -/

/-- **A decoded record holds a live outcome**: its root, its two link points and each repetition's rounds are
the outcome's. -/
def Recorded (spec : SessionSpec) {mPts : ℕ} (sess : RunRecord) (o : LiveOut mPts) : Prop :=
  sess.rootB[0]! = o.rootB ∧ sess.points.size = 2 ∧ (∀ p ∈ sess.points.toList, p.size = mPts) ∧
    ptsOf mPts sess.points = o.pts ∧
    ∀ r : Fin 2, ∀ st : StreamRec,
      sess.streams.find? (fun x => x.name == toString spec.tables[0]! ++ toString "/rep" ++ toString r.val) = some st →
        st.rounds.toList = pick (o.rep0, o.rep1) r

/-- **The code's verdict on a live outcome**: `Flock.verify` accepts the outcome's proof files with a record that
holds the outcome. -/
def Verified (s : Setting) (t : Flock.Stmt) (o : LiveOut s.spec.mPts) : Prop :=
  ∃ text sess, Flock.Record.decode s.spec text = .ok sess ∧ Recorded s.spec sess o ∧
    Flock.verify s.spec #[Setup.ofCircuit t] text o.proofs = .ok ()

/-- **The record reads back.** Whatever messages a session holds, a record `record s` wrote from their bytes
decodes only to a session that holds them: the root at position 2, the link points at 3 and every round's bytes
and coins, the coins read through `w` and each round's digest computed by `dg`. It is a fact of the record's
writer and `Flock.Record.decode` (canonical JSON, hexadecimal), with no hash assumption. `accepts_verified` needs it. -/
def RecordReads (dg : ByteArray → ByteArray) (s : Setting) (w : Wire s.spec.mPts) : Prop :=
  ∀ (get : ℕ → Option Message) (messages : List Message) (m : List ByteArray) (proofs : Array ByteArray)
    (text : String) (sess : RunRecord),
    (List.range s.schedule.turns.length).mapM get = some messages → bytes messages = some m →
    record s m.toArray proofs = .ok text → Flock.Record.decode s.spec text = .ok sess →
    Recorded s.spec sess (sessionOut dg s w get)

/-! ## From Core's verdict to the code's verdict on the play -/

/-- The bytes of a message the session holds are the bytes `decision` reads at its position, at every position
but the verifier's first message. -/
theorem bytesOf_get {get : ℕ → Option Rounds.Message} {n : ℕ} {messages : List Rounds.Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : bytes messages = some m) {i : ℕ}
    (hi : i < n) (h1 : i ≠ 1) : m.toArray.getD i .empty = bytesOf (get i) := by
  obtain ⟨y, hy, hm⟩ := mapM_get arrived i (by simpa using hi)
  obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hm
  obtain ⟨b, hb, hmb⟩ := mapM_get whole i (by simpa using hlt)
  rw [List.getElem_range] at hy
  have hb : toBytes messages[i] = some b := by simpa [List.getElem_modify, Ne.symm h1] using hb
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, hmb]
  simp [bytesOf, hy, hb]

/-- `decision` accepts only if `Plain.verify` accepts the record written from the messages' bytes, with the proof
files the two frames decode to. -/
theorem decision_verify {messages : List Message} (h : (decision s messages).isOk = true) :
    ∃ m text, bytes messages = some m ∧
      record s m.toArray (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty) (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) =
        .ok text ∧
      Verity.Flock.Plain.verify s.profile s.sample text
        (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty) (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok () := by
  cases e : decision s messages with
  | error => rw [e] at h; cases h
  | ok =>
    unfold decision at e
    split at e
    case h_2 => cases e
    rename_i m parsed
    dsimp only at e
    split at e
    case isFalse => cases e
    rename_i hsz
    obtain ⟨proofs, hdecode, e⟩ := ebind_ok e
    obtain ⟨text, written, e⟩ := ebind_ok e
    have hp : proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty) (m.toArray.getD (s.schedule.place 2 0 + 1) .empty) = proofs := by
      unfold proofsOf
      rw [dite_eq_left hsz, hdecode]
    exact ⟨m, text, parsed, hp ▸ written, hp ▸ e⟩

/-- `Plain.verify` accepts only if the setup's statement is accepted by `Flock.verify`. -/
theorem plain_verify {text : String} {proofs : Array ByteArray} (sc : Scope s t sch m k0 l₀ l₁ rest ext)
    (h : Verity.Flock.Plain.verify s.profile s.sample text proofs = .ok ()) :
    Flock.verify s.spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Verity.Flock.Plain.verify at h
  dsimp only at h
  split at h
  case isFalse => cases h
  obtain ⟨⟨spec, t'⟩, ready, h⟩ := ebind_ok h
  obtain ⟨_, verified, _⟩ := ebind_ok h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj (sc.setup.symm.trans ready))
  cases ‹Unit›
  exact verified

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) {prover : Rounds.Reply Ask} {first : Rounds.Message} {ω : Live s}

/-- **An accepted run is a verified play.** If Core's run is accepted, `Flock.verify` accepts the outcome of the
prover's play of the live table at the run's coins. -/
theorem accepts_verified (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hread : RecordReads dg s w) (hacc : accepts s prover first ω) :
    Verified s t (Draws.out _ _ (draws dg prover s w first) ω) := by
  obtain ⟨h, messages, arrived, ok, hout⟩ := accepts_out dg w sc.points sc.width hacc
  obtain ⟨m, text, whole, written, verified⟩ := decision_verify ok
  have hv := plain_verify sc verified
  obtain ⟨sess, -, -, hsess, -⟩ := verify_one_ok hv
  have hlen := turns_length (s := s) sc.points sc.width
  have hplace : s.schedule.place 2 0 = 5 + 2 * (rounds s).length := by
    simp [Schedule.place, rounds]
    omega
  rw [hplace, bytesOf_get arrived whole (by omega) (by omega),
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega,
    bytesOf_get arrived whole (by omega) (by omega)] at written hv
  rw [hout]
  exact ⟨text, sess, hsess, hread _ messages m _ text sess arrived whole written hsess, hv⟩

/-! ## The decoder premise of the deployed transfer -/

theorem extraClaims_length (S : Model.Statement) (ptLocal mPts : ℕ) (pts : Fin 2 → Fin mPts → 𝔽) :
    (extraClaims S ptLocal mPts pts).length = 2 * S.regions.length := by
  simp [extraClaims, List.length_flatMap, Nat.mul_comm]

/-- The shape of one repetition's proof file. -/
def Scope.shape (sc : Scope s t sch m k0 l₀ l₁ rest ext) : Flock.Shape :=
  shapeOf (Setup.ofCircuit t) sch (2 * sc.statement.regions.length)

/-- A proof file decoded at the setting's shape, the empty proof when it does not decode. -/
def Scope.proof (sc : Scope s t sch m k0 l₀ l₁ rest ext) (file : ByteArray) : Proof :=
  match decodeProof sc.shape file with
  | .ok p => p
  | .error _ => default

/-- **The openings and salts the proof files hold**, each repetition's from its own file. -/
def Scope.opens (sc : Scope s t sch m k0 l₀ l₁ rest ext) (proofs : Array ByteArray) :
    Opens 𝔽 Dig × Salts (List UInt8) :=
  (opensOf (sc.proof proofs[0]!) (sc.proof proofs[1]!) sch, saltsOf (sc.proof proofs[0]!) (sc.proof proofs[1]!) sch)

/-- **The tapes decode.** A decoder of a round's retained bytes (`dec`, with `one` saying which rounds draw one
field element) and of a proof file's final messages (`fin`) is right on verified outcomes: when a repetition's
compiled game runs on its proof's messages and its stream's coins (the run `verify_refines_hm96` gives), it runs on
the one tape decoded from the stream's rounds and the proof file. `Flock.verify` compares each round's retained
bytes with the bytes the proof frames before that round's coins, so this is injectivity of the framing, with no
hash assumption. `decodes` needs it. -/
def TapesDecode (sc : Scope s t sch m k0 l₀ l₁ rest ext) (dec : ℕ → ByteArray → List Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List Game.Msg) : Prop :=
  ∀ (o : LiveOut s.spec.mPts) (r : Fin 2) (p : Proof) (st : StreamRec) (pend : PendL 𝔽 Dig),
    Verified s t o → decodeProof sc.shape o.proofs[r.val]! = .ok p → st.rounds.toList = pick (o.rep0, o.rep1) r →
    Game.Plays fOf (sc.rep o.pts r) (repMsgs (Setup.ofCircuit t) sch (2 + 2 * sc.statement.regions.length) p capDig)
      (st.rounds.toList.map (·.coins)) pend →
    Game.PlaysT (sc.rep o.pts r) (repTape dec one fin o r) pend

/-- **The accepted proof's cap is the one the root concatenates** (S16), for a scheme of 64-byte digests. -/
theorem verify_cap (spec : SessionSpec) (st : Setup) (S : Model.Statement) (hm : 13 ≤ S.m)
    (hmS : st.m = S.m) (hkS : st.kLog = S.kLog) (hfold : FoldRealizes st.fold S) (hd : st.merkle.digestLen = 64)
    (extra : RunRecord → List (Model.Claim 𝔽 S.m)) (record : String) (proofs : Array ByteArray)
    (hext : ∀ sess, Flock.Record.decode spec record = .ok sess → ExtraRealizes st S sess.points (extra sess))
    (h : Flock.verify spec #[st] record proofs = .ok ()) :
    ∃ (sess : RunRecord) (sch : Flock.Schedule) (p₀ : Proof),
      Flock.Record.decode spec record = .ok sess ∧ Flock.fast100 st.m = some sch ∧
      decodeProof (shapeOf st sch (extra sess).length) proofs[0]! = .ok p₀ ∧
      capDig p₀.cap = capOfRoot sess.rootB[0]! := by
  obtain ⟨sess, sch, c, hsess, hf, h0, -⟩ := verify_one_ok h
  have h15 : 15 ≤ S.m := by have := exec_fast100_ge hf; omega
  obtain ⟨hdim, hsm⟩ := fast100_dims st.m sch hf
  have hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default) := fun i hi =>
    fast100_level st.m sch hf _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  have hα1 : ∀ i < sch.levels.size, Accounting.ceilLog2 (sch.levels.getD i default).q ≠ 1 := fun i hi =>
    fast100_alpha st.m sch hf _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  obtain ⟨-, p₀, -, hp₀, hc₀, hroot, -, hw₀, -⟩ := rep_refines (D := Dig) spec st S hm h15 sch hmS hkS hfold
    (extra sess) sess (hext sess hsess) hdim hlv hα1 (hsm.trans hmS) (decode_roundsWF hsess) 0 0 _ _ h0
  rw [hd] at hw₀
  exact ⟨sess, sch, p₀, hsess, hf, hp₀, (capOfRoot_eq hw₀ (hc₀.symm.trans (bytes_eq_of_beq hroot))).symm⟩

variable {dec : ℕ → ByteArray → List Game.Msg} {one : ℕ → Bool} {fin : Fin 2 → Array ByteArray → List Game.Msg}

/-- **The decoder is right on verified outcomes**: the deployed transfer's premise (`Decodes`) at the setting's
table, from the deployed refinement of `Flock.verify` and `TapesDecode`. -/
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
  obtain ⟨sess'', sch'', p₀', hsess'', hf'', hp₀', hcap⟩ := verify_cap s.spec (Setup.ofCircuit t) sc.statement sc.m_ge
    rfl rfl (ofCircuit_fold t sc.wf _) (by rw [show (Setup.ofCircuit t).merkle = t.merkle from rfl, hms]; rfl) _ text
    o.proofs hext hver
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

/-! ## Soundness and knowledge soundness at Core's run -/

section AtRun

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext)
  (hleaf : Hm96 t) (htape : TapesDecode sc dec one fin) (prover : Rounds.Reply Ask) (first : Rounds.Message)

/-- **The table game's strategy the code's prover gives**: the deployed simulation of its play of the live
table. It sends the cap the prover's root concatenates, follows the prover round by round with the messages
decoded from each round's bytes, and ends with the openings the proof files hold. -/
noncomputable def Scope.strategy : Strategy (sc.table.game H512 enc512 leaf512) :=
  (simTable (tableOut H512 enc512 leaf512) (Verified s t) (·.accepted = true) sc.opens dg dec one fin capOfRoot (rounds s).length
    sc.rep (fun _ _ => allInh_repC execArith _ sc.table.S _ sc.table.hm _) (decodes sc hleaf htape)).strategy
    (FlockChain.strategy dg prover s w first)

/-- **Soundness at Core's run.** For every prover and every first message of the verifier, over the uniform live
coins, Core's run of the rounds is accepted on a table statement no witness satisfies with probability at most
`ε_sound(σ)`, the table's soundness error at the strategy the prover gives. Nothing is added: no bad event. -/
theorem session_sound (hread : RecordReads dg s w) (hno : ∀ z : Witness sc.table.S.m, ¬ sc.table.S.Satisfies z) :
    Claims.Pr (accepts s prover first) ≤
      sc.table.soundError H512 enc512 leaf512 (sc.strategy dg w hleaf htape prover first) := by
  refine (Claims.Pr_mono fun ω h => accepts_verified dg w sc hread h).trans ?_
  rw [Draws.pr_out]
  exact live_sound execArith_correct H512 enc512 leaf512 sc.table (Verified s t) sc.opens dg dec one fin capOfRoot
    (rounds s).length (decodes sc hleaf htape) (FlockChain.strategy dg prover s w first) hno

/-- **Soundness at Core's run for the executable's statement**: Core's run is accepted while `tb.statement l` has
no witness with probability at most `ε_sound(σ)`. -/
theorem session_sound_table (hread : RecordReads dg s w) {tb : Table} (p : Placed tb sc.table.S)
    (l : Security.Ports tb.circuit.Gate 1024) (salt : Fin l.length → Fin 1536 → Fin (2 ^ sc.table.S.m))
    (hopen : RowsOpen p l salt) (hno : ¬∃ wit, (tb.statement l).Holds Op.eval wit) :
    Claims.Pr (accepts s prover first) ≤
      sc.table.soundError H512 enc512 leaf512 (sc.strategy dg w hleaf htape prover first) :=
  session_sound dg w sc hleaf htape prover first hread fun _ hz => hno ⟨_, p.holds l salt hopen hz⟩

/-- **Core's run of one prover at given coins**, as the extractor reads it: the history, or the error. -/
def runAt (s : Setting) (first : Rounds.Message) (prover : Rounds.Reply Ask) (ω : Live s) : Except String History :=
  Protocol.interact (protocol s) (live s prover first ω)

/-- Core's run ended with the verdict one. -/
def Accepted (s : Setting) (run : Except String History) : Prop :=
  ∃ h, run = .ok h ∧ h[s.schedule.turns.length]?.join = some [true]

open Classical in
/-- **Knowledge soundness at Core's run, from a simulation.** If Core's runs are the plays of the setting's table
game (`Simulates`), then for every prover `reply`, over the uniform live coins and a uniform seed of `reruns ≥ 1`
coin vectors, Core's run is accepted while the extractor returns no witness in `R` with probability at most
`ε_know(σ, reruns)`. The extractor reruns Core's run against the same prover and the same first message, on the
seed's coins. -/
theorem session_knowledge_sound {W : Type} (R : W → Prop)
    (f : Witness sc.table.S.m → W) (hf : ∀ z, sc.table.S.Satisfies z → R (f z))
    (sim : Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Rounds.Reply Ask) (Seed := Fin reruns → Live s)
      (fun _ wit => R wit) id (fun prover ω _ => runAt s first prover ω) (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun prover _ ev => Claims.Pr ev ≤ sc.table.knowledgeError H512 enc512 leaf512 (sim.strategy prover) reruns) :=
  knowledge_sound_code execArith_correct H512 enc512 leaf512 sc.table R f hf (runAt s first) (Accepted s) sim reruns hK

open Classical in
/-- **Knowledge soundness at Core's run, as one event of the run.** For every prover `reply` and every first
message of the verifier: over one uniform draw of the live coins `ω` and of the extractor's `reruns` coin vectors,
the probability that Core's `Protocol.interact (protocol s)` ends with the verdict one at `ω` AND the extractor's
answer is not a witness of the executable's statement `tb.statement l` is at most `ε_know(σ, reruns)`. A run that
throws or leaves no verdict is in the same probability space and counts as not accepted. The prover is Core's
arbitrary prover: any `reply`, a function of every message of the interaction it has observed. The extractor is
fixed before the prover; it reruns Core's run exactly `reruns` times against the same prover and first message. -/
theorem knowledge_sound_at_run {tb : Table} (p : Placed tb sc.table.S) (l : Security.Ports tb.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ sc.table.S.m)) (hopen : RowsOpen p l salt)
    (sim : Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    ∃ extract : (Fin reruns → Live s) → Security.Extractor (Live s) (Except String History) (tb.statement l).Witness,
      (∀ seed oracle, (extract seed).reruns oracle = reruns) ∧ ∀ prover : Rounds.Reply Ask,
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            Accepted s (runAt s first prover r.1) ∧
              ¬∃ wit, (extract r.2).extract (fun ω => runAt s first prover ω) = some wit ∧
                (tb.statement l).Holds Op.eval wit) ≤
          sc.table.knowledgeError H512 enc512 leaf512 (sim.strategy prover) reruns := by
  obtain ⟨E, hE, h⟩ := session_knowledge_sound sc first (fun wit => (tb.statement l).Holds Op.eval wit)
    (p.witness l salt) (fun _ hz => p.holds l salt hopen hz) sim reruns hK
  refine ⟨E (), fun seed oracle => hE () seed oracle, fun prover => ?_⟩
  have := h prover ()
  simp only [Security.Sound] at this
  refine le_of_eq_of_le (congrArg Claims.Pr (funext fun r => propext ?_)) this
  constructor
  · rintro ⟨ha, hn⟩
    exact ⟨ha, fun ⟨w', hw, hr⟩ => hn ⟨w', hw, hr⟩⟩
  · rintro ⟨ha, hn⟩
    exact ⟨ha, fun ⟨w', hw, hr⟩ => hn ⟨w', hw, hr⟩⟩

open Classical in
/-- **Knowledge soundness at Core's run, one extractor for every first message.** The verifier's first message
is part of the statement, not a coin: it is sent before the prover's root, so the prover's strategy depends on
it and the extractor's reruns hold it fixed. The prover holds a `reply` for each first message. -/
theorem session_knowledge_sound_family {W : Type} (R : W → Prop)
    (f : Witness sc.table.S.m → W) (hf : ∀ z, sc.table.S.Satisfies z → R (f z))
    (sim : ∀ first, Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Rounds.Message) (Prover := Rounds.Message → Rounds.Reply Ask)
      (Seed := Rounds.Message → Fin reruns → Live s) (fun _ wit => R wit) id
      (fun P (c : Rounds.Message → Live s) first => runAt s first (P first) (c first))
      (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun P first ev => ∀ (c₀ : Rounds.Message → Live s) (s₀ : Rounds.Message → Fin reruns → Live s),
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
              @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
          sc.table.knowledgeError H512 enc512 leaf512 ((sim first).strategy (P first)) reruns) :=
  Security.KnowledgeSound.family (Pv := fun _ => Rounds.Reply Ask) (Co := fun _ => Live s)
    (Sd := fun _ => Fin reruns → Live s) (fun _ wit => R wit) (fun first prover ω => runAt s first prover ω)
    (fun _ run => Accepted s run) reruns
    (fun first prover ev => Claims.Pr ev ≤ sc.table.knowledgeError H512 enc512 leaf512 ((sim first).strategy prover) reruns)
    fun first => session_knowledge_sound sc first R f hf (sim first) reruns hK

end AtRun

end FlockChain
