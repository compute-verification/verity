import Proofs.Flock.Chain.RefineSession
import Proofs.Flock.Chain.Code
import Proofs.Flock.Chain.RefineKnowledge
import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Flock.Soundness.Refine.Table
import Proofs.Flock.Soundness.Discharge.Exec.Decode
import Proofs.Flock.Soundness.Instance

/-!
# The code refines the table game, at Core's run

`CodeRefines` (`Code.lean`) at the run of `RefineSession.lean`: the coins are `Live s`, the verdict is
`accepts s prover first`, the strategy is the deployed simulation (`simTable`) of the prover's play of the
live table, and the bad event is empty. It holds at every value of the verifier's first message.

The crossings, in the order of `Code.lean`:
1. **Statement.** `Scope` holds what the setting fixes: the statement `t` it sets up, its schedule, and
   that `t` is well formed with unsalted SHA-512 Merkle leaves. The table statement is `stmtOf t`, by the
   deployed `ofCircuit_fold` and `ofCircuit_extra`.
2. **Leaves.** The deployed `verify_refines` at the unsalted scheme, and `verify_cap`: the root the
   prover sent before any coin is the cap the proof's paths verify against.
3. **Coins.** `accepts_out` and `Draws.pr_out` (`RefineSession.lean`, `RefineDraws.lean`): the live coins are
   the play's draws, each read once through a bijection, so the play has the game's distribution.
4. **Messages.** Two hypotheses remain, both about deterministic codecs and neither about a hash:
   * `RecordReads`: the record `record s` writes from a session's messages decodes to those messages.
   * `TapesDecode`: for an accepted session, the tape decoded from the rounds' retained bytes and the
     proof file is the run `verify_refines` gives.

`session_sound` is `code_sound` at this refinement. `session_knowledge_sound` is `knowledge_sound_code`
(`RefineKnowledge.lean`) at Core's run, from a `Simulates`, which `code_refines`'s strategy does not give.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (SessionSpec Setup RunRecord StreamRec Proof MerkleScheme decodeProof PT_LOCAL)
open Rounds (Message History Protocol)
open FlockSoundness.Discharge.Exec (capOfRoot capOfRoot_eq)

local notation "𝔽" => FlockLevel3.GF128

local instance : Inhabited Dig := ⟨H512 []⟩

/-! ## The setting's statement -/

/-- **What a setting fixes before the run**: the statement `t` its setup returns with its session, two link
points of `t`'s width, `t`'s `fast100` schedule, and that `t` is well formed with unsalted SHA-512 Merkle leaves
(the scope of `tableC`; a statement with `hm96-sha512/v1` leaves is `tableCL`'s). -/
structure Scope (s : Setting) (t : Flock.Stmt) (sch : Flock.Schedule) : Prop where
  setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)
  points : s.spec.points = 2
  mPts : s.spec.mPts = t.mPts
  schedule : Flock.fast100 t.m = some sch
  wf : StmtWF t
  regions : RegionsWF t
  unsalted : ∃ id, t.merkle = MerkleScheme.sha512 id

variable {s : Setting} {t : Flock.Stmt} {sch : Flock.Schedule}

theorem Scope.m_ge (sc : Scope s t sch) : 13 ≤ t.m := by
  have := exec_fast100_ge sc.schedule
  omega

/-- **The table statement of the setting.** -/
def Scope.statement (sc : Scope s t sch) : Model.Statement := stmtOf t sc.wf (regionsOf t)

/-- **The table game the code refines.** -/
noncomputable def Scope.game (sc : Scope s t sch) : Game (OutC 𝔽 Dig) :=
  tableC execArith H512 enc512 sc.statement (schedOf sch) sc.m_ge PT_LOCAL s.spec.mPts

/-- One compiled repetition of the setting's table at given link points. -/
noncomputable def Scope.rep (sc : Scope s t sch) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Game (PendL 𝔽 Dig) :=
  repC execArith r.val sc.statement (schedOf sch) sc.m_ge (extraClaims sc.statement PT_LOCAL s.spec.mPts pts)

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
    (List.range s.turns.length).mapM get = some messages → messages.mapM toBytes = some m →
    record s m.toArray proofs = .ok text → Flock.Record.decode s.spec text = .ok sess →
    Recorded s.spec sess (sessionOut dg s w get)

/-! ## From Core's verdict to the code's verdict on the play -/

/-- The bytes of a message the session holds are the bytes `decision` reads at its position. -/
theorem bytesOf_get {get : ℕ → Option Rounds.Message} {n : ℕ} {messages : List Rounds.Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : messages.mapM toBytes = some m) {i : ℕ}
    (hi : i < n) : m.toArray.getD i .empty = bytesOf (get i) := by
  obtain ⟨y, hy, hm⟩ := mapM_get arrived i (by simpa using hi)
  obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hm
  obtain ⟨b, hb, hmb⟩ := mapM_get whole i hlt
  rw [List.getElem_range] at hy
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, hmb]
  simp [bytesOf, hy, hb]

/-- `decision` accepts only if `Plain.verify` accepts the record written from the messages' bytes, with the proof
files the two frames decode to. -/
theorem decision_verify {messages : List Message} (h : (decision s messages).isOk = true) :
    ∃ m text, messages.mapM toBytes = some m ∧
      record s m.toArray (proofsOf s (m.toArray.getD (s.place 2 0) .empty) (m.toArray.getD (s.place 2 0 + 1) .empty)) =
        .ok text ∧
      Verity.Flock.Plain.verify s.profile s.sample text
        (proofsOf s (m.toArray.getD (s.place 2 0) .empty) (m.toArray.getD (s.place 2 0 + 1) .empty)) = .ok () := by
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
    have hp : proofsOf s (m.toArray.getD (s.place 2 0) .empty) (m.toArray.getD (s.place 2 0 + 1) .empty) = proofs := by
      unfold proofsOf
      rw [dite_eq_left hsz, hdecode]
    exact ⟨m, text, parsed, hp ▸ written, hp ▸ e⟩

/-- `Plain.verify` accepts only if the setup's statement is accepted by `Flock.verify`. -/
theorem plain_verify {text : String} {proofs : Array ByteArray} (sc : Scope s t sch)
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

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) {prover : Reply Ask} {first : Rounds.Message} {ω : Live s}

/-- **An accepted run is a verified play.** If Core's run is accepted, `Flock.verify` accepts the outcome of the
prover's play of the live table at the run's coins. -/
theorem accepts_verified (sc : Scope s t sch) (hread : RecordReads dg s w) (hacc : accepts s prover first ω) :
    Verified s t (Draws.out _ _ (draws dg prover s w first) ω) := by
  obtain ⟨h, messages, arrived, ok, hout⟩ := accepts_out dg w sc.points hacc
  obtain ⟨m, text, whole, written, verified⟩ := decision_verify ok
  have hv := plain_verify sc verified
  obtain ⟨sess, -, -, hsess, -⟩ := verify_one_ok hv
  have hlen := turns_length (s := s) sc.points
  have hplace : s.place 2 0 = 5 + 2 * (rounds s).length := by
    simp [Setting.place, Schedule.place, Setting.schedule, rounds]
    omega
  rw [hplace, bytesOf_get arrived whole (by omega),
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega,
    bytesOf_get arrived whole (by omega)] at written hv
  rw [hout]
  exact ⟨text, sess, hsess, hread _ messages m _ text sess arrived whole written hsess, hv⟩

/-! ## The decoder premise of the deployed transfer -/

theorem extraClaims_length (S : Model.Statement) (ptLocal mPts : ℕ) (pts : Fin 2 → Fin mPts → 𝔽) :
    (extraClaims S ptLocal mPts pts).length = 2 * S.regions.length := by
  simp [extraClaims, List.length_flatMap, Nat.mul_comm]

/-- The shape of one repetition's proof file. -/
def Scope.shape (sc : Scope s t sch) : Flock.Shape :=
  shapeOf (Setup.ofCircuit t) sch (2 * sc.statement.regions.length)

/-- A proof file decoded at the setting's shape, the empty proof when it does not decode. -/
def Scope.proof (sc : Scope s t sch) (file : ByteArray) : Proof :=
  match decodeProof sc.shape file with
  | .ok p => p
  | .error _ => default

/-- **The openings the proof files hold**, each repetition's from its own file. -/
def Scope.opens (sc : Scope s t sch) (proofs : Array ByteArray) : Opens 𝔽 Dig :=
  opensOf (sc.proof proofs[0]!) (sc.proof proofs[1]!) sch

/-- **The tapes decode.** A decoder of a round's retained bytes (`dec`, with `one` saying which rounds draw one
field element) and of a proof file's final messages (`fin`) is right on verified outcomes: when a repetition's
compiled game runs on its proof's messages and its stream's coins (the run `verify_refines` gives), it runs on
the one tape decoded from the stream's rounds and the proof file. `Flock.verify` compares each round's retained
bytes with the bytes the proof frames before that round's coins, so this is injectivity of the framing, with no
hash assumption. `decodes` needs it. -/
def TapesDecode (sc : Scope s t sch) (dec : ℕ → ByteArray → List Game.Msg) (one : ℕ → Bool)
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
theorem decodes (sc : Scope s t sch) (htape : TapesDecode sc dec one fin) :
    Decodes (tableOut H512 enc512) (Verified s t) (·.accepted = true) sc.opens dec one fin capOfRoot sc.rep := by
  intro o hv
  obtain ⟨text, sess, hsess, ⟨hroot, hsize, hwidth, hpts, hstreams⟩, hver⟩ := id hv
  obtain ⟨msId, hms⟩ := sc.unsalted
  have hext : ∀ sess', Flock.Record.decode s.spec text = .ok sess' →
      ExtraRealizes (Setup.ofCircuit t) sc.statement sess'.points
        (extraClaims sc.statement PT_LOCAL s.spec.mPts (ptsOf s.spec.mPts sess'.points)) := by
    intro sess' h'
    obtain rfl := Except.ok.inj (hsess.symm.trans h')
    have := ofCircuit_extra t sc.wf sc.regions sess.points hsize (by rw [← sc.mPts]; exact hwidth)
    rw [← sc.mPts] at this
    exact this
  obtain ⟨sess', sch', p₀, p₁, s₀, s₁, pend₀, pend₁, hsess', hf, hp₀, hp₁, hs₀, hs₁, hpl₀, hpl₁, hv₀, hv₁, hok₀, hok₁⟩ :=
    verify_refines s.spec (Setup.ofCircuit t) sc.statement sc.m_ge rfl rfl (ofCircuit_fold t sc.wf _) msId hms _ text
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
  have hopn : sc.opens o.proofs = opensOf p₀ p₁ sch := by
    simp only [Scope.opens, Scope.proof, Scope.shape, hp₀, hp₁]
  refine ⟨(pend₀, pend₁), htape o 0 p₀ s₀ pend₀ hv hp₀ (hstreams 0 s₀ hs₀) hpl₀,
    htape o 1 p₁ s₁ pend₁ hv hp₁ (hstreams 1 s₁ hs₁) hpl₁, ?_⟩
  show (tableOut H512 enc512 (capOfRoot o.rootB) (pend₀, pend₁) (sc.opens o.proofs)).accepted = true
  rw [hopn, ← hroot, ← hcap]
  simp [tableOut, hv₀, hv₁, hok₀, hok₁]

/-! ## The refinement -/

section Refinement

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch) (htape : TapesDecode sc dec one fin)
  (prover : Reply Ask) (first : Rounds.Message)

/-- **The table game's strategy the code's prover gives**: the deployed simulation of its play of the live
table. It sends the cap the prover's root concatenates, follows the prover round by round with the messages
decoded from each round's bytes, and ends with the openings the proof files hold. -/
noncomputable def Scope.strategy : Strategy sc.game :=
  (simTable (tableOut H512 enc512) (Verified s t) (·.accepted = true) sc.opens dg dec one fin capOfRoot (rounds s).length
    sc.rep (fun _ _ => allInh_repC execArith _ sc.statement (schedOf sch) sc.m_ge _) (decodes sc htape)).strategy
    (FlockChain.strategy dg prover s w first)

/-- **The code refines the table game**, at every prover and every first message of the verifier, with no bad
event: over the uniform live coins, Core's run is accepted no more often than the table game's strategy
`sc.strategy` accepts. -/
theorem code_refines (hread : RecordReads dg s w) :
    CodeRefines (accepts s prover first) (fun _ => False) sc.game (sc.strategy dg w htape prover first) := by
  unfold CodeRefines
  have hmono : Claims.Pr (accepts s prover first) ≤
      Claims.Pr fun ω => Verified s t (Draws.out _ _ (draws dg prover s w first) ω) :=
    Pr_mono fun ω h => accepts_verified dg w sc hread h
  rw [Draws.pr_out] at hmono
  have hle := live_le_tableC execArith H512 enc512 sc.statement (schedOf sch) sc.m_ge PT_LOCAL s.spec.mPts (Verified s t)
    sc.opens dg dec one fin capOfRoot (rounds s).length (decodes sc htape) (strategy dg prover s w first)
  have h0 : Claims.Pr (fun _ : Live s => False) = 0 := by simp [Claims.Pr, Claims.prUniform]
  rw [h0, add_zero, ← prob_toReal]
  exact hmono.trans (ENNReal.toReal_mono (ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)) hle)

end Refinement

/-! ## Soundness and knowledge soundness at Core's run -/

section AtRun

open FlockSoundness.Accounting Spot.Sampling

variable {m k0 : ℕ} {l₀ l₁ : Level} {rest : List Level} {ext : ℕ}

/-- The setting's schedule is the table statement's `fast100` schedule. -/
theorem Scope.fast100 (sc : Scope s t sch) (hshape : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) :
    Accounting.fast100 sc.statement.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ := by
  rw [← hshape, ← fast100_schedOf]
  exact congrArg (Option.map schedOf) sc.schedule

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch) (htape : TapesDecode sc dec one fin)
  (prover : Reply Ask) (first : Rounds.Message)

/-- `Scope.strategy` at the schedule's levels, as the table theorems name them. -/
noncomputable def Scope.strategyAt (hshape : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) :
    Strategy (tableC execArith H512 enc512 sc.statement ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ sc.m_ge PT_LOCAL s.spec.mPts) :=
  hshape ▸ sc.strategy dg w htape prover first

theorem code_refines_at (hread : RecordReads dg s w) (hshape : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) :
    CodeRefines (accepts s prover first) (fun _ => False) _ (sc.strategyAt dg w htape prover first hshape) := by
  have key : ∀ (schM : Accounting.Schedule) (h : schedOf sch = schM),
      CodeRefines (accepts s prover first) (fun _ => False)
        (tableC execArith H512 enc512 sc.statement schM sc.m_ge PT_LOCAL s.spec.mPts)
        (h ▸ sc.strategy dg w htape prover first) := by
    intro schM h
    subst h
    exact code_refines dg w sc htape prover first hread
  exact key _ hshape

open Classical in
/-- **Soundness at Core's run.** For every prover and every first message of the verifier, over the uniform live
coins, Core's run is accepted while the circuit statement has no witness with probability at most `ε_sound(σ)`,
the compiled table's soundness error at the strategy the prover gives. -/
theorem session_sound (hread : RecordReads dg s w) (hshape : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩)
    (hlay : sc.statement.LinkLayout PT_LOCAL s.spec.mPts) {C : Boolean.Circuit} {n : ℕ} {P : Partition C n}
    {Blind : Type} {width : ℕ} (L : Layout sc.statement P) (Q : PortGates C Blind width)
    (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit) (hpub : Published L Q)
    (hout : ∀ i k, Q.digest i k ∈ C.outputs) :
    Security.Sound (accepts s prover first) (fun _ => statement Q commit) (fun x => ¬∃ wit, x.Holds BoolOp.eval wit)
      (fun ev => Claims.Pr ev ≤
        soundError execArith H512 enc512 sc.statement m k0 l₀ l₁ rest ext
          (fast100_shape _ _ (sc.fast100 hshape)).2.1 sc.m_ge PT_LOCAL s.spec.mPts
          (sc.strategyAt dg w htape prover first hshape)) := by
  have h := code_sound execArith execArith_correct H512 enc512 sc.statement m k0 l₀ l₁ rest ext (sc.fast100 hshape)
    sc.m_ge PT_LOCAL s.spec.mPts hlay L Q commit hC hpub hout (accepts s prover first) (fun _ => False) _
    (code_refines_at dg w sc htape prover first hread hshape)
  have h0 : Claims.Pr (fun _ : Live s => False) = 0 := by simp [Claims.Pr, Claims.prUniform]
  rw [h0, add_zero] at h
  exact h

/-- **Core's run of one prover at given coins**, as the extractor reads it: the history, or the error. -/
def runAt (s : Setting) (first : Rounds.Message) (prover : Reply Ask) (ω : Live s) : Except String History :=
  Protocol.interact (protocol s) (live s prover first ω)

/-- Core's run ended with the verdict one. -/
def Accepted (s : Setting) (run : Except String History) : Prop :=
  ∃ h, run = .ok h ∧ h[s.turns.length]?.join = some [true]

open Classical in
/-- **Knowledge soundness at Core's run, from a simulation.** For a family of provers, if Core's runs are the plays
of the setting's table game (`Simulates`), then for every prover of the family, over the uniform live coins and a
uniform seed of `K ≥ 1` coin vectors, Core's run is accepted while the extractor returns no witness in `R` with
probability at most `ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)`. The extractor reruns Core's run `K` times against the same
prover and the same first message, on the seed's coins. The family is indexed by a small type because
`Security.KnowledgeSound` takes its provers in `Type` and `Reply Ask` is in `Type 1`. -/
theorem session_knowledge_sound {ι : Type} (provers : ι → Reply Ask)
    (hshape : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hlay : sc.statement.LinkLayout PT_LOCAL s.spec.mPts)
    (decode : Oracle 𝔽 → List (Model.Message 𝔽 k0 l₀.logCols))
    (hdecode : DecodesWithin execArith ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ decode) {W : Type} (R : W → Prop)
    (f : Witness sc.statement.m → W) (hf : ∀ z, sc.statement.Satisfies z → R (f z))
    (sim : Simulates (fun i => runAt s first (provers i)) (Accepted s)
      (tableC execArith H512 enc512 sc.statement ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ sc.m_ge PT_LOCAL s.spec.mPts)
      (·.accepted = true)) (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit) (Prover := ι) (Seed := Fin Kr → Live s)
      (fun _ wit => R wit) id (fun i ω _ => runAt s first (provers i) ω) (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun i _ ev => Claims.Pr ev ≤
        epsCminus execArith H512 enc512 sc.statement m k0 l₀ l₁ rest ext (fast100_shape _ _ (sc.fast100 hshape)).2.1
            sc.m_ge PT_LOCAL s.spec.mPts (sim.strategy i) +
          (Kr * adv₀ execArith H512 enc512 sc.statement ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ sc.m_ge PT_LOCAL s.spec.mPts
              (sim.strategy i) + 2 ^ l₀.logLen / (Real.exp 1 * Kr))) :=
  knowledge_sound_code execArith execArith_correct H512 enc512 m k0 l₀ l₁ rest ext (sc.fast100 hshape) sc.m_ge
    PT_LOCAL s.spec.mPts hlay decode hdecode R f hf (fun i => runAt s first (provers i)) (Accepted s) sim Kr hK

end AtRun

end FlockChain
