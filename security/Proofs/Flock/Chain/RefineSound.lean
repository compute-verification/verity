import Proofs.Flock.Chain.RefineSession
import Proofs.Flock.Chain.Code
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
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (SessionSpec Setup Stmt RunRecord StreamRec Proof MerkleScheme decodeProof PT_LOCAL)
open Rounds (Message History Protocol)
open FlockSoundness.Discharge.Exec (capOfRoot capOfRoot_eq)

local notation "𝔽" => FlockLevel3.GF128

local instance : Inhabited Dig := ⟨H512 []⟩

/-! ## The setting's statement -/

/-- **What a setting fixes before the run**: the statement `t` its setup returns with its session, two link
points of `t`'s width, `t`'s `fast100` schedule, and that `t` is well formed with unsalted SHA-512 Merkle leaves
(the scope of `tableC`; a statement with `hm96-sha512/v1` leaves is `tableCL`'s). -/
structure Scope (s : Setting) (t : Stmt) (sch : Flock.Schedule) : Prop where
  setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)
  points : s.spec.points = 2
  mPts : s.spec.mPts = t.mPts
  schedule : Flock.fast100 t.m = some sch
  wf : StmtWF t
  regions : RegionsWF t
  unsalted : ∃ id, t.merkle = MerkleScheme.sha512 id

variable {s : Setting} {t : Stmt} {sch : Flock.Schedule}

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
def Verified (s : Setting) (t : Stmt) (o : LiveOut s.spec.mPts) : Prop :=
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

theorem mapM_getElem? {α β : Type} {f : α → Option β} : ∀ {l : List α} {ys : List β}, l.mapM f = some ys →
    ∀ i : ℕ, ys[i]? = l[i]?.bind f
  | [], ys, h, i => by
      rw [List.mapM_nil] at h
      cases h
      simp
  | a :: l, ys, h, i => by
      rw [List.mapM_cons] at h
      cases ha : f a with
      | none => simp [ha] at h
      | some y =>
        cases hl : l.mapM f with
        | none => simp [ha, hl] at h
        | some zs =>
          have : ys = y :: zs := by simpa [ha, hl] using h.symm
          subst this
          cases i with
          | zero => simp [ha]
          | succ i => simpa using mapM_getElem? hl i

/-- The bytes of a message the session holds are the bytes `decision` reads at its position. -/
theorem bytesOf_get {get : ℕ → Option Message} {n : ℕ} {messages : List Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : messages.mapM toBytes = some m) {i : ℕ}
    (hi : i < n) : m.toArray.getD i .empty = bytesOf (get i) := by
  have h1 := mapM_getElem? arrived i
  have h2 := mapM_getElem? whole i
  rw [List.getElem?_range hi, Option.bind_some] at h1
  rw [h1] at h2
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, h2]
  rfl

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

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) {prover : Reply Ask} {first : Message} {ω : Live s}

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
  (prover : Reply Ask) (first : Message)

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

end FlockChain
