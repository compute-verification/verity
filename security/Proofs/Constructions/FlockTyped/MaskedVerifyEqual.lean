import Proofs.Constructions.FlockTyped.MaskedVerifyCounts

/-! **The new masked verifier at the wire is the deployed one** (`maskedVerifyBytes_iff`): on every record text and proof
files, at a statement under `hm96-sha512/v1` that retains its rounds' bytes, is not wide-leaf and whose ranges have their
circuit's slot types, `maskedVerifyBytes` accepts exactly when `Zk.verify` does. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round SessionSpec MerkleScheme)
open _root_.Flock.Zk (ZkProof)

theorem maskedDecode_some {st : Stmt} {text : String} {proofs : Array ByteArray} {d : MaskedDecoded}
    (h : maskedDecode st text proofs = some d) :
    _root_.Flock.Record.decode st.spec text = .ok d.sess ∧ _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (d.sch, d.tPad) ∧
      st.extraClaims d.sess.points = .ok d.extras ∧ streamOf st d.sess 0 = some d.s₀ ∧ streamOf st d.sess 1 = some d.s₁ ∧
      _root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) d.sch d.extras) proofs[0]! = .ok d.p₀ ∧
      _root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) d.sch d.extras) proofs[1]! = .ok d.p₁ := by
  have ok : ∀ {α : Type} {x : Except String α} {a : α}, x.toOption = some a ↔ x = .ok a := fun {α x a} => by
    cases x <;> simp [Except.toOption]
  simp only [maskedDecode, Option.bind_eq_bind, Option.bind_eq_some_iff, ok, Option.pure_def, Option.some.injEq] at h
  obtain ⟨sess, h₁, ⟨sch, tPad⟩, h₂, extras, h₃, s₀, h₄, s₁, h₅, p₀, h₆, p₁, h₇, rfl⟩ := h
  exact ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- What the two directions take of the front and of the masked opening, at a statement. -/
structure MaskedPieces : Prop where
  front : FrontRun st h wf
  fronts : FrontRuns st h wf
  opening : OpeningRun (constraintsOf st h wf)
  openings : OpeningRuns (constraintsOf st h wf)

/-- **One masked repetition the new verifier accepts, the deployed one accepts**, against the cap it commits. -/
theorem zk_verifyRep_of_passes (pieces : MaskedPieces st h wf)
    (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (retain : st.tags.retainRounds = true) (narrow : st.wideLeaf = false) (text : String) (sess : RunRecord)
    (decoded : _root_.Flock.Record.decode st.spec text = .ok sess) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad)) (extras : Array _root_.Flock.Claim)
    (hex : st.extraClaims sess.points = .ok extras) (r : ℕ) (hr : r < 2) (s : StreamRec) (found : streamOf st sess r = some s)
    (bytes : ByteArray) (zp : ZkProof) (dec : _root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) sch extras) bytes = .ok zp)
    (cap : Array ByteArray) (same : zp.proof.cap = cap) (root : capCommitted sess zp.proof = true)
    (passes : maskedRepetitionPasses st sch (constraintsOf st h wf) cap zp r s = true)
    (accepts : maskedAccepts (constraintsOf st h wf) sess.points cap zp r s = true) :
    _root_.Flock.Zk.verifyRep st.spec (Setup.ofCircuit st) sch tPad sess 0 r bytes =
      .ok (cap.foldl (· ++ ·) ByteArray.empty) := by
  unfold maskedRepetitionPasses at passes
  simp only [Bool.and_eq_true, decide_eq_true_eq] at passes
  obtain ⟨⟨⟨pin, sized⟩, shaped⟩, framed⟩ := passes
  have sized : zp.inner.root.size = 64 := by simpa [rootSized] using sized
  have mem : s ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found)
  have wfs : RoundsWF s.rounds := decode_roundsWF decoded s mem
  have kept : AllRetained s.rounds := decode_allRetained (spec := st.spec) retain decoded s mem
  have two := (decode_points decoded).1
  have size := (decode_points decoded).2
  obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras hex
  have claims : 2 + extras.size = (constraintsOf st h wf).claims := by rw [count]; rfl
  obtain ⟨low, high, -⟩ := zk_schedule_seams _ _ _ _ hsch
  have lanes := zkSchedule_lanes low high (narrow ▸ hsch)
  obtain ⟨phases, hidden, ⟨c₀, c₁, c₂, c₃⟩, ends, len, answers⟩ :=
    counts_of_framed st h wf narrow sch tPad hsch zp r s framed
  have runs := masked_runs st h wf pieces.front pieces.fronts pieces.openings slots
    hms narrow sch tPad hsch sess.points two size extras hex zp cap same r hr s shaped phases hidden c₀ c₁ c₂ c₃ accepts
  obtain ⟨t, run, hk⟩ := runs_of_answers _ (st.spec.domain st.spec.tables[0]! r).toUTF8 s.rounds wfs kept _ (by omega) runs
    (maskedFrames st sch (constraintsOf st h wf) zp r s.rounds) (fun F t' run' => by
      obtain ⟨rp, T, sws, t₁, rec, t₂, lg, hfront, -, -, -, e⟩ := maskedProg_parts (Setup.ofCircuit st) sch tPad r extras zp _
        _ _ hsch run' (retained_all _ F)
      have lay : _root_.Flock.Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog sch.k0 =
          layoutOf (constraintsOf st h wf) := by
        unfold layoutOf; rw [constraintsOf_m, lanes]; rfl
      rw [lay] at hfront
      obtain ⟨-, -, hT, -⟩ := pieces.front zp.proof zp.inner.root _ _ sess.points extras
        (hiddenResponse (constraintsOf st h wf).m zp.proof.ligerito zp.level0)
        (hiddenCoins (constraintsOf st h wf).m s.rounds 0).opening rp T sws t₁ (by omega) (retained_wf _ F) two size hex hfront
      have hT' : T = totalAt (constraintsOf st h wf) zp.proof s.rounds := by
        have same := (phases_agree (constraintsOf st h wf) zp.proof sess.points
          (retained (s.rounds.map (·.coins)) F) s.rounds fun j _ _ =>
            (retained_coins _ F j).trans (coins_roundsOf s.rounds j).symm).2.2.2.1
        exact (hT.trans (congrArg (fun b => b.1.total) same)).trans (rsAt_total _ _ _ _)
      rw [claims, hT'] at e
      exact e) len answers
  subst same
  exact zk_verifyRep_of_checks st.spec (Setup.ofCircuit st) sch tPad sess 0 r bytes s extras zp t found hex dec
    (show (zp.proof.params != _root_.Flock.pcsParams st.merkle sch) = false by simpa [paramsPinned] using pin) sized run hk
    root

/-- **The deployed masked verifier accepts what the new one accepts.** -/
theorem verify_of_maskedVerifyBytes (pieces : MaskedPieces st h wf)
    (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (retain : st.tags.retainRounds = true) (narrow : st.wideLeaf = false) (text : String) (proofs : Array ByteArray)
    (accepts : maskedVerifyBytes st h wf text proofs = true) :
    _root_.Flock.Zk.verify st.spec #[Setup.ofCircuit st] text proofs = .ok () := by
  unfold maskedVerifyBytes at accepts
  cases hd : maskedDecode st text proofs with
  | none => rw [hd] at accepts; cases accepts
  | some d =>
  rw [hd] at accepts
  simp only [Bool.and_eq_true] at accepts
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨one, tree⟩, pub⟩, hashed⟩, pass₀⟩, cap₀⟩, pass₁⟩, same⟩, typed₀⟩, typed₁⟩ := accepts
  obtain ⟨hdec, hsch, hex, f₀, f₁, d₀, d₁⟩ := maskedDecode_some hd
  have same' : d.p₁.proof.cap = d.p₀.proof.cap := of_decide_eq_true same
  have rep := fun r hr s found bytes zp dec eq root pass acc => zk_verifyRep_of_passes st h wf pieces slots hms retain narrow text
    d.sess hdec d.sch d.tPad hsch d.extras hex r hr s found bytes zp dec d.p₀.proof.cap eq root pass acc
  have v₀ := rep 0 (by omega) d.s₀ f₀ _ d.p₀ d₀ rfl cap₀ pass₀ typed₀
  have v₁ := rep 1 (by omega) d.s₁ f₁ _ d.p₁ d₁ same' (by unfold capCommitted at cap₀ ⊢; rw [same']; exact cap₀) pass₁ typed₁
  unfold proofsHashed at hashed
  simp only [Bool.and_eq_true, beq_iff_eq] at hashed
  obtain ⟨⟨⟨hn, hs⟩, ha⟩, hh⟩ := hashed
  exact (zk_verify_one_iff _ _ _ _).2 ⟨by simpa [oneTable] using one, tree, d.sess, d.sch, d.tPad, _, hdec, hsch,
    publics_forIn pub, hn, hs, ha, hh, v₀, v₁⟩

/-- **The new masked verifier accepts exactly what the deployed one accepts**, on every text and proof files.
On the statement: `h`, `wf` (well formed, as are its regions), `narrow` (not wide-leaf). Of the deployed setup, which
checks or fixes them (`masked_facts`): `slots`, `hms`, `retain`. Comparisons with the deployed code: the four of
`pieces`. Nothing cryptographic. -/
theorem maskedVerifyBytes_iff (pieces : MaskedPieces st h wf)
    (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (retain : st.tags.retainRounds = true) (narrow : st.wideLeaf = false) (text : String) (proofs : Array ByteArray) :
    maskedVerifyBytes st h wf text proofs = true ↔
      _root_.Flock.Zk.verify st.spec #[Setup.ofCircuit st] text proofs = .ok () :=
  ⟨verify_of_maskedVerifyBytes st h wf pieces slots hms retain narrow text proofs,
    maskedVerifyBytes_of_verify st h wf pieces.front pieces.opening hms retain narrow text proofs⟩

end statement

end Constructions.FlockTyped.Deployed
