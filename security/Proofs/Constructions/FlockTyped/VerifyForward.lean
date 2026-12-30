import Proofs.Constructions.FlockTyped.VerifyRounds
import Proofs.Constructions.FlockTyped.VerifySession
import Proofs.Flock.Soundness.Discharge.Exec.Retained
import Proofs.Flock.Soundness.Discharge.DecodeZL.Sizes
import Proofs.Flock.Soundness.Refine.LincheckConverse

/-! **What the deployed verifier accepts, the new one accepts** (`verifyBytes_of_verify`): an accepted one-table session
of a statement that retains its rounds' bytes, under `hm96-sha512/v1`, decodes, passes every test of `verifyBytes`, and
the typed session's check holds on it (`session_run`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round SessionSpec MerkleScheme)

/-- **An accepting `verifyRep`, step by step**: its stream, the extra claims, the decoded proof at the pinned
    parameters, the rep's program run on the stream to its last round, and the cap the committed `root_B`. -/
theorem verifyRep_parts (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (sess : RunRecord) (i r : ℕ)
    (bytes cap : ByteArray) (h : _root_.Flock.verifyRep spec st sch sess i r bytes = .ok cap) :
    ∃ (stream : StreamRec) (extras : Array _root_.Flock.Claim) (p : _root_.Flock.Proof) (t : _root_.Flock.Transcript),
      sess.streams.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r) =
        some stream ∧ st.extra sess.points = .ok extras ∧
      _root_.Flock.decodeProof (shapeOf st sch extras.size) bytes = .ok p ∧
      (p.params != _root_.Flock.pcsParams st.merkle sch) = false ∧
      repProg st sch p extras (_root_.Flock.Transcript.init stream.rounds (spec.domain spec.tables[i]! r).toUTF8) =
        .ok ((), t) ∧ t.k = stream.rounds.size ∧
      (p.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[i]!) = true ∧ cap = p.cap.foldl (· ++ ·) ByteArray.empty := by
  unfold _root_.Flock.verifyRep at h
  dsimp only at h
  cases hs : Array.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r)
      sess.streams with
  | none => rw [hs] at h; cases h
  | some stream =>
    rw [hs] at h
    obtain ⟨extras, hex, h⟩ := ebind_ok h
    obtain ⟨p, hp, h⟩ := ebind_ok h
    by_cases c1 : (p.params != _root_.Flock.pcsParams st.merkle sch) = true
    · rw [ite_eq_left c1] at h; obtain ⟨_, h0, _⟩ := ebind_ok h; cases h0
    rw [ite_eq_right c1] at h
    obtain ⟨⟨_, t⟩, run, h⟩ := ebind_ok h
    change (if (t.k != stream.rounds.size) = true then _ else _) = _ at h
    by_cases c2 : (t.k != stream.rounds.size) = true
    · rw [ite_eq_left c2] at h; obtain ⟨_, h0, _⟩ := ebind_ok h; cases h0
    rw [ite_eq_right c2] at h
    by_cases c3 : (Array.foldl (fun x1 x2 => x1 ++ x2) ByteArray.empty p.cap != sess.rootB[i]!) = true
    · rw [ite_eq_left c3] at h; obtain ⟨_, h0, _⟩ := ebind_ok h; cases h0
    rw [ite_eq_right c3] at h
    cases h
    refine ⟨stream, extras, p, t, rfl, hex, hp, by simpa using c1, run, by simpa using c2, ?_, rfl⟩
    cases hb : (Array.foldl (fun x1 x2 => x1 ++ x2) ByteArray.empty p.cap == sess.rootB[i]!)
    · exact absurd (by simp [bne, hb]) c3
    · rfl

theorem coins_roundsOf (rs : Array Round) (j : ℕ) :
    (rs[j]!).coins = ((Converse.roundsOf (rs.map (·.coins)))[j]!).coins := by
  have e := Converse.coinsAt_roundsOf (rs.map (·.coins)) j
  unfold coinsAt at e
  rw [e]
  by_cases hj : j < rs.size
  · rw [getElem!_pos rs j hj, getElem!_pos _ j (by simpa using hj), Array.getElem_map]
  · rw [getElem!_neg rs j hj, getElem!_neg _ j (by simpa using hj)]; rfl

theorem publics_of_forIn {st : Stmt} {sess : RunRecord}
    (h : (forIn (#[Setup.ofCircuit st].zip sess.publics) PUnit.unit
      (fun x _ => do x.1.publics x.2; pure (ForInStep.yield PUnit.unit)) : Except String PUnit) = .ok PUnit.unit) :
    publicsAccepted st sess = true := by
  have := (forIn_arr_ok _ _).1 h
  unfold publicsAccepted
  rw [List.all_eq_true]
  intro x hx
  rw [this x hx]; rfl

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- One accepted repetition, read by `verifyBytes`'s tests: its proof pinned and of the committed cap, its rounds of
    the schedule's counts, its proof repeating its c, and its rounds answering its frames. -/
theorem repetition_tests (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true)
    (text : String) (sess : RunRecord) (decoded : _root_.Flock.Record.decode st.spec text = .ok sess)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch) (r : ℕ) (bytes cap : ByteArray)
    (accepts : _root_.Flock.verifyRep st.spec (Setup.ofCircuit st) sch sess 0 r bytes = .ok cap) :
    let S := constraintsOf st h wf
    ∃ (s : StreamRec) (extras : Array _root_.Flock.Claim) (p : _root_.Flock.Proof),
      streamOf st sess r = some s ∧ st.extraClaims sess.points = .ok extras ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) bytes = .ok p ∧
      cap = p.cap.foldl (· ++ ·) ByteArray.empty ∧
      paramsPinned st sch p = true ∧ capCommitted sess p = true ∧ counted st S (coinsOf s) = true ∧
      repeats S p (coinsOf s) = true ∧ framed st sch S sess.points p r s = true := by
  intro S
  have m : S.m = st.m := constraintsOf_m st h wf
  have hm : 14 ≤ st.m := by have := exec_fast100_ge fast; omega
  obtain ⟨s, extras, p, t, found, hex, dec, par, run, hk, root, rfl⟩ := verifyRep_parts _ _ _ _ _ _ _ _ accepts
  have record := decode_roundsWF decoded
  have wfs : RoundsWF s.rounds := record s (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))
  have ret : AllRetained s.rounds :=
    decode_allRetained (spec := st.spec) retain decoded s (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))
  have two := (decode_points decoded).1
  have size := (decode_points decoded).2
  obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras hex
  have claims : 2 + extras.size = S.claims := by rw [count]; rfl
  obtain ⟨hdim, -⟩ := fast100_dims st.m sch fast
  have hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default) := fun i hi =>
    fast100_level st.m sch fast _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  obtain ⟨zc, lc, T, sws, t₁, t₂, t₃, first, second, third, -, e⟩ :=
    repProg_emitted _ _ _ _ _ _ hm hdim hlv ret run
  rw [claims] at e
  obtain ⟨-, -, -, hT, -⟩ := statement_phases st h wf hm _ _ p _ t₁ t₂ t₃ zc lc wfs sess.points two size extras T
    sws hex first second third
  have hz := (zerocheck_run S (by rw [m]; exact hm) _ _ p.zerocheck _ t₁ zc wfs (by rw [m]; exact first)).1
  refine ⟨s, extras, p, found, hex, dec, rfl, by
      unfold paramsPinned; rw [show (p.params != _root_.Flock.pcsParams st.merkle sch) = false from par]; rfl, root,
    decide_eq_true (counted_of_emitted st h wf sch fast p _ T s.rounds wfs e hk), ?_, ?_⟩
  · unfold repeats
    rw [beq_iff_eq]
    dsimp only [_root_.Flock.Transcript.init] at hz
    refine hz.trans ?_
    unfold zcAt
    rw [zerocheckCoins_agree S s.rounds (Converse.roundsOf (coinsOf s)) 0 fun j _ _ => coins_roundsOf s.rounds j]
  · have hT' : T = (rsAt S p sess.points s.rounds).1.total := hT
    subst hT'
    unfold framed
    dsimp only
    have len : (chunks (repFrames (Setup.ofCircuit st) sch (st.spec.domain st.spec.tables[0]! r).toUTF8 S.claims p
        (rsAt S p sess.points s.rounds).1.total)).1.length = s.rounds.size := by
      have := e.k; simp only [Nat.zero_add] at this; omega
    rw [Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
    refine ⟨len, fun j hj => ?_⟩
    have hj' : j < s.rounds.size := by simpa using hj
    have := e.ret j (by rw [len]; exact hj')
    simp only [Nat.zero_add] at this
    have em : (if j = 0 then ByteArray.empty.data.toList else []) = [] := by split <;> rfl
    rw [em, List.nil_append] at this
    exact decide_eq_true (answers_of_retains this)

/-- **The new verifier accepts what the deployed one accepts**: a one-table session of a statement that retains its
    rounds' bytes, under `hm96-sha512/v1`. -/
theorem verifyBytes_of_verify (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true)
    (text : String) (proofs : Array ByteArray)
    (accepts : _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok ()) :
    verifyBytes st h wf text proofs = true := by
  obtain ⟨ht, sess, sch, c, hd, hf, hp, hn, hs, ha, hh, h0, h1⟩ := (verify_one_iff _ _ _ _).1 accepts
  obtain ⟨s₀, extras, p₀, f₀, hex, d₀, -, pin₀, cap₀, cnt₀, rep₀, fr₀⟩ :=
    repetition_tests st h wf hms retain text sess hd sch hf 0 _ _ h0
  obtain ⟨s₁, extras', p₁, f₁, hex', d₁, -, pin₁, -, cnt₁, rep₁, fr₁⟩ :=
    repetition_tests st h wf hms retain text sess hd sch hf 1 _ _ h1
  rw [show extras' = extras from Except.ok.inj (hex'.symm.trans hex)] at d₁
  obtain ⟨sess', sch', s₀', s₁', p₀', p₁', hd', hf', f₀', f₁', d₀', d₁', same', sh₀', sh₁', typed⟩ :=
    session_run st h wf hms text proofs accepts
  obtain rfl : sess = sess' := Except.ok.inj (hd.symm.trans hd')
  obtain rfl : sch = sch' := Option.some.inj (hf.symm.trans hf')
  obtain ⟨count, -⟩ := statement_link st h wf sess.points (decode_points hd).1 (decode_points hd).2 extras hex
  obtain rfl : s₀ = s₀' := Option.some.inj (f₀.symm.trans f₀')
  obtain rfl : s₁ = s₁' := Option.some.inj (f₁.symm.trans f₁')
  obtain rfl : p₀ = p₀' := Except.ok.inj (d₀.symm.trans (count ▸ d₀'))
  obtain rfl : p₁ = p₁' := Except.ok.inj (d₁.symm.trans (count ▸ d₁'))
  have dec : decode st text proofs = some ⟨sess, sch, extras, s₀, s₁, p₀, p₁⟩ := by
    have hf₀ : _root_.Flock.fast100 st.m = some sch := hf
    have hex₀ : st.extraClaims sess.points = .ok extras := hex
    simp only [decode, hd, hf₀, hex₀, f₀, f₁, d₀, d₁, Except.toOption, bind, Option.bind, pure]
  have sizes₀ := FlockSoundness.Discharge.DecodeZL.decodeProof_sizes _ _ _ d₀
  have sizes₁ := FlockSoundness.Discharge.DecodeZL.decodeProof_sizes _ _ _ d₁
  have claims : (shapeOf (Setup.ofCircuit st) sch extras.size).claims = (constraintsOf st h wf).claims := by
    simp only [shapeOf]; rw [count]; unfold Constraints.claims; omega
  have slices : ∀ (p : _root_.Flock.Proof), (∀ v ∈ p.ringSwitches, v.size = 128) →
      ∀ k < (constraintsOf st h wf).claims, p.ringSwitches.size = (constraintsOf st h wf).claims →
        (p.ringSwitches[k]!).size = 128 := fun p hv k hk hs => by
    rw [getElem!_pos _ k (by omega)]; exact hv _ (Array.getElem_mem _)
  unfold verifyBytes
  rw [dec]
  simp only [repetitionPasses, Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨⟨by simp [oneTable, ht], publics_of_forIn hp⟩, by unfold proofsHashed; rw [ha, hh]; simp [hn, hs]⟩,
    ⟨⟨⟨⟨pin₀, ?_⟩, cnt₀⟩, fr₀⟩, rep₀⟩⟩, cap₀⟩, ⟨⟨⟨⟨pin₁, ?_⟩, cnt₁⟩, fr₁⟩, rep₁⟩⟩, decide_eq_true same'⟩,
    decide_eq_true typed⟩
  · exact decide_eq_true ⟨sizes₀.rs.trans claims, fun k hk => slices _ sizes₀.rsEach k hk (sizes₀.rs.trans claims), sh₀'⟩
  · exact decide_eq_true ⟨sizes₁.rs.trans claims, fun k hk => slices _ sizes₁.rsEach k hk (sizes₁.rs.trans claims), sh₁'⟩

end statement

end Constructions.FlockTyped.Deployed
