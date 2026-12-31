module

public import Proofs.Constructions.FlockTyped.VerifyForward

/-! **What the typed verifier accepts, the deployed one accepts** (`verify_of_verifyBytes`). The typed session's check
with the tests makes both reps' programs run on every record that fits their coins with some bytes (`session_runs`);
running a rep's program on the record that retains exactly those bytes shows they are the rep's frames
(`repProg_emitted`), so the stream, which answers its frames (`framed`), fits too, and `verifyRep` accepts
(`verifyRep_of_checks`); the session checks are the tests' (`verify_one_iff`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round SessionSpec MerkleScheme)
open _root_.Flock.RecAlgebra (Fits)

theorem decode_some {st : Stmt} {text : String} {proofs : Array ByteArray} {d : Decoded}
    (h : decode st text proofs = some d) :
    _root_.Flock.Record.decode st.spec text = .ok d.sess ∧ _root_.Flock.fast100 st.m = some d.sch ∧
      st.extraClaims d.sess.points = .ok d.extras ∧ streamOf st d.sess 0 = some d.s₀ ∧
      streamOf st d.sess 1 = some d.s₁ ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) d.sch d.extras.size) proofs[0]! = .ok d.p₀ ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) d.sch d.extras.size) proofs[1]! = .ok d.p₁ := by
  unfold decode at h
  cases h₁ : _root_.Flock.Record.decode st.spec text with
  | error => simp [h₁, Except.toOption, bind, Option.bind] at h
  | ok sess =>
  cases h₂ : _root_.Flock.fast100 st.m with
  | none => simp [h₁, h₂, Except.toOption, bind, Option.bind] at h
  | some sch =>
  cases h₃ : st.extraClaims sess.points with
  | error => simp [h₁, h₂, h₃, Except.toOption, bind, Option.bind] at h
  | ok extras =>
  cases h₄ : streamOf st sess 0 with
  | none => simp [h₁, h₂, h₃, h₄, Except.toOption, bind, Option.bind] at h
  | some s₀ =>
  cases h₅ : streamOf st sess 1 with
  | none => simp [h₁, h₂, h₃, h₄, h₅, Except.toOption, bind, Option.bind] at h
  | some s₁ =>
  cases h₆ : _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) proofs[0]! with
  | error => simp [h₁, h₂, h₃, h₄, h₅, h₆, Except.toOption, bind, Option.bind] at h
  | ok p₀ =>
  cases h₇ : _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) proofs[1]! with
  | error => simp [h₁, h₂, h₃, h₄, h₅, h₆, h₇, Except.toOption, bind, Option.bind] at h
  | ok p₁ =>
  simp only [h₁, h₂, h₃, h₄, h₅, h₆, h₇, Except.toOption, bind, Option.bind, pure, Option.some.injEq] at h
  subst h
  exact ⟨rfl, rfl, h₃, h₄, h₅, h₆, h₇⟩

/-- A stream's typed coins read off its rounds or off its coin array's rounds are one. -/
theorem repetitionCoins_roundsOf (S : Constraints) (rs : Array Round) (k : ℕ) :
    repetitionCoins S (Converse.roundsOf (rs.map (·.coins))) (openingCoins S.m (Converse.roundsOf (rs.map (·.coins))) k) =
      repetitionCoins S rs (openingCoins S.m rs k) := by
  simp only [repetitionCoins, zerocheckCoins, lincheckCoins, ringSwitchCoins, openingCoins, foldCoinsAt,
    queryCoinsAt, wideAt, oneAt, coinsAt, ← coins_roundsOf]

/-- The record that retains bytes F, at a coin array's rounds. -/
def retained (c : Array (Array F128)) (F : ℕ → ByteArray) : Array Round :=
  c.mapIdx fun j v => { n := v.size, sha := ByteArray.empty, coins := v, bytes := some (F j) }

theorem retained_fits (c : Array (Array F128)) (F : ℕ → ByteArray) (E : ℕ) (hE : E ≤ c.size) :
    Fits c F (retained c F) 0 E := fun j _ hj => by
  refine ⟨_, Array.getElem?_eq_getElem (by simp [retained]; omega), ?_⟩
  have hj' : j < c.size := by omega
  simp [retained, getElem!_pos c j hj']

theorem retained_wf (c : Array (Array F128)) (F : ℕ → ByteArray) : RoundsWF (retained c F) := fun i hi => by
  have hi' : i < c.size := by simpa [retained] using hi
  rw [getElem!_pos _ i hi]; simp [retained]

theorem retained_all (c : Array (Array F128)) (F : ℕ → ByteArray) : AllRetained (retained c F) := fun i hi =>
  ⟨F i, by rw [getElem!_pos _ i hi]; simp [retained]⟩

theorem retained_coins (c : Array (Array F128)) (F : ℕ → ByteArray) (j : ℕ) :
    ((retained c F)[j]!).coins = ((Converse.roundsOf c)[j]!).coins := by
  have e := Converse.coinsAt_roundsOf c j
  unfold coinsAt at e
  rw [e]
  by_cases hj : j < c.size
  · rw [getElem!_pos _ j (by simpa [retained] using hj), getElem!_pos c j hj]; simp [retained]
  · rw [getElem!_neg _ j (by simpa [retained] using hj), getElem!_neg c j hj]; rfl

theorem in_range {C : Array (Array F128)} {j : ℕ} (h : (C[j]!).size = 1) : j < C.size := by
  by_contra hj
  rw [getElem!_neg C j hj] at h
  cases h

/-- **A stream that answers a program's frames runs the program**, where the program runs on every record that fits the
    stream's coins with some bytes, and emits those frames on each record of these coins that retains its bytes: the
    record that retains just those bytes runs it, so they are the frames', which the stream retained. -/
theorem runs_of_answers (prog : _root_.Flock.Transcript.TM Unit) (dom : ByteArray) (rounds : Array Round)
    (wfs : RoundsWF rounds) (kept : AllRetained rounds) (E : ℕ) (hE : E ≤ rounds.size)
    (runs : RunsW (rounds.map (·.coins)) prog 0 E ()) (fs : List Frame)
    (emitted : ∀ F t, prog (_root_.Flock.Transcript.init (retained (rounds.map (·.coins)) F) dom) = .ok ((), t) →
      Emitted ⟨retained (rounds.map (·.coins)) F, 0, ByteArray.empty⟩ t fs)
    (len : (chunks fs).1.length = rounds.size)
    (answers : ∀ j < rounds.size, (rounds[j]!).answers ⟨(encs ((chunks fs).1.getD j [])).toArray⟩) :
    ∃ t, prog (_root_.Flock.Transcript.init rounds dom) = .ok ((), t) ∧ t.k = rounds.size := by
  set κ := rounds.map (·.coins) with hκ
  have csize : κ.size = rounds.size := by simp [κ]
  obtain ⟨P', F, hF⟩ := runs.2 (_root_.Flock.Transcript.init rounds dom).pending
  have run' := hF (retained κ F) (retained_fits κ F E (by omega)) (retained_wf κ F)
  have e := emitted F _ run'
  have lenE : (chunks fs).1.length = E := by have := e.k; simp only [Nat.zero_add] at this; omega
  have fits : Fits κ F rounds 0 E := fun j _ hj => by
    have hjs : j < rounds.size := by omega
    have rj := e.ret j (by omega)
    simp only [Nat.zero_add] at rj
    have em : (if j = 0 then ByteArray.empty.data.toList else []) = [] := by split <;> rfl
    rw [em, List.nil_append] at rj
    have hb : ((retained κ F)[j]!).bytes = some (F j) := by
      rw [getElem!_pos _ j (by simp [retained]; omega)]; simp [retained]
    have hFj := (answers_retained hb (answers_of_retains rj)).symm
    obtain ⟨B, hB⟩ := kept j hjs
    have hBj := answers_retained hB (answers j hjs)
    rw [getElem!_pos _ j hjs] at hB
    refine ⟨rounds[j], Array.getElem?_eq_getElem hjs, ?_, ?_, ?_⟩
    · have := wfs j hjs; rw [getElem!_pos _ j hjs] at this
      rw [← this, show κ[j]! = rounds[j].coins by
        simp only [κ]; rw [getElem!_pos _ j (by simpa using hjs), Array.getElem_map]]
    · simp only [κ]; rw [getElem!_pos _ j (by simpa using hjs), Array.getElem_map]
    · rw [hB, hFj, ← hBj]
  exact ⟨⟨rounds, E, P'⟩, hF rounds fits wfs, by show E = _; omega⟩

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **A stream that answers its frames runs its rep's program**, where the program runs on every record that fits the
    stream's coins with some bytes: the record that retains those bytes runs it, so they are the rep's frames. -/
theorem repProg_of_framed (retain : st.tags.retainRounds = true) (text : String) (sess : RunRecord)
    (decoded : _root_.Flock.Record.decode st.spec text = .ok sess) (sch : _root_.Flock.Schedule)
    (fast : _root_.Flock.fast100 st.m = some sch) (p : _root_.Flock.Proof) (extras : Array _root_.Flock.Claim)
    (hex : st.extraClaims sess.points = .ok extras) (r : ℕ) (s : StreamRec) (found : streamOf st sess r = some s)
    (E : ℕ) (hE : E ≤ s.rounds.size)
    (runs : RunsW (coinsOf s) (repProg (Setup.ofCircuit st) sch p extras) 0 E ())
    (frames : framed st sch (constraintsOf st h wf) p r s = true) :
    ∃ t, repProg (Setup.ofCircuit st) sch p extras
      (_root_.Flock.Transcript.init s.rounds (st.spec.domain st.spec.tables[0]! r).toUTF8) = .ok ((), t) ∧
      t.k = s.rounds.size := by
  set S := constraintsOf st h wf
  set κ := coinsOf s
  set dom := (st.spec.domain st.spec.tables[0]! r).toUTF8
  have hm : 14 ≤ st.m := by have := exec_fast100_ge fast; omega
  have mem : s ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found)
  have wfs : RoundsWF s.rounds := decode_roundsWF decoded s mem
  have two := (decode_points decoded).1
  have size := (decode_points decoded).2
  obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras hex
  have claims : 2 + extras.size = S.claims := by rw [count]; rfl
  obtain ⟨hdim, -⟩ := fast100_dims st.m sch fast
  have hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default) := fun i hi =>
    fast100_level st.m sch fast _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  have kept : AllRetained s.rounds := decode_allRetained (spec := st.spec) retain decoded s mem
  unfold framed at frames
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at frames
  refine runs_of_answers _ dom s.rounds wfs kept E hE runs _ (fun F t run' => ?_) frames.1 frames.2
  obtain ⟨zc, lc, T, sws, t₁, t₂, t₃, first, second, third, -, e⟩ := repProg_emitted (Setup.ofCircuit st) sch p
    extras (retained κ F) dom hm hdim hlv (retained_all κ F) run'
  rw [claims] at e
  obtain ⟨-, -, -, hT, -⟩ := statement_phases st h wf hm _ _ p _ t₁ t₂ t₃ zc lc (retained_wf κ F) sess.points two size
    extras T sws hex first second third
  have hT' : T = totalAt S p s.rounds := by
    refine hT.trans (Eq.trans ?_ (rsAt_total S p sess.points s.rounds))
    have := (phases_agree S p sess.points (retained κ F) s.rounds fun j _ _ =>
      (retained_coins κ F j).trans (coins_roundsOf s.rounds j).symm).2.2.2.1
    exact congrArg (fun b => b.1.total) this
  subst hT'
  exact e

theorem openingEnd_le (m k : ℕ) (low : 22 ≤ m) (high : m ≤ 35) (C : Array (Array F128))
    (a : Converse.Answered m C k) : openingEnd m k ≤ C.size := by
  have three : 3 ≤ levelsAt m := by interval_cases m <;> decide
  have q := (a.queries (levelsAt m - 1) (by omega)).2.2
  have lanes : (levelAt m (levelsAt m - 1)).lanes = 4 := by
    interval_cases m <;> decide
  have := in_range q
  unfold Converse.queryAt at this
  rw [lanes, ite_eq_right (by omega)] at this
  unfold openingEnd
  omega

theorem publics_forIn {st : Stmt} {sess : RunRecord} (h : publicsAccepted st sess = true) :
    (forIn (#[Setup.ofCircuit st].zip sess.publics) PUnit.unit
      (fun x _ => do x.1.publics x.2; pure (ForInStep.yield PUnit.unit)) : Except String PUnit) = .ok PUnit.unit := by
  refine (forIn_arr_ok _ _).2 fun x hx => ?_
  unfold publicsAccepted at h
  have := List.all_eq_true.1 h x hx
  cases e : x.1.publics x.2 with
  | error => rw [e] at this; cases this
  | ok u => rfl

/-- **The deployed verifier accepts what the typed one accepts**: a one-table session of a statement whose ranges have
    their circuit's slot types and that retains its rounds' bytes, under `hm96-sha512/v1`. -/
theorem verify_of_verifyBytes (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true) (text : String)
    (proofs : Array ByteArray) (accepts : verifyBytes st h wf text proofs = true) :
    _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok () := by
  unfold verifyBytes at accepts
  cases hd : decode st text proofs with
  | none => rw [hd] at accepts; cases accepts
  | some d =>
  rw [hd] at accepts
  simp only [fileChecks, repetitionPasses, Bool.and_eq_true] at accepts
  obtain ⟨⟨⟨⟨⟨⟨⟨one, pub⟩, hashed⟩, ⟨⟨⟨⟨pin₀, sh₀⟩, cnt₀⟩, fr₀⟩, rep₀⟩⟩, cap₀⟩, ⟨⟨⟨⟨pin₁, sh₁⟩, cnt₁⟩, fr₁⟩, rep₁⟩⟩, same⟩,
    typed⟩ := accepts
  obtain ⟨hdec, hf, hex, f₀, f₁, d₀, d₁⟩ := decode_some hd
  set S := constraintsOf st h wf
  have m : S.m = st.m := constraintsOf_m st h wf
  have low := exec_fast100_ge hf
  have high := fast100_le hf
  have two := (decode_points hdec).1
  have size := (decode_points hdec).2
  have region_bytes : FlockVBridge.Family.RegionBytes st :=
    FlockVBridge.Family.regionBytes_of_extraClaims hex (by have : d.sess.points.size = 2 := two; omega)
  have same' : d.p₁.cap = d.p₀.cap := of_decide_eq_true same
  have counted₀ : Counted st S (coinsOf d.s₀) := of_decide_eq_true cnt₀
  have counted₁ : Counted st S (coinsOf d.s₁) := of_decide_eq_true cnt₁
  have typed' := of_decide_eq_true typed
  simp only [sessionCoins] at typed'
  rw [← repetitionCoins_roundsOf S d.s₀.rounds, ← repetitionCoins_roundsOf S d.s₁.rounds] at typed'
  obtain ⟨extras, hex', run₀, run₁⟩ := session_accepts st h wf slots region_bytes hms d.sch hf d.p₀ d.p₁ d.sess.points
    two size (coinsOf d.s₀) (coinsOf d.s₁) typed' ⟨same', of_decide_eq_true sh₀, of_decide_eq_true sh₁⟩
    ⟨counted₀, counted₁⟩ ⟨beq_iff_eq.1 rep₀, beq_iff_eq.1 rep₁⟩
  obtain rfl : d.extras = extras := Except.ok.inj (hex.symm.trans hex')
  have E₀ := openingEnd_le S.m _ (by omega) (by omega) _ counted₀.2
  have E₁ := openingEnd_le S.m _ (by omega) (by omega) _ counted₁.2
  simp only [coinsOf, Array.size_map] at E₀ E₁
  obtain ⟨t₀, prog₀, k₀⟩ := repProg_of_framed st h wf retain text d.sess hdec d.sch hf d.p₀ d.extras hex 0 d.s₀ f₀ _ E₀
    run₀ fr₀
  obtain ⟨t₁, prog₁, k₁⟩ := repProg_of_framed st h wf retain text d.sess hdec d.sch hf d.p₁ d.extras hex 1 d.s₁ f₁ _ E₁
    run₁ fr₁
  have par : ∀ p, paramsPinned st d.sch p = true → (p.params != _root_.Flock.pcsParams st.merkle d.sch) = false :=
    fun p hp => by simpa [paramsPinned] using hp
  have v₀ := verifyRep_of_checks st.spec (Setup.ofCircuit st) d.sch d.sess 0 0 proofs[0]! d.s₀ d.extras d.p₀ t₀ f₀
    hex d₀ (par _ pin₀) prog₀ k₀ cap₀
  have v₁ := verifyRep_of_checks st.spec (Setup.ofCircuit st) d.sch d.sess 0 1 proofs[1]! d.s₁ d.extras d.p₁ t₁ f₁
    hex d₁ (par _ pin₁) prog₁ k₁ (by rw [same']; exact cap₀)
  rw [same'] at v₁
  unfold proofsHashed at hashed
  simp only [Bool.and_eq_true, beq_iff_eq] at hashed
  obtain ⟨⟨⟨hn, hs⟩, ha⟩, hh⟩ := hashed
  exact (verify_one_iff _ _ _ _).2 ⟨by simpa [oneTable] using one, d.sess, d.sch, _, hdec, hf, publics_forIn pub,
    hn, hs, ha, hh, v₀, v₁⟩

end statement

end Constructions.FlockTyped.Deployed
