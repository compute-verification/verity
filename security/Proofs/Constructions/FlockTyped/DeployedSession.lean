import Proofs.Constructions.FlockTyped.DeployedRepetition
import Proofs.Constructions.FlockTyped.DeployedOpeningBasis
import Proofs.Constructions.FlockTyped.DeployedOpeningHashes
import Proofs.Constructions.FlockTyped.DeployedOpeningRun
import Proofs.Constructions.FlockTyped.DeployedOpeningForwardCheck
import Proofs.Flock.Soundness.Refine.Seam

/-! **An accepted deployed session, read by the typed session's check.** The session's response is read from the two
decoded proofs (`sessionResponse`: the first proof's cap as the root, each repetition's response, each opening's rows,
salts and paths), its coins from the record (`sessionCoins`: the link points, each repetition's coins from its
stream's rounds, the opening's from the round after the ring switch). Where the deployed `Flock.verify` accepts a
one-table session of a deployed statement under `hm96-sha512/v1`, every equation of `equations` holds, both products
hold and every path verifies, at the deployed opening's domain, hashes, salts and position reading (`session_run`).
The opening's own part is its forward direction, `ligerito_forward`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec SessionSpec Round LigeritoProof MerkleScheme)

/-- The position a query coin reads: its low word. -/
def low (c : F128) : ℕ := c.lo.toNat

/-- The round an opening's coins start from, in a repetition's stream: after the zerocheck's, the lincheck's and the
    ring switch's rounds. -/
def openingStart (S : Constraints) : ℕ := 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims + 1

/-- **The session's response, read from the two decoded proofs**: the root is the first proof's cap. -/
def sessionResponse (S : Constraints) (p₀ p₁ : _root_.Flock.Proof) : SessionResponse ByteArray F128 F128 S :=
  ⟨p₀.cap.toList, repetitionResponse S p₀ (openingResponse S.m p₀.ligerito),
    repetitionResponse S p₁ (openingResponse S.m p₁.ligerito),
    (openingsOf S.m word p₀.ligerito, openingsOf S.m word p₁.ligerito)⟩

/-- **The session's coins, read from the record**: the link points, and each repetition's coins from its stream's
    rounds. -/
def sessionCoins (S : Constraints) (points : Array (Array F128)) (r₀ r₁ : Array Round) : SessionCoins F128 S :=
  ⟨linkPoints S points, repetitionCoins S r₀ (openingCoins S.m r₀ (openingStart S)),
    repetitionCoins S r₁ (openingCoins S.m r₁ (openingStart S))⟩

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

theorem fast100_le {m : ℕ} {s : _root_.Flock.Schedule} (hs : _root_.Flock.fast100 m = some s) : m ≤ 35 := by
  by_contra hm
  have : (m < 22 || m > 35) = true := by rw [Bool.or_eq_true, decide_eq_true_iff, decide_eq_true_iff]; omega
  unfold _root_.Flock.fast100 at hs
  rw [ite_eq_left_of_eq_true _ _ (eq_true this)] at hs
  cases hs

/-- A round of a well-formed record that issues n ≠ 0 coins holds n coins. -/
theorem coins_size_of {rs : Array Round} (wf : RoundsWF rs) {j n : ℕ} (hn : n ≠ 0) (h : (rs[j]!).n = n) :
    (rs[j]!).coins.size = n := by
  by_cases hj : j < rs.size
  · rw [wf j hj, h]
  · rw [getElem!_neg rs j hj] at h
    exact absurd h.symm hn

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- The ring switch's point rounds of an accepting deployed repetition hold seven coins each. -/
theorem verifyRep_seven (sch : _root_.Flock.Schedule) (sess : RunRecord) (r : ℕ) (bytes cap : ByteArray)
    (hm : 14 ≤ st.m) (record : ∀ s ∈ sess.streams.toList, RoundsWF s.rounds) (two : sess.points.size = 2)
    (size : ∀ p ∈ sess.points.toList, p.size = st.mPts)
    (accepts : _root_.Flock.verifyRep st.spec (Setup.ofCircuit st) sch sess 0 r bytes = .ok cap) :
    let S := constraintsOf st h wf
    ∃ stream : _root_.Flock.StreamRec,
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString r) =
        some stream ∧
      ∀ k : Fin S.claims, (stream.rounds[0 + 3 + (S.m - 6) + 3 + (S.kLog - 6) + k.val]!).coins.size = 7 := by
  dsimp only
  unfold _root_.Flock.verifyRep at accepts
  dsimp only at accepts
  cases found : Array.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString r)
      sess.streams with
  | none => rw [found] at accepts; cases accepts
  | some stream =>
    rw [found] at accepts
    obtain ⟨extras, links, accepts⟩ := ebind_ok accepts
    obtain ⟨p, -, accepts⟩ := ebind_ok accepts
    by_cases c : (p.params != _root_.Flock.pcsParams (Setup.ofCircuit st).merkle sch) = true
    · rw [ite_eq_left c] at accepts; obtain ⟨_, h0, _⟩ := ebind_ok accepts; cases h0
    rw [ite_eq_right c] at accepts
    obtain ⟨⟨_, t₄⟩, run, -⟩ := ebind_ok accepts
    rw [StateT.run] at run
    obtain ⟨zc, t₁, first, run⟩ := bind_ok run
    obtain ⟨lc, t₂, second, run⟩ := bind_ok run
    obtain ⟨⟨T, sws⟩, t₃, third, -⟩ := bind_ok run
    have wf₀ : RoundsWF stream.rounds := record stream (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))
    obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras links
    obtain ⟨-, -, -, -, rounds, k, -⟩ := statement_phases st h wf hm _ _ p _ t₁ t₂ t₃ zc lc wf₀ sess.points two size
      extras T sws links first second third
    dsimp only [_root_.Flock.Transcript.init] at rounds k
    have size' : (_root_.Flock.abcClaims st.m st.c.kLog zc lc ++ extras).size = (constraintsOf st h wf).claims := by
      rw [Array.size_append, show (_root_.Flock.abcClaims st.m st.c.kLog zc lc).size = 2 from rfl, count]; rfl
    obtain ⟨per, -, -, r₂₃, k₂₃, -⟩ := ringSwitch_out st.m (_root_.Flock.abcClaims st.m st.c.kLog zc lc ++ extras)
      p.ringSwitches (by rw [size']; unfold Constraints.claims; omega) third
    refine ⟨stream, rfl, fun j => ?_⟩
    have seven := (per j.val (by rw [size']; exact j.isLt)).2
    have e₁ : t₂.rounds = stream.rounds := r₂₃.symm.trans rounds
    rw [size'] at k₂₃
    rw [e₁, show t₂.k + j.val = 0 + 3 + ((constraintsOf st h wf).m - 6) + 3 + ((constraintsOf st h wf).kLog - 6) + j.val by omega] at seven
    exact coins_size_of wf₀ (by decide) seven

/-- One accepted repetition with its opening read: `repetition_run` with the root the proof's cap, the opening's
    check from `ligerito_forward`, and the cap's entry count and widths. -/
theorem repetition_read (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch) (sess : RunRecord) (r : ℕ)
    (bytes cap : ByteArray) (record : ∀ s ∈ sess.streams.toList, RoundsWF s.rounds)
    (two : sess.points.size = 2) (size : ∀ p ∈ sess.points.toList, p.size = st.mPts)
    (accepts : _root_.Flock.verifyRep st.spec (Setup.ofCircuit st) sch sess 0 r bytes = .ok cap) :
    let S := constraintsOf st h wf
    ∃ (stream : _root_.Flock.StreamRec) (p : _root_.Flock.Proof),
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString r) =
        some stream ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (2 * S.regions.length)) bytes = .ok p ∧
      cap = p.cap.foldl (· ++ ·) ByteArray.empty ∧ p.cap.size = 2 ^ (sch.levels.getD 0 default).cap ∧
      (∀ e ∈ p.cap.toList, e.size = 64) ∧ Shape S.m p.cap p.ligerito ∧
      ∀ root₀ : List ByteArray, (root₀ = p.cap.toList →
        let links := fun j => (link S (linkPoints S sess.points) j).lift
        let check := checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S root₀ links
          (repetitionResponse S p (openingResponse S.m p.ligerito))
          (repetitionCoins S stream.rounds (openingCoins S.m stream.rounds (openingStart S)))
        Hold check.2.1 ∧ check.2.2.Holds ∧ Hold (check.1 (openingsOf S.m word p.ligerito)).1 ∧
          (check.1 (openingsOf S.m word p.ligerito)).2 = true) := by
  intro S
  have m : S.m = st.m := constraintsOf_m st h wf
  have hm : 14 ≤ st.m := by have := exec_fast100_ge fast; omega
  obtain ⟨stream, p, found, decoded, rest⟩ := repetition_run st h wf (spec := st.spec) sch sess 0 r bytes cap hm record
    two size accepts
  obtain ⟨-, extras, p', -, -, hex, decoded', -, -, -, -, hcap⟩ := verifyRep_parts _ _ _ _ _ _ _ _ accepts
  obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras hex
  rw [count] at decoded'
  have e : p' = p := Except.ok.inj (decoded'.symm.trans decoded)
  subst e
  obtain ⟨hq, hz, ho, deployed, t, t', same, rounds, k, run⟩ :=
    rest omega hmNode hmLeaf 1536 low p'.cap.toList (openingResponse S.m p'.ligerito)
      (openingCoins S.m stream.rounds (openingStart S))
  obtain ⟨tr, tk, tp⟩ := t
  dsimp only at rounds k
  subst rounds k
  rw [hms] at run
  have wf₀ : RoundsWF stream.rounds := record stream (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))
  have hlv := fast100_level st.m sch fast
  have hd := (fast100_dims st.m sch fast).1
  obtain ⟨csize, cwidth⟩ := ligerito_cap _ _ _ _ _ _ (hlv _ (by
    unfold Array.getD
    rw [dite_eq_left (by have := hd.2.1; omega)]
    exact Array.getElem_mem _)).q_ne_zero run
  obtain ⟨stream₂, found₂, seven⟩ := verifyRep_seven st h wf sch sess r bytes cap hm record two size accepts
  rw [Option.some.inj (found₂.symm.trans found)] at seven
  obtain ⟨shape, holds, paths⟩ := ligerito_forward S (by rw [m]; exact exec_fast100_ge fast)
    (by rw [m]; exact fast100_le fast) sch (by rw [m]; exact fast) deployed _ same stream.rounds
    (0 + 3 + (S.m - 6) + 3 + (S.kLog - 6)) seven _ p'.cap p'.ligerito
    (t := ⟨stream.rounds, 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims + 1, tp⟩) wf₀ run
  refine ⟨stream, p', found, decoded, hcap, csize, cwidth, shape, fun root₀ hroot => ?_⟩
  subst hroot
  intro links check
  have ho' : check.1 = _ := ho
  rw [checkRingSwitch_eq] at ho' holds paths
  rw [ho']
  exact ⟨hq, hz, holds, paths⟩

/-- **An accepted deployed session, read by the typed session's check.** Where `Flock.verify` accepts a one-table
    session of a deployed statement under `hm96-sha512/v1`, the record decodes, both repetitions' streams are in it and
    both proofs decode, with one cap; on the response and coins read from them (`sessionResponse`, `sessionCoins`),
    every equation of `equations` holds, both products hold and every path verifies. -/
theorem session_run (hms : st.merkle = MerkleScheme.hm96Sha512) (text : String)
    (proofs : Array ByteArray) (accepts : _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok ()) :
    let S := constraintsOf st h wf
    ∃ (sess : RunRecord) (sch : _root_.Flock.Schedule) (s₀ s₁ : _root_.Flock.StreamRec) (p₀ p₁ : _root_.Flock.Proof),
      _root_.Flock.Record.decode st.spec text = .ok sess ∧ _root_.Flock.fast100 st.m = some sch ∧
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString 0) =
        some s₀ ∧
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString 1) =
        some s₁ ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (2 * S.regions.length)) proofs[0]! = .ok p₀ ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (2 * S.regions.length)) proofs[1]! = .ok p₁ ∧
      p₁.cap = p₀.cap ∧ Shape S.m p₀.cap p₀.ligerito ∧ Shape S.m p₀.cap p₁.ligerito ∧
      let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S p₀ p₁)
        (sessionCoins S sess.points s₀.rounds s₁.rounds)
      Hold r.1 ∧ (∀ q ∈ r.2.1, q.Holds) ∧ r.2.2 = true := by
  intro S
  obtain ⟨sess, sch, c, decoded, fast, first, second⟩ := verify_one_ok accepts
  have record := decode_roundsWF decoded
  have two := (decode_points decoded).1
  have size := (decode_points decoded).2
  obtain ⟨s₀, p₀, f₀, d₀, c₀, n₀, w₀, shape₀, read₀⟩ := repetition_read st h wf hms sch fast sess 0 _ c record
    two size first
  obtain ⟨s₁, p₁, f₁, d₁, c₁, n₁, w₁, shape₁, read₁⟩ := repetition_read st h wf hms sch fast sess 1 _ c record
    two size second
  have same : p₁.cap = p₀.cap := by
    apply Array.ext'
    refine entries_eq_of_flat _ _ w₁ w₀ (by simp [n₀, n₁]) ?_
    have e := congrArg (fun b : ByteArray => b.data.toList) (c₁.symm.trans c₀)
    simp only [← Array.foldl_toList, flat_data] at e
    simpa using e
  obtain ⟨q₀, z₀, o₀, b₀⟩ := read₀ _ rfl
  obtain ⟨q₁, z₁, o₁, b₁⟩ := read₁ p₀.cap.toList (by rw [same])
  refine ⟨sess, sch, s₀, s₁, p₀, p₁, decoded, fast, f₀, f₁, d₀, d₁, same, shape₀, same ▸ shape₁, ?_, ?_, ?_⟩
  · intro e he
    simp only [equations, sessionResponse, sessionCoins, List.mem_append] at he
    rcases he with ((he | he) | he) | he
    · exact q₀ e he
    · exact q₁ e he
    · exact o₀ e he
    · exact o₁ e he
  · intro q hq
    simp only [equations, sessionResponse, sessionCoins, List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl
    · exact z₀
    · exact z₁
  · simp only [equations, sessionResponse, sessionCoins, Bool.and_eq_true]
    exact ⟨b₀, b₁⟩

end statement

end Constructions.FlockTyped.Deployed
