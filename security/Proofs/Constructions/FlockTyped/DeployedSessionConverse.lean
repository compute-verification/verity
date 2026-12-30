import Proofs.Constructions.FlockTyped.DeployedSession
import Proofs.Constructions.FlockTyped.DeployedSessionFrames
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseRefines

/-! **The typed check of one repetition makes the deployed repetition run**, in `FlockSoundness`'s form over a coin
array: where `checkRepetition`'s equations, product and owed opening check hold on the decoded proof's numbers and the
coins of an array c, with the proof's cap as the root and the computed c repeated in the proof, the rep's transcript
program (`repProg`) runs from round 0 to the opening's last round, from any pending bytes, on every record whose rounds
are c's and retained the bytes the verifier frames and whose rounds hold the coins they issued (`RunsW`,
`repetition_runs`). The opening's own part is its converse, `ligerito_of_typed_hm96`, on the opening's coin counts
(`Converse.Answered`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup Round LigeritoProof MerkleScheme Transcript)
open _root_.Flock.RecAlgebra (Fits RunsT tbind_of)

/-- `y` runs from round k to round k', returning b: `RunsT` on every record whose rounds also hold the coins they
    issued. -/
def RunsW {β : Type} (c : Array (Array F128)) (y : _root_.Flock.Transcript.TM β) (k k' : ℕ) (b : β) : Prop :=
  k ≤ k' ∧ ∀ P : ByteArray, ∃ (P' : ByteArray) (F : ℕ → ByteArray),
    ∀ rs, Fits c F rs k k' → RoundsWF rs → y ⟨rs, k, P⟩ = .ok (b, ⟨rs, k', P'⟩)

/-- The opening's last round, from round k: its last level's lane coins start there, then four rounds and three for
    its queries. -/
def openingEnd (m k : ℕ) : ℕ := startAt m k (levelsAt m - 1) + 7

theorem dims_sum (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) :
    firstLanes m + 3 * (levelsAt m - 1) + lastCols m = m - 7 := by
  interval_cases m <;> decide

/-- The opening's original point and its last level's columns span the table's m − 7 coordinates. -/
theorem origT_lanes (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) (rs : Array Round) (k : ℕ) :
    (origT (Converse.lanesOf m rs k 0) (Converse.lanesAfter m rs k)).length + lastCols m = m - 7 := by
  have hfour : ∀ x ∈ Converse.lanesAfter m rs k, x.length = 4 := by
    intro x hx
    simp only [Converse.lanesAfter, List.mem_map, List.mem_range] at hx
    obtain ⟨j, _, rfl⟩ := hx
    rw [Converse.lanesOf_length, Converse.levelAt_lanes _ _ (by omega)]
  have hlen : (Converse.lanesAfter m rs k).length = levelsAt m - 1 := by simp [Converse.lanesAfter]
  have hinit : (Converse.lanesOf m rs k 0).length = firstLanes m := by rw [Converse.lanesOf_length]; simp [levelAt]
  unfold origT
  rw [Converse.tails_length _ hfour, hinit, hlen]
  exact dims_sum m low high

/-! ## The three phases' typed checks, at a record's rounds -/

section phases
variable (S : Constraints) (p : _root_.Flock.Proof) (points : Array (Array F128)) (R : Array Round)

/-- The round the ring switch's coins start from. -/
def switchStart : ℕ := 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6)

def zcAt := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S R 0)

def lcAt := checkLincheck lagrange S (zcAt S p R).1 (lincheckResponse S p.lincheck) (lincheckCoins S R (0 + 3 + (S.m - 6)))

def claimsAt := gather (lcAt S p R).1 ((zcAt S p R).1.cClaim lagrange) (link S (linkPoints S points))

def rsAt := checkRingSwitch packing S (claimsAt S p points R) (ringSwitchResponse S p.ringSwitches)
  (ringSwitchCoins S R (switchStart S))

/-- Where two records' rounds hold the same coins up to the ring switch's last, the typed phases read the same. -/
theorem phases_agree (R' : Array Round)
    (h : ∀ j, 0 ≤ j → j < switchStart S + S.claims + 1 → (R[j]!).coins = (R'[j]!).coins) :
    zcAt S p R = zcAt S p R' ∧ lcAt S p R = lcAt S p R' ∧ claimsAt S p points R = claimsAt S p points R' ∧
      rsAt S p points R = rsAt S p points R' ∧ switched S (claimsOf (claimsAt S p points R)) R (switchStart S) =
        switched S (claimsOf (claimsAt S p points R')) R' (switchStart S) := by
  have z : zcAt S p R = zcAt S p R' := by
    unfold zcAt
    rw [zerocheckCoins_agree S R R' 0 fun j lo hi => h j lo (by unfold switchStart; omega)]
  have l : lcAt S p R = lcAt S p R' := by
    unfold lcAt
    rw [z, lincheckCoins_agree S R R' _ fun j lo hi => h j (by omega) (by unfold switchStart; omega)]
  have c : claimsAt S p points R = claimsAt S p points R' := by unfold claimsAt; rw [z, l]
  refine ⟨z, l, c, ?_, ?_⟩
  · unfold rsAt
    rw [c, ringSwitchCoins_agree S R R' _ fun j lo hi => h j (by omega) hi]
  · rw [c, switched_agree S _ R R' _ fun j lo hi => h j (by omega) hi]

end phases

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The typed check of one repetition makes the deployed repetition's program run**, over a coin array c. Taken:
    the statement's slot types and region bytes, which the deployed setup checks; the merkle scheme `hm96-sha512/v1`
    and a schedule `fast100` serves; the proof's ring switch slices, its shape (`Shape`) and its repeated c; and c's
    coin counts, the three phases' (`PhaseCoins`) and the opening's (`Converse.Answered`). -/
theorem repetition_runs (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (p : _root_.Flock.Proof) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128)
    (shape : Shape (constraintsOf st h wf).m p.cap p.ligerito) (c : Array (Array F128))
    (counts : PhaseCoins st.m st.c.kLog (constraintsOf st h wf).claims c 0)
    (answered : Converse.Answered (constraintsOf st h wf).m c (openingStart (constraintsOf st h wf))) :
    let S := constraintsOf st h wf
    let links := fun j => (link S (linkPoints S points) j).lift
    let check := checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S p.cap.toList
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S (Converse.roundsOf c) (openingCoins S.m (Converse.roundsOf c) (openingStart S)))
    p.zerocheck.finalC = (zcAt S p (Converse.roundsOf c)).1.c → Hold check.2.1 → check.2.2.Holds →
      Hold (check.1 (openingsOf S.m word p.ligerito)).1 → (check.1 (openingsOf S.m word p.ligerito)).2 = true →
      ∃ extras, st.extraClaims points = .ok extras ∧
        RunsW c (repProg (Setup.ofCircuit st) sch p extras) 0 (openingEnd S.m (openingStart S)) () := by
  intro S links check sent hq hz ho hb
  have m : S.m = st.m := constraintsOf_m st h wf
  have hm : 14 ≤ st.m := by have := Refine.exec_fast100_ge fast; omega
  have unlift : links = fun j => link S (linkPoints S points) j := funext fun j => lift_self _
  set R := Converse.roundsOf c with hR
  have hq₀ : Hold (checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S p.cap.toList
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S R (openingCoins S.m R (openingStart S)))).2.1 := hq
  have ho₀ : Hold ((checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S p.cap.toList
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S R (openingCoins S.m R (openingStart S)))).1 (openingsOf S.m word p.ligerito)).1 := ho
  have hb₀ : ((checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S p.cap.toList
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S R (openingCoins S.m R (openingStart S)))).1 (openingsOf S.m word p.ligerito)).2 = true := hb
  rw [unlift] at hq₀ ho₀ hb₀
  have hqb : Hold ((lcAt S p R).2 ++ (rsAt S p points R).2) := hq₀
  have hzR : (zcAt S p R).2.Holds := hz
  have hoR : Hold (checkOpening omega packing.pack low hmNode hmLeaf 1536 S p.cap.toList (rsAt S p points R).1
      (openingResponse S.m p.ligerito) (openingCoins S.m R (switchStart S + S.claims + 1))
      (openingsOf S.m word p.ligerito)).1 := ho₀
  have hbR : (checkOpening omega packing.pack low hmNode hmLeaf 1536 S p.cap.toList (rsAt S p points R).1
      (openingResponse S.m p.ligerito) (openingCoins S.m R (switchStart S + S.claims + 1))
      (openingsOf S.m word p.ligerito)).2 = true := hb₀
  obtain ⟨extras, hx⟩ := FlockVBridge.Family.extraClaims_exists st points region_bytes
  refine ⟨extras, hx, ?_⟩
  have low : 22 ≤ S.m := by rw [m]; exact Refine.exec_fast100_ge fast
  have high : S.m ≤ 35 := by rw [m]; exact fast100_le fast
  have seven : ∀ k : Fin S.claims, (R[switchStart S + k.val]!).coins.size = 7 := fun k => by
    have e := Converse.coinsAt_roundsOf c (switchStart S + k.val)
    unfold coinsAt at e
    rw [e]
    have := counts.points k.val k.isLt
    have kl : S.kLog = st.c.kLog := rfl
    rwa [show 0 + 3 + (st.m - 6) + 3 + (st.c.kLog - 6) + k.val = switchStart S + k.val by unfold switchStart; omega]
      at this
  obtain ⟨width, basis⟩ := basis_residual S (claimsOf (claimsAt S p points R)) (claimsAt S p points R)
    (claimsOf_isClaim _) R (switchStart S) seven _ _ (lastCols S.m)
    (origT_lanes S.m low high R (switchStart S + S.claims + 1))
  have table : basisTable S (claimsAt S p points R) R (switchStart S) =
      fun y => if h : y < 2 ^ (S.m - 7) then (rsAt S p points R).1.basis[y] else 0 := by
    unfold rsAt basisTable; rw [checkRingSwitch_eq]
  rw [table] at basis
  obtain ⟨hle, hrun⟩ := Converse.ligerito_of_typed_hm96 S low high sch (by rw [m]; exact fast) p.cap p.ligerito
    (_root_.Flock.basis (switched S (claimsOf (claimsAt S p points R)) R (switchStart S))) (rsAt S p points R).1 c
    (switchStart S + S.claims + 1) answered shape width basis hoR hbR
  refine ⟨Nat.zero_le _, fun P => ?_⟩
  obtain ⟨P', F₂, hF₂⟩ := hrun ByteArray.empty
  have kl : S.kLog = st.c.kLog := rfl
  refine ⟨P', fun j => if j < switchStart S + S.claims + 1 then phaseBytes st.m st.c.kLog S.claims
      (Setup.ofCircuit st).digest (p.cap.foldl (· ++ ·) ByteArray.empty) p 0 P j else F₂ j, fun rs fits record => ?_⟩
  have fits₁ : Fits c (phaseBytes st.m st.c.kLog S.claims (Setup.ofCircuit st).digest
      (p.cap.foldl (· ++ ·) ByteArray.empty) p 0 P) rs 0 (switchStart S + S.claims + 1) := fun j lo hi => by
    obtain ⟨r, hr⟩ := fits j lo (Nat.lt_of_lt_of_le hi hle)
    simp only [hi, ite_true] at hr
    exact ⟨r, hr⟩
  have fits₂ : Fits c F₂ rs (switchStart S + S.claims + 1) (openingEnd S.m (switchStart S + S.claims + 1)) :=
    fun j lo hi => by
      obtain ⟨r, hr⟩ := fits j (Nat.zero_le _) hi
      simp only [show ¬ j < switchStart S + S.claims + 1 by omega, ite_false] at hr
      exact ⟨r, hr⟩
  obtain ⟨eZ, eL, -, eB, eS⟩ := phases_agree S p points rs R fun j lo hi =>
    fits_agree fits j lo (Nat.lt_of_lt_of_le hi hle)
  have answered' := phases_answered st.m st.c.kLog S.claims (Setup.ofCircuit st).digest
    (p.cap.foldl (· ++ ·) ByteArray.empty) p c 0 (switchStart S + S.claims + 1) P rs counts
    (by unfold switchStart; omega) fits₁
  have sent' : p.zerocheck.finalC = (zcAt S p rs).1.c := by rw [eZ]; exact sent
  have hz' : (zcAt S p rs).2.Holds := by rw [eZ]; exact hzR
  have hq' : Hold (lcAt S p rs).2 := fun e he => hqb e (List.mem_append_left _ (eL ▸ he))
  have hb' : Hold (rsAt S p points rs).2 := fun e he => hqb e (List.mem_append_right _ (eB ▸ he))
  obtain ⟨extras', zc, lc, T, sws, hx', first, second, third⟩ := statement_phases_accept st h wf slots region_bytes hm
    (Setup.ofCircuit st).digest (p.cap.foldl (· ++ ·) ByteArray.empty) p ⟨rs, 0, P⟩ record points two size answered'
    count slices sent' hz' hq' hb'
  have ex : extras' = extras := Except.ok.inj (hx'.symm.trans hx)
  rw [ex] at third hx'
  obtain ⟨-, -, -, hT, -, -, deployed, same, hs⟩ := statement_phases st h wf hm (Setup.ofCircuit st).digest
    (p.cap.foldl (· ++ ·) ByteArray.empty) p ⟨rs, 0, P⟩ _ _ _ zc lc record points two size extras T sws hx' first
    second third
  have same' : ∀ k : Fin S.claims, IsClaim S deployed[k.val]! (claimsAt S p points rs k) := same
  have hsw : sws = switched S (claimsOf (claimsAt S p points R)) R (switchStart S) := by
    rw [hs, ← eS, ← switched_canonical S deployed _ same']
    rfl
  have hTR : T = (rsAt S p points R).1.total := by rw [← eB]; exact hT
  unfold repProg
  refine (tbind_of first).trans ?_
  refine (tbind_of second).trans ?_
  refine (tbind_of third).trans ?_
  change _root_.Flock.ligerito st.merkle sch T p.cap p.ligerito (_root_.Flock.basis sws) _ = _
  rw [hms, hsw, hTR]
  exact hF₂ rs fits₂

/-- **The typed session's check makes both deployed repetitions' programs run**, each over its coin array: where every
    equation of `equations` holds, both products hold and every path verifies, on the response read from two proofs of
    one cap and the coins read from c₀ and c₁ at the record's link points, with each proof repeating its computed c,
    both reps' programs run as `repetition_runs` gives, at the statement's one list of extra claims. -/
theorem session_runs (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (p₀ p₁ : _root_.Flock.Proof) (same : p₁.cap = p₀.cap) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (count₀ : p₀.ringSwitches.size = (constraintsOf st h wf).claims)
    (count₁ : p₁.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices₀ : ∀ k < (constraintsOf st h wf).claims, (p₀.ringSwitches[k]!).size = 128)
    (slices₁ : ∀ k < (constraintsOf st h wf).claims, (p₁.ringSwitches[k]!).size = 128)
    (shape₀ : Shape (constraintsOf st h wf).m p₀.cap p₀.ligerito)
    (shape₁ : Shape (constraintsOf st h wf).m p₀.cap p₁.ligerito) (c₀ c₁ : Array (Array F128))
    (counts₀ : PhaseCoins st.m st.c.kLog (constraintsOf st h wf).claims c₀ 0)
    (counts₁ : PhaseCoins st.m st.c.kLog (constraintsOf st h wf).claims c₁ 0)
    (answered₀ : Converse.Answered (constraintsOf st h wf).m c₀ (openingStart (constraintsOf st h wf)))
    (answered₁ : Converse.Answered (constraintsOf st h wf).m c₁ (openingStart (constraintsOf st h wf))) :
    let S := constraintsOf st h wf
    let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S p₀ p₁)
      ⟨linkPoints S points, repetitionCoins S (Converse.roundsOf c₀) (openingCoins S.m (Converse.roundsOf c₀) (openingStart S)),
        repetitionCoins S (Converse.roundsOf c₁) (openingCoins S.m (Converse.roundsOf c₁) (openingStart S))⟩
    p₀.zerocheck.finalC = (zcAt S p₀ (Converse.roundsOf c₀)).1.c → p₁.zerocheck.finalC = (zcAt S p₁ (Converse.roundsOf c₁)).1.c →
      Hold r.1 → (∀ q ∈ r.2.1, q.Holds) → r.2.2 = true →
      ∃ extras, st.extraClaims points = .ok extras ∧
        RunsW c₀ (repProg (Setup.ofCircuit st) sch p₀ extras) 0 (openingEnd S.m (openingStart S)) () ∧
        RunsW c₁ (repProg (Setup.ofCircuit st) sch p₁ extras) 0 (openingEnd S.m (openingStart S)) () := by
  intro S r sent₀ sent₁ hr hp hb
  have hr' := hr
  have hp' := hp
  have hb' := hb
  simp only [r, equations, sessionResponse, Bool.and_eq_true] at hr' hp' hb'
  have one := repetition_runs st h wf slots region_bytes hms sch fast p₁ points two size count₁ slices₁
    (same ▸ shape₁) c₁ counts₁ answered₁
  rw [same] at one
  obtain ⟨extras, hx, run₀⟩ := repetition_runs st h wf slots region_bytes hms sch fast p₀ points two
    size count₀ slices₀ shape₀ c₀ counts₀ answered₀ sent₀
    (fun e he => hr' e (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ he))))
    (hp' _ (List.mem_cons_self ..)) (fun e he => hr' e (List.mem_append_left _ (List.mem_append_right _ he))) hb'.1
  obtain ⟨extras', hx', run₁⟩ := one sent₁
    (fun e he => hr' e (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ he))))
    (hp' _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))) (fun e he => hr' e (List.mem_append_right _ he)) hb'.2
  have ex : extras' = extras := Except.ok.inj (hx'.symm.trans hx)
  rw [ex] at run₁
  exact ⟨extras, hx, run₀, run₁⟩

/-- **The decoded proof is well shaped** for the typed check, against a cap: one ring switch slice of 128 numbers a
    claim, and the opening's lists and digests as the run reads them (`Shape`). -/
def Shaped (S : Constraints) (p : _root_.Flock.Proof) (cap : Array ByteArray) : Prop :=
  p.ringSwitches.size = S.claims ∧ (∀ k < S.claims, (p.ringSwitches[k]!).size = 128) ∧ Shape S.m cap p.ligerito

/-- **The coins have the schedule's counts**: the three phases' and the opening's, from round 0. -/
def Counted (st : Stmt) (S : Constraints) (c : Array (Array F128)) : Prop :=
  PhaseCoins st.m st.c.kLog S.claims c 0 ∧ Converse.Answered S.m c (openingStart S)

/-- **The proof repeats the computed c**, which no typed equation reads. -/
def Repeats (S : Constraints) (p : _root_.Flock.Proof) (c : Array (Array F128)) : Prop :=
  p.zerocheck.finalC = (zcAt S p (Converse.roundsOf c)).1.c

/-- **The typed session's check, with the facts it cannot see, makes both deployed repetitions run**: `session_runs`
    with those facts one predicate a kind: both proofs well shaped against one cap, both coin arrays of the schedule's
    counts, both proofs repeating their c. -/
theorem session_accepts (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (p₀ p₁ : _root_.Flock.Proof) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts) (c₀ c₁ : Array (Array F128)) :
    let S := constraintsOf st h wf
    let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S p₀ p₁)
      ⟨linkPoints S points, repetitionCoins S (Converse.roundsOf c₀) (openingCoins S.m (Converse.roundsOf c₀)
        (openingStart S)), repetitionCoins S (Converse.roundsOf c₁) (openingCoins S.m (Converse.roundsOf c₁)
        (openingStart S))⟩
    (Hold r.1 ∧ (∀ q ∈ r.2.1, q.Holds) ∧ r.2.2 = true) →
      (p₁.cap = p₀.cap ∧ Shaped S p₀ p₀.cap ∧ Shaped S p₁ p₀.cap) → (Counted st S c₀ ∧ Counted st S c₁) →
      (Repeats S p₀ c₀ ∧ Repeats S p₁ c₁) →
      ∃ extras, st.extraClaims points = .ok extras ∧
        RunsW c₀ (repProg (Setup.ofCircuit st) sch p₀ extras) 0 (openingEnd S.m (openingStart S)) () ∧
        RunsW c₁ (repProg (Setup.ofCircuit st) sch p₁ extras) 0 (openingEnd S.m (openingStart S)) () := by
  intro S r ⟨hr, hp, hb⟩ ⟨same, ⟨n₀, s₀, sh₀⟩, ⟨n₁, s₁, sh₁⟩⟩ ⟨⟨k₀, a₀⟩, ⟨k₁, a₁⟩⟩ ⟨e₀, e₁⟩
  exact session_runs st h wf slots region_bytes hms sch fast p₀ p₁ same points two size n₀ n₁ s₀ s₁ sh₀ sh₁ c₀ c₁ k₀
    k₁ a₀ a₁ e₀ e₁ hr hp hb

end statement

end Constructions.FlockTyped.Deployed
