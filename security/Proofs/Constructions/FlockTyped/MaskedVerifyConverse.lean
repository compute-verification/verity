import Proofs.Constructions.FlockTyped.MaskedVerifyForward
import Proofs.Constructions.FlockTyped.VerifyConverse

/-! **What the new masked verifier accepts, the deployed one accepts** (`verify_of_maskedVerifyBytes`). The typed check
with the tests makes each piece run on every record that fits the stream's coins with some bytes (`masked_runs`), so the
repetition's program runs so; the frames it emits are then the repetition's, which the stream answers, as in the plain
converse. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round SessionSpec MerkleScheme)
open _root_.Flock.RecAlgebra (Fits)
open _root_.Flock.Zk (ZkProof)

/-- `Zk.verifyRep`'s checks, put together. -/
theorem zk_verifyRep_of_checks (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (tPad : ℕ) (sess : RunRecord)
    (i r : ℕ) (bytes : ByteArray) (s : StreamRec) (extras : Array _root_.Flock.Claim) (zp : ZkProof) (t : _root_.Flock.Transcript)
    (found : sess.streams.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r) = some s)
    (hex : st.extra sess.points = .ok extras)
    (dec : _root_.Flock.Zk.decode (shapeZK st sch extras) bytes = .ok zp)
    (par : (zp.proof.params != _root_.Flock.pcsParams st.merkle sch) = false) (root : zp.inner.root.size = 64)
    (run : (Discharge.ZkExec.repProg st sch tPad r extras zp).run
      (_root_.Flock.Transcript.init s.rounds (spec.domain spec.tables[i]! r).toUTF8) = .ok ((), t))
    (hk : t.k = s.rounds.size) (cap : (zp.proof.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[i]!) = true) :
    _root_.Flock.Zk.verifyRep spec st sch tPad sess i r bytes = .ok (zp.proof.cap.foldl (· ++ ·) ByteArray.empty) := by
  have cap' : (zp.proof.cap.foldl (· ++ ·) ByteArray.empty != sess.rootB[i]!) = false := by simp [bne, cap]
  unfold _root_.Flock.Zk.verifyRep
  dsimp only
  rw [found]
  dsimp only
  rw [hex]
  change (_root_.Flock.Zk.decode (shapeZK st sch extras) bytes >>= _) = _
  rw [dec]
  change (if (zp.proof.params != _root_.Flock.pcsParams st.merkle sch) = true then _ else _) = _
  rw [ite_eq_right (by simp [par])]
  change (if (zp.inner.root.size != 64) = true then _ else _) = _
  rw [ite_eq_right (by simp [root])]
  change ((Discharge.ZkExec.repProg st sch tPad r extras zp).run
      (_root_.Flock.Transcript.init s.rounds (spec.domain spec.tables[i]! r).toUTF8) >>= _) = _
  rw [run]
  change (if (t.k != s.rounds.size) = true then _ else _) = _
  rw [ite_eq_right (by simp [hk])]
  change (if (zp.proof.cap.foldl (· ++ ·) ByteArray.empty != sess.rootB[i]!) = true then _ else _) = _
  rw [ite_eq_right (by simp [cap'])]
  rfl

/-! ## The typed checks where the rounds agree -/

section agree
variable (S : Constraints) (points : Array (Array F128)) (zp : ZkProof) (R R' : Array Round)

theorem frontAt_agree (o : HiddenResponse ByteArray F128 F128) (oc oc' : OpeningCoins F128)
    (same : ∀ j, 0 ≤ j → j < switchStart S + S.claims + 1 → (R[j]!).coins = (R'[j]!).coins) :
    frontAt S points zp.proof o oc R = frontAt S points zp.proof o oc' R' := by
  rw [frontAt_opening S points zp.proof o o oc oc' R]
  unfold frontAt repetitionCoins
  rw [zerocheckCoins_agree S R R' 0 fun j lo hi => same j lo (by unfold switchStart; omega),
    lincheckCoins_agree S R R' _ fun j lo hi => same j (by omega) (by unfold switchStart; omega),
    ringSwitchCoins_agree S R R' (0 + 3 + (S.m - 6) + 3 + (S.kLog - 6)) fun j lo hi => same j (by omega) hi]

end agree

theorem hiddenEnd_le {m k : ℕ} (low : 25 ≤ m) (high : m ≤ 35) : k ≤ hiddenEnd m k ∧ hiddenEnd m k = k + hiddenEnd m 0 := by
  unfold hiddenEnd startAt
  interval_cases m <;> simp [levelsAt, firstLanes] <;> omega

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The typed check makes the masked repetition's program run**, over its stream's coins: the front, then the masked
    opening, then the inner check, each on the bytes it frames. -/
theorem masked_runs (front : FrontRun st h wf) (fronts : FrontRuns st h wf)
    (openings : OpeningRuns (constraintsOf st h wf))
    (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (hms : st.merkle = MerkleScheme.hm96Sha512) (narrow : st.wideLeaf = false) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad)) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts) (extras : Array _root_.Flock.Claim)
    (hex : st.extraClaims points = .ok extras) (zp : ZkProof) (cap : Array ByteArray) (hcap : zp.proof.cap = cap) (r : ℕ)
    (hr : r < 2) (s : StreamRec) :
    let S := constraintsOf st h wf
    let κ := s.rounds.map (·.coins)
    MaskedShaped S zp cap → PhaseCoins st.m st.c.kLog S.claims κ 0 →
    HiddenAnswered S.m κ (openingStart S) → (κ[innerStart S]!).size = 1 → (κ[innerStart S + 1]!).size = 10 →
    (κ[innerStart S + 2]!).size = 1 → (κ[innerStart S + 3]!).size = innerQueries → maskedAccepts S points cap zp r s = true →
      RunsW κ (Discharge.ZkExec.repProg (Setup.ofCircuit st) sch tPad r extras zp) 0 (innerStart S + 4) () := by
  intro S κ shaped phases hidden c₀ c₁ c₂ c₃ accepts
  obtain ⟨rs, slices, shape, widths⟩ := shaped
  have m : S.m = st.m := constraintsOf_m st h wf
  obtain ⟨low, high, -⟩ := zk_schedule_seams _ _ _ _ hsch
  have lanes := zkSchedule_lanes low high (narrow ▸ hsch)
  set R := Converse.roundsOf κ with hR
  have start : openingStart S = switchStart S + S.claims + 1 := rfl
  obtain ⟨le, -⟩ := hiddenEnd_le (k := openingStart S) (m := S.m) (by omega) (by omega)
  have ends : innerStart S = hiddenEnd S.m (openingStart S) := rfl
  have b₁ : switchStart S + S.claims + 1 ≤ innerStart S := start ▸ ends ▸ le
  have b₂ : switchStart S + S.claims + 1 ≤ innerStart S + 4 := by omega
  -- the typed check, at the coin array's rounds
  have every : ∀ j : ℕ, (s.rounds[j]!).coins = (R[j]!).coins := coins_roundsOf s.rounds
  set o := hiddenResponse S.m zp.proof.ligerito zp.level0
  set oc := (hiddenCoins S.m R (openingStart S)).opening
  obtain ⟨hf, ⟨hv, bv⟩, hi, bi⟩ := (maskedAccepts_iff S points cap zp r s).1 accepts
  have eF := frontAt_agree S points zp s.rounds R o (hiddenCoins S.m s.rounds (openingStart S)).opening oc fun j _ _ => every j
  have eC := hiddenCoins_agree S.m s.rounds R (openingStart S) every
  have eI := innerCoins_agree s.rounds R (innerStart S) fun j _ _ => every j
  have eV : ∀ b, hiddenAt S cap zp.proof.ligerito zp.level0 r b s.rounds (openingStart S) =
      hiddenAt S cap zp.proof.ligerito zp.level0 r b R (openingStart S) := fun b => by unfold hiddenAt; rw [eC]
  have eW : ∀ rows, innerCheck S zp.inner zp.proof.zerocheck.finalC rows s.rounds (innerStart S) =
      innerCheck S zp.inner zp.proof.zerocheck.finalC rows R (innerStart S) := fun rows => by unfold innerCheck; rw [eI]
  change Hold (frontAt S points zp.proof o _ s.rounds).2.1 at hf
  rw [eF] at hf hv bv hi bi
  rw [eV] at hv bv hi bi
  rw [eW] at hi bi
  set f := frontAt S points zp.proof o oc R with hfdef
  set v := hiddenAt S cap zp.proof.ligerito zp.level0 r f.1 R (openingStart S) with hvdef
  have total : f.1.total = Affine.clear (totalAt S zp.proof R) := (frontAt_total S points zp.proof o oc R).trans (by rw [rsAt_total])
  have basis : f.1.basis = switchBasis packing S (claimsAt S zp.proof points R) (ringSwitchCoins S R (switchStart S)) := by
    rw [(frontAt_batched S points zp.proof o oc R).1]; unfold rsAt; rw [checkRingSwitch_eq]
  have seven : ∀ k < S.claims, (κ[switchStart S + k]!).size = 7 := fun k hk => by
    have := phases.points k hk
    rwa [show 0 + 3 + (st.m - 6) + 3 + (st.c.kLog - 6) + k = switchStart S + k by unfold switchStart; rw [m]; rfl] at this
  obtain ⟨rec, lg, ⟨-, run₂⟩, hlg, hrows⟩ := openings sch tPad _ cap zp.proof.ligerito zp.level0 r _ f.1 κ (by rw [m, ← narrow]; exact hsch) hr seven
    total basis hidden shape hv bv
  obtain ⟨P₂, F₂, hF₂⟩ := run₂ ByteArray.empty
  obtain ⟨F₃, hF₃⟩ := inner_runs S zp.inner zp.proof.zerocheck.finalC (f.2.2 ++ v.1) κ (innerStart S)
    ⟨c₀, by rw [c₁]; rfl, c₂, c₃⟩ widths ⟨hi, bi⟩ P₂
  refine ⟨Nat.zero_le _, fun P => ?_⟩
  obtain ⟨F₁, hF₁⟩ := fronts zp.proof zp.inner.root points extras κ o oc (by omega) slots two size hex phases rs slices hf P
  refine ⟨ByteArray.empty, fun j => if j < openingStart S then F₁ j else if j < innerStart S then F₂ j else F₃ j,
    fun rounds fits record => ?_⟩
  have fit : ∀ {a b : ℕ} {G : ℕ → ByteArray}, b ≤ innerStart S + 4 → (∀ j, a ≤ j → j < b →
      (if j < openingStart S then F₁ j else if j < innerStart S then F₂ j else F₃ j) = G j) → Fits κ G rounds a b :=
    fun hb same j lo hi => by
      obtain ⟨x, hx⟩ := fits j (Nat.zero_le _) (by omega)
      dsimp only at hx
      rw [same j lo hi] at hx
      exact ⟨x, hx⟩
  obtain ⟨⟨rp, T, sws⟩, run₁⟩ := hF₁ rounds (fit (a := 0) (b := openingStart S) (G := F₁) (by omega) fun j _ hj => by rw [ite_eq_left (by omega)]) record
  obtain ⟨-, rows, hT, hsws, -, -, -⟩ := front zp.proof zp.inner.root P rounds points extras o oc rp T sws _ (by omega)
    record two size hex run₁
  have near : ∀ j : ℕ, 0 ≤ j → j < innerStart S + 4 → (rounds[j]!).coins = (R[j]!).coins := fits_agree fits
  obtain ⟨-, -, eA, eB, eS⟩ := phases_agree S zp.proof points rounds R fun j lo hi => near j lo (Nat.lt_of_lt_of_le hi b₂)
  have eF' : frontAt S points zp.proof o oc rounds = f :=
    frontAt_agree S points zp rounds R o oc oc fun j lo hi => near j lo (Nat.lt_of_lt_of_le hi b₂)
  have run₂' := hF₂ rounds (fit (a := openingStart S) (b := innerStart S) (G := F₂) (by omega) fun j lo hj => by
    rw [ite_eq_right (by omega), ite_eq_left (by omega)])
  have hT' : T = totalAt S zp.proof R := hT.trans (by rw [eB, rsAt_total])
  have hsws' : sws = switched S (claimsOf (claimsAt S zp.proof points R)) R (switchStart S) := by rw [hsws, eS]
  have both : RowsAre (frontRows rp zp.proof ++ lg) (f.2.2 ++ v.1) := RowsAre.append (eF' ▸ rows) hrows
  have run₃ := hF₃ rounds (fit (a := innerStart S) (b := innerStart S + 4) (G := F₃) le_rfl fun j lo hj => by rw [ite_eq_right (by omega), ite_eq_right (by omega)]) record _ both
  have lay : _root_.Flock.Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog sch.k0 = layoutOf S := by
    unfold layoutOf; rw [m, lanes]; rfl
  subst hT'
  subst hcap
  refine maskedProg_of (Setup.ofCircuit st) sch tPad r extras zp (by rw [lay]; exact run₁) ?_ (by rw [lay]; exact hlg)
    (by rw [lay]; exact run₃)
  rw [show (Setup.ofCircuit st).merkle = _ from hms, hsws']
  exact run₂'

end statement

end Constructions.FlockTyped.Deployed
