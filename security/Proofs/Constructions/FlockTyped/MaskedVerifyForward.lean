module

public import Proofs.Constructions.FlockTyped.MaskedVerifyRounds
public import Proofs.Constructions.FlockTyped.MaskedVerifySession
public import Proofs.Constructions.FlockTyped.DeployedMaskedFrontConverse
public import Proofs.Constructions.FlockTyped.DeployedMaskedOpening
public import Proofs.Constructions.FlockTyped.VerifyForward
public import Proofs.Flock.Soundness.Discharge.ZkExec.Verify
public import Proofs.Flock.Soundness.Discharge.ZkExec.RunsSizes

/-! **What the deployed masked verifier accepts, the typed one accepts** (`maskedVerifyBytes_of_verify`), from the runs
of the front (`front_run`) and of the masked opening (`opening_run`), and the inner argument's `inner_run_iff`. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round SessionSpec MerkleScheme)
open _root_.Flock.Zk (ZkProof)

/-- The typed check of a repetition is the front's clear equations, the opening's and the inner argument's, on the
    front's rows and then the hand-over's. -/
theorem maskedCheckAt_eq (S : Constraints) (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (R : Array Round) :
    let f := frontAt S points zp.proof (hiddenResponse S.m zp.proof.ligerito zp.level0) (hiddenCoins S.m R (openingStart S)).opening R
    let v := hiddenAt S cap zp.proof.ligerito zp.level0 r f.1 R (openingStart S)
    let i := innerCheck S zp.inner zp.proof.zerocheck.finalC (f.2.2 ++ v.1) R (innerStart S)
    maskedCheckAt S points cap zp r R = (f.2.1 ++ v.2.1 ++ i.1, v.2.2 && i.2) := rfl

theorem maskedAccepts_iff (S : Constraints) (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (s : StreamRec) :
    let f := frontAt S points zp.proof (hiddenResponse S.m zp.proof.ligerito zp.level0)
      (hiddenCoins S.m s.rounds (openingStart S)).opening s.rounds
    let v := hiddenAt S cap zp.proof.ligerito zp.level0 r f.1 s.rounds (openingStart S)
    let i := innerCheck S zp.inner zp.proof.zerocheck.finalC (f.2.2 ++ v.1) s.rounds (innerStart S)
    maskedAccepts S points cap zp r s = true ↔
      Hold f.2.1 ∧ (Hold v.2.1 ∧ v.2.2 = true) ∧ Hold i.1 ∧ i.2 = true := by
  intro f v i
  have e : maskedCheckAt S points cap zp r s.rounds = (f.2.1 ++ v.2.1 ++ i.1, v.2.2 && i.2) :=
    maskedCheckAt_eq S points cap zp r s.rounds
  unfold maskedAccepts
  rw [e]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨hv, hi⟩, h⟩
    exact ⟨fun e he => h e (List.mem_append_left _ (List.mem_append_left _ he)),
      ⟨fun e he => h e (List.mem_append_left _ (List.mem_append_right _ he)), hv⟩,
      fun e he => h e (List.mem_append_right _ he), hi⟩
  · rintro ⟨hf, ⟨hv, bv⟩, hi, bi⟩
    exact ⟨⟨bv, bi⟩, fun e he => (List.mem_append.1 he).elim (fun he => (List.mem_append.1 he).elim (hf e) (hv e)) (hi e)⟩

section decode
open FlockSoundness.Discharge.DecodeZL

/-- **A decoded proof's inner proof has what its reader fixes**: a property every inner proof the inner reader yields
    has holds of a decoded proof's. -/
theorem zk_decode_inner {P : _root_.Flock.Zk.InnerProof → Prop} (hP : Post _root_.Flock.Zk.innerReader P)
    {sh : _root_.Flock.Shape} {bytes : ByteArray}
    {zp : ZkProof} (h : _root_.Flock.Zk.decode sh bytes = .ok zp) : P zp.inner := by
  unfold _root_.Flock.Zk.decode at h
  obtain ⟨r', hrun, -⟩ := Flock.Reader.runAll_ok h
  refine (?_ : Post (_root_.Flock.Zk.reader sh) (fun z => P z.inner)) zp ⟨_, _, hrun⟩
  unfold _root_.Flock.Zk.reader
  dsimp only
  refine post_bind_vecBytes fun cap hcap hcapE => ?_
  refine post_bind fun m _ => post_bind fun lir _ => post_bind fun lbs _ => post_bind fun profile _ => ?_
  refine post_bind fun tag _ => ?_
  split
  rotate_left 2
  · exact post_bind_throw
  all_goals
    refine post_bind fun numLanes _ => post_bind fun mh _ => ?_
    refine post_bind_vec fun r1ab hr1ab => post_bind_vec fun r1c hr1c => post_bind_vec fun rounds hrounds => ?_
    refine post_bind fun fa _ => post_bind fun fb _ => post_bind fun fc _ => post_bind fun _ _ => ?_
    refine post_bind_vec fun lr hlr => post_bind_vec fun zp hzp => post_bind fun _ _ => post_bind fun _ _ => ?_
    refine post_bind_switches fun rs hrs hrsE => post_bind fun _ _ => ?_
    refine post_bind_vecBytes fun icap _ _ => post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => ?_
    refine post_bind fun n _ => post_ite (fun _ => post_bind_throw) (fun _ => ?_)
    refine post_bind_caps fun rcaps hrc hrcE => ?_
    refine post_bind fun np _ => post_ite (fun _ => post_bind_throw) (fun _ => ?_)
    refine post_bind fun rproofs _ => post_bind_vec fun yr hyr => ?_
    refine post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => ?_
    refine post_bind_vec fun msgs hmsgs => post_bind_vec fun qn hqn => post_bind_vec fun ood hood => ?_
    refine post_bind fun _ _ => post_bind_vec fun cbn hcbn => post_bind_vec fun con hcon => ?_
    refine post_bind fun _ _ => ?_
    split
    rotate_left 1
    · exact post_bind_throw
    · exact post_bind_throw
    refine post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => ?_
    refine post_bind fun _ _ => post_bind fun inner hinner => ?_
    exact post_pure (hP inner hinner)

/-- **A decoded proof's column salts are 192 bytes each** (`InnerWidths`). -/
theorem zk_decode_salts {sh : _root_.Flock.Shape} {bytes : ByteArray} {zp : ZkProof}
    (h : _root_.Flock.Zk.decode sh bytes = .ok zp) : InnerWidths zp.inner := by
  refine zk_decode_inner (P := fun i => ∀ k < i.salts.size, (i.salts[k]!).size = 192) ?_ h
  unfold _root_.Flock.Zk.innerReader
  refine post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => ?_
  refine post_bind fun _ _ => post_bind fun _ _ => post_bind fun _ _ => ?_
  refine post_bind fun _ _ => post_bind fun salts hs => post_bind fun _ _ => post_pure ?_
  intro k hk
  rw [getElem!_pos salts k hk]
  exact yields_bytes (yields_vecAny hs _ (Array.getElem_mem hk))

end decode

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **One accepted masked repetition passes the typed verifier's tests and its typed check**, against its own cap. -/
theorem masked_repetition_tests (hms : st.merkle = MerkleScheme.hm96Sha512)
    (retain : st.tags.retainRounds = true) (narrow : st.wideLeaf = false) (text : String) (sess : RunRecord)
    (decoded : _root_.Flock.Record.decode st.spec text = .ok sess) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad)) (r : ℕ) (hr : r < 2) (bytes cap : ByteArray)
    (accepts : _root_.Flock.Zk.verifyRep st.spec (Setup.ofCircuit st) sch tPad sess 0 r bytes = .ok cap) :
    let S := constraintsOf st h wf
    ∃ (s : StreamRec) (extras : Array _root_.Flock.Claim) (zp : ZkProof),
      streamOf st sess r = some s ∧ st.extraClaims sess.points = .ok extras ∧
      _root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) sch extras) bytes = .ok zp ∧
      cap = zp.proof.cap.foldl (· ++ ·) ByteArray.empty ∧ capCommitted sess zp.proof = true ∧
      maskedRepetitionPasses st sch S zp.proof.cap zp r s = true ∧
      maskedAccepts S sess.points zp.proof.cap zp r s = true := by
  intro S
  have m : S.m = st.m := constraintsOf_m st h wf
  have kl : S.kLog = st.c.kLog := rfl
  obtain ⟨low, high, -⟩ := zk_schedule_seams _ _ _ _ hsch
  have lanes := zkSchedule_lanes low high (narrow ▸ hsch)
  obtain ⟨s, extras, zp, tr, found, hex, dec, par, rsize, run, hk, hcap, root⟩ := zk_verifyRep_ok _ _ _ _ _ _ _ _ _ accepts
  have hex' : st.extraClaims sess.points = .ok extras := hex
  have mem : s ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found)
  have wfs : RoundsWF s.rounds := decode_roundsWF decoded s mem
  have ret : AllRetained s.rounds := decode_allRetained (spec := st.spec) retain decoded s mem
  have two := (decode_points decoded).1
  have size := (decode_points decoded).2
  obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras hex'
  have claims : 2 + extras.size = S.claims := by rw [count]; rfl
  obtain ⟨rp, T, sws, t₁, rec, t₂, lg, hfront, hopen, hlg, hinner, e⟩ := maskedProg_parts _ sch tPad r extras zp _ _ _ hsch run ret
  have lay : _root_.Flock.Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog sch.k0 = layoutOf S := by
    unfold layoutOf; rw [m, lanes]; rfl
  rw [lay] at hfront hlg hinner
  set o := hiddenResponse S.m zp.proof.ligerito zp.level0
  set oc := (hiddenCoins S.m s.rounds (openingStart S)).opening
  obtain ⟨clear, rows, hT, hsws, seven, r₁, k₁⟩ := front_run st h wf zp.proof zp.inner.root _ s.rounds sess.points extras o oc rp T sws t₁
    (by omega) wfs two size hex' hfront
  obtain ⟨tr₁, tk₁, tp₁⟩ := t₁
  dsimp only at r₁ k₁
  subst r₁ k₁
  have basis := (frontAt_batched S sess.points zp.proof o oc s.rounds).1
  have total := frontAt_total S sess.points zp.proof o oc s.rounds
  have hT := hT.trans (rsAt_total S zp.proof sess.points s.rounds)
  rw [rsAt_total, ← hT] at total
  rw [hsws, show (Setup.ofCircuit st).merkle = _ from hms] at hopen
  obtain ⟨shape, holds, bits, hrows, r₂, k₂⟩ := opening_run S sch tPad T zp.proof.cap zp.proof.ligerito zp.level0 r _ _ s.rounds tp₁ rec t₂
    (by rw [m, ← narrow]; exact hsch) hr wfs seven total (by rw [basis]; unfold rsAt; rw [checkRingSwitch_eq]) hopen
  obtain ⟨tr₂, tk₂, tp₂⟩ := t₂
  dsimp only at r₂ k₂
  subst r₂ k₂
  have both := rows.append (hrows lg hlg)
  have widths : InnerWidths zp.inner := zk_decode_salts dec
  obtain ⟨-, -, ih, ib⟩ := (inner_run_iff S _ _ _ _ both _ _ wfs widths).mp hinner
  have sizes := (zk_decode_sizes _ _ _ dec).1
  have rs : zp.proof.ringSwitches.size = S.claims := sizes.rs.trans claims
  refine ⟨s, extras, zp, found, hex', dec, hcap, ?_, ?_, ?_⟩
  · unfold capCommitted; rw [← hcap, root]; exact beq_self_eq_true (sess.rootB[0]!).data
  · unfold maskedRepetitionPasses
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨⟨⟨?_, by simp [rootSized, rsize]⟩, rs, fun k hk => ?_, shape, widths⟩, ?_⟩
    · unfold paramsPinned; rw [show (zp.proof.params != _root_.Flock.pcsParams st.merkle sch) = false from par]; rfl
    · rw [getElem!_pos _ k (by omega)]; exact sizes.rsEach _ (Array.getElem_mem _)
    · rw [claims, hT] at e
      unfold maskedFramed
      dsimp only
      set fs := maskedFrames st sch S zp r s.rounds with hfs
      have e' : Emitted ⟨s.rounds, 0, ByteArray.empty⟩ tr fs := e
      have len : (chunks fs).1.length = s.rounds.size := by have := e'.k; simp only [Nat.zero_add] at this; omega
      obtain ⟨sl, ss⟩ := emitted_sizes e' wfs (by simp [len])
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range]
      refine ⟨⟨List.ext_getElem (by simp [coinsOf, sl, len]) fun i h₁ h₂ => ?_, len⟩, fun j hj => ?_⟩
      · have hi : i < s.rounds.size := by simpa [coinsOf] using h₁
        have := ss i (by omega)
        simp only [Nat.zero_add] at this
        rw [getElem!_pos _ i hi, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h₂] at this
        simpa [coinsOf] using this
      · have := e'.ret j (by rw [len]; exact hj)
        simp only [Nat.zero_add] at this
        have em : (if j = 0 then ByteArray.empty.data.toList else []) = [] := by split <;> rfl
        rw [em, List.nil_append] at this
        exact decide_eq_true (answers_of_retains this)
  · exact (maskedAccepts_iff S sess.points zp.proof.cap zp r s).2 ⟨clear, ⟨holds, bits⟩, ih, ib⟩

/-- **The typed masked verifier accepts what the deployed one accepts.** -/
theorem maskedVerifyBytes_of_verify (hms : st.merkle = MerkleScheme.hm96Sha512)
    (retain : st.tags.retainRounds = true) (narrow : st.wideLeaf = false) (text : String) (proofs : Array ByteArray)
    (accepts : _root_.Flock.Zk.verify st.spec #[Setup.ofCircuit st] text proofs = .ok ()) :
    maskedVerifyBytes st h wf text proofs = true := by
  obtain ⟨ht, tree, sess, sch, tPad, c, hd, hsch, hp, hn, hs, ha, hh, h0, h1⟩ := (zk_verify_one_iff _ _ _ _).1 accepts
  obtain ⟨s₀, extras, p₀, f₀, hex, d₀, c₀, cap₀, pass₀, typed₀⟩ :=
    masked_repetition_tests st h wf hms retain narrow text sess hd sch tPad hsch 0 (by omega) _ _ h0
  obtain ⟨s₁, extras', p₁, f₁, hex', d₁, c₁, -, pass₁, typed₁⟩ :=
    masked_repetition_tests st h wf hms retain narrow text sess hd sch tPad hsch 1 (by omega) _ _ h1
  obtain rfl : extras' = extras := Except.ok.inj (hex'.symm.trans hex)
  have same : p₁.proof.cap = p₀.proof.cap := by
    have len : ∀ (p : ZkProof) (i : ℕ), _root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) sch extras') proofs[i]! = .ok p →
        p.proof.cap.size = 2 ^ (sch.levels.getD 0 default).cap ∧ ∀ e ∈ p.proof.cap.toList, e.size = 64 := fun p i dec => by
      have sizes := (zk_decode_sizes _ _ _ dec).1
      refine ⟨sizes.cap, fun e he => ?_⟩
      have := sizes.capEach e (Array.mem_toList_iff.1 he)
      rw [this]
      show st.merkle.digestLen = 64
      rw [hms]; rfl
    obtain ⟨n₀, w₀⟩ := len p₀ 0 d₀
    obtain ⟨n₁, w₁⟩ := len p₁ 1 d₁
    apply Array.ext'
    refine entries_eq_of_flat _ _ w₁ w₀ (by simp [n₀, n₁]) ?_
    have e := congrArg (fun b : ByteArray => b.data.toList) (c₁.symm.trans c₀)
    simp only [← Array.foldl_toList, flat_data] at e
    simpa using e
  have dec : maskedDecode st text proofs = some ⟨sess, sch, tPad, extras', s₀, s₁, p₀, p₁⟩ := by
    have hsch₀ : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad) := hsch
    simp only [maskedDecode, hd, hsch₀, hex, f₀, f₁, d₀, d₁, Except.toOption, bind, Option.bind, pure]
  unfold maskedVerifyBytes
  rw [dec]
  dsimp only
  rw [same] at pass₁ typed₁
  simp only [Bool.and_eq_true]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨by simp [oneTable, ht], tree⟩, publics_of_forIn hp⟩, by unfold proofsHashed; rw [ha, hh]; simp [hn, hs]⟩,
    pass₀⟩, cap₀⟩, pass₁⟩, decide_eq_true same⟩, typed₀⟩, typed₁⟩

end statement

end Constructions.FlockTyped.Deployed
