import Proofs.Flock.Argument.Complete.Conditions
import Proofs.Flock.Recursive.Witness
import evidence.Reference.Flock.Session
import Proofs.Flock.Claims.Complete.ZkTables.Accepts

/-!
# The masked verifier accepts a returned honest repetition

From the deployed masked completeness's table-level theorems (`FlockComplete.ZkTables`), at one table and its trace
(`TableT`), at any session, coins and link points:

* `tableT_of_traced`: a statement in either mode's scope with a schedule and a witness that satisfies it is such a table.
* `rep_shaped`, `rep_fields`: the returned proof's shape, its cap, parameters and pads' root.
* `rep_accepts`: `Zk.verifyRepWith` accepts the returned proof's file, at any recorded session that holds the
  repetition's rounds, the link points and the committed root.
* `file_size_le`: the file is at most the frame the executable computes for it (`Masked.proofBytes`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open _root_.Flock Transcript FlockComplete FlockDeploy FlockComplete.ZkTables FlockComplete.JsonRT FlockComplete.Replay
open FlockSoundness.Refine FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge (ZkView.encZk ZkView.Shaped)

/-! ## The table -/

/-- The statement's placed matrices are the model's, in either mode. -/
theorem matrices_of {tg : Tags} {s : Verity.Flock.Argument.Setting} {t : _root_.Flock.Stmt} (B : Stated tg s t)
    (hpin : HmRow.pinnedCount t.c.metaJ = 0) :
    ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val := by
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden
  have hC := FlockSoundness.Discharge.Hidden.committed_of_commit S.parse
  have hW := hC.netWidths B.tags.untyped
  have hK := hC.netKinds B.tags.untyped
  have L := FlockSoundness.Discharge.Hidden.hidden_layout' B.tags.untyped B.hidden hpin
  exact fun a b => ⟨FlockSoundness.Discharge.Integrate.placedA_eqW hW hK L S.leaf a b,
    FlockSoundness.Discharge.Integrate.placedB_eqW hW hK L S.leaf a b⟩

/-- **A masked statement and a satisfying witness's trace are a table of the deployed completeness**: at `m` from 25 to
35, a witness that satisfies the statement (`Traced`) satisfies the parsed statement of this table alone. -/
theorem tableT_of_traced {tg : Tags} {s : Verity.Flock.Argument.Setting} {t : _root_.Flock.Stmt} (B : Stated tg s t)
    (hpin : HmRow.pinnedCount t.c.metaJ = 0) (h1 : 25 ≤ t.m) (h2 : t.m ≤ 35) {w : Claims.Flock.Wit}
    (hw : Traced t w) : TableT t (traceOf t w.hid.toArray 0) := by
  obtain ⟨wf, h⟩ := hw
  have hmat := matrices_of B hpin
  let p : Readable.Parsed := { I := _root_.FlockSoundness.Discharge.Recursion.Witness.toExec s.profile.files, zk := true, draw := none, publicInputs := none, registered := false, sts := #[t] }
  refine ⟨h1, h2, B.leaves, B.regions_fit, p, w, rfl, ?_, rfl,
    ⟨wf, (FlockSoundness.Discharge.HiddenExec.setupHidden_wf B.hidden).2, hmat⟩, B.slots⟩
  rw [Readable.relS_relation]
  intro c hc
  obtain rfl : c = 0 := by
    have : p.sts.size = 1 := rfl
    omega
  refine ⟨⟨rfl, rfl, wf.hk6, wf.hk, wf.pin⟩, ?_⟩
  obtain ⟨g1, g2, g3⟩ := h
  have hA : ((Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).A₀ = (stmtOf t wf (regionsOf t)).A₀ :=
    funext fun a => funext fun b => (hmat a b).1
  have hB : ((Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).B₀ = (stmtOf t wf (regionsOf t)).B₀ :=
    funext fun a => funext fun b => (hmat a b).2
  refine ⟨fun o j => ?_, g2, g3⟩
  have := g1 o j
  rw [← hA, ← hB] at this
  exact this

/-! ## A returned repetition -/

section Rep

variable {H : Hash.Msg → Hash.Msg} {st : _root_.Flock.Stmt} {tr : Trace} {ω : TapeZk} {d : ByteArray} {k : ℕ}
  {r : Fin k → Coin} {v : Schedule × ℕ} {cm : Commit} {pts : Array (Array F128)} {e : Array Claim} {rep : ℕ}
  {ic : InnerCommit} {prior : Array (List F128)} {ws : List ℕ} {l l' : Array Hash.Msg} {p : Zk.ZkProof}
  {t' : Transcript}

/-- **A returned masked proof has its shape.** -/
theorem rep_shaped (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    ZkView.Shaped (shapeZk (Setup.ofCircuit st) v.1 e.size) p := by
  have h := shapeRest H L0.proverShape h64 st tr hT ω 0 d r v cm pts e rep ic hin hx prior ws
  exact h l (p, t') l' hgo

/-- **A returned masked repetition's proof opens the committed cap, names the pinned parameters and carries its pads'
root**, and it records a masked repetition's rounds, each with its bytes. -/
theorem rep_fields (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hrep : rep < 2) (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    p.proof.cap = cm.cap ∧ p.proof.params = pcsParams (Setup.ofCircuit st).merkle v.1 ∧ p.inner.root = ic.root ∧
      t'.rounds.size = repRoundsT st v e ∧
      ∃ bs, l'.toList = l.toList ++ bs ∧
        Recs (fun j => (Claims.coinSeq r j).bytes) l.size t'.rounds.toList bs := by
  obtain ⟨h1, h2, h3⟩ := Ret.go (repPZk_fields _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) hgo
  have h4 := Ret.go ((runsRest H L0.proverRuns L0.lanes L0.verifier h64 st tr hT ω 0 d r v cm pts e rep ic hin
    hrep).2 prior ws) hgo
  have hgo' := hgo
  unfold repT at hgo'
  obtain ⟨rs, bs, hrs, hl, hrec⟩ := repPZk_rec (fun j => (Claims.coinSeq r j).bytes) (Claims.hOf H) _ _ _ _ _ _ _
    _ _ _ _ _ _ _ _ _ _ _ l p t' l' hgo'
  have hR : t'.rounds.toList = rs := by simpa [Transcript.init] using hrs
  exact ⟨h1, h2, h3, h4, bs, hl, hR ▸ hrec⟩

/-- **`Zk.verifyRepWith` accepts a returned masked repetition's file**: at good coins, at any recorded session `sess`
whose stream of this repetition is the prover's rounds, whose link points are `pts` and whose root is the committed one. -/
theorem rep_accepts (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hrep : rep < 2) (hl : 0 < l.size) (hco : CoinsT st v e r l.size)
    {spec : SessionSpec} (hd : d = (spec.domain spec.tables[0]! rep).toUTF8)
    (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l'))
    {sess : RunRecord} {stream : StreamRec}
    (hfind : sess.streams.find? (·.name == s!"{spec.tables[0]!}/rep{rep}") = some stream)
    (hrounds : stream.rounds = t'.rounds.map (roundRec spec (Claims.hOf H))) (hpts : sess.points = pts)
    (hroot : sess.rootB[0]! = flat cm.cap) :
    Zk.verifyRepWith (Hashes.ofSha512 (Claims.hOf H) : Hashes V) spec (Setup.ofCircuit st) v.1 v.2 sess 0 rep
      (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p) = .ok (flat cm.cap) := by
  obtain ⟨hcap, hpar, hir, hsize, bs, -, hrec⟩ := rep_fields h64 hT hin hrep hgo
  have hS := rep_shaped h64 hT hin hx hgo
  have hdec := FlockSoundness.Discharge.ZkView.decode_encode _ _ hS
  obtain ⟨w, hwf, hrw, hmat, hsat, htr, -, -⟩ := hT.model
  have hm : 14 ≤ (Setup.ofCircuit st).m := by have := hT.1; show 14 ≤ st.m; omega
  -- the recorded rounds carry the prover's
  have hbytes : ∀ j (hj : j < t'.rounds.size), ∃ c, t'.rounds[j].bytes = some c := fun j hj => by
    obtain ⟨b, -, c, hc, -⟩ := recs_get hrec j (by simpa using hj)
    exact ⟨c, by simpa using hc⟩
  have hcar : ∀ j (hj : j < t'.rounds.size), Carries stream.rounds j t'.rounds[j] := fun j hj => by
    obtain ⟨c, hc⟩ := hbytes j hj
    refine ⟨roundRec spec (Claims.hOf H) t'.rounds[j], ?_, rfl, rfl, by simp [roundRec, hc]⟩
    rw [hrounds]
    simp [hj]
  have hAg : Agrees stream.rounds t'.rounds 0 := fun j hj _ => hcar j hj
  -- the replay
  have hgo' := hgo
  unfold repT at hgo'
  obtain ⟨R, rp₀, t₁₀, hre, C, hC⟩ := Ret.go (repPZk_replay _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) hgo'
  rw [← With.zk_replayWith_std] at hre
  have hcarry : Carry (Transcript.init R d) (Transcript.init stream.rounds d) := by
    refine ⟨rfl, rfl, fun j hj => ?_⟩
    change j < R.size at hj
    have hj' : j < t'.rounds.size := by rw [hC, Array.size_append]; omega
    have hRj : R[j] = t'.rounds[j] := by
      have h1 : t'.rounds[j]? = R[j]? := by rw [hC, Array.getElem?_append_left hj]
      rw [Array.getElem?_eq_getElem hj', Array.getElem?_eq_getElem hj] at h1
      exact (Option.some.inj h1).symm
    obtain ⟨c, hc⟩ := hbytes j hj'
    change R[j].bytes.isSome = true ∧ Carries stream.rounds j R[j]
    rw [hRj]
    exact ⟨by rw [hc]; rfl, hcar j hj'⟩
  obtain ⟨u₁, hY, -⟩ := replayWith_xfer With.std (Hashes.ofSha512 (Claims.hOf H) : Hashes V) _ _ _ _ _ _ _ _ hcarry hre
  rw [← hir] at hY
  -- the ring switch
  obtain ⟨ht₁, hcl⟩ := replayWith_ret (Hashes.ofSha512 (Claims.hOf H) : Hashes V) (Setup.ofCircuit st) hm
    (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0) p.proof p.inner.root stream.rounds 0 _
    _ _ hY
  obtain ⟨full, hsw, hpre⟩ := repPZk_rs (hm := hm) (h := hgo')
  have hex : val (st.extraClaims pts) = e := by
    have h : st.extraClaims pts = .ok e := hin.extra
    rw [h]
    rfl
  have hX : ∀ j < e.size, dot (wOf e[j]!) (switchVec tr e[j]!) = e[j]!.value := by
    intro j hj
    have key := claims_switch st hwf hrw (by have := hT.1; omega) _ hsat tr (by rw [htr]; exact (trace_bits st hwf hmat w).1)
      (Zc.coinsAt (fun j => (Claims.coinSeq r j).bytes) 0) (Lc.coinsAt (fun j => (Claims.coinSeq r j).bytes) 0 0) pts
      (fun a ha => hin.points a (Array.mem_toList_iff.1 ha))
    rw [hex] at key
    rw [getElem!_pos _ j hj]
    exact key _ (Array.mem_append.2 (Or.inr (Array.getElem_mem hj)))
  obtain ⟨sw, hW⟩ := rs_of (hs := (Hashes.ofSha512 (Claims.hOf H) : Hashes V)) (st := Setup.ofCircuit st) (hk := rfl)
    (h₀ := rfl) (hs₀ := rfl) (hR := hAg.of_prefix hpre) (hcl := hcl) (hsw := hsw) (hX := hX)
  rw [← ht₁] at hW
  -- Ligerito, the lane constraints and the inner proof
  obtain ⟨lg, hG⟩ := ligeritoRest H L0.verifier h64 st tr hT ω 0 d r v cm pts e rep ic hin hrep prior ws l p t' l' hl
    hco hgo _ hAg _ hY _ hW
  obtain ⟨ho, hch⟩ := zkLigeritoWith_rec _ _ _ _ _ _ _ _ (t' := lg.2) (rc := lg.1) hG
  have hmsg := (zk_decode_sizes _ _ _ hdec).1.messages
  obtain ⟨lanes, hL⟩ := ligeritoConstraints_ok
    (lay := Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0) (lg := p.proof.ligerito)
    (msgs := p.level0) ho hch (by simp only [Zk.PadLayout.new, shapeZk] at hmsg ⊢; omega)
  obtain ⟨u, hN⟩ := innerRest H L0.verifier h64 st tr hT ω 0 d r v cm pts e rep ic hin hrep prior ws l p t' l' hl
    hco hgo _ hAg _ hY _ hW _ hG _ hL
  -- every round is consumed
  have hK : (u.2.k != stream.rounds.size) = false := by
    obtain ⟨h25, -, hsm, hk0, -, hdim, hlv, -, -⟩ := zk_schedule_seams _ st.m v.1 v.2 hin.schedule
    obtain ⟨hn7, h2, -⟩ := hdim
    obtain ⟨-, hk₁⟩ := replayWith_rounds _ hm hY
    obtain ⟨-, hk₂⟩ := ringSwitchWith_rounds _ (t' := sw.2) (out := sw.1) (by simp [ringClaimsZk]) hW
    obtain ⟨-, hk₃⟩ := zkLigeritoWith_rounds _ _ v.1 _ _ _ _ _ (t' := lg.2) (rc := lg.1)
      (by omega) hk0 h2 (fun i hi => (hlv i hi).q_ne_zero) hG
    obtain ⟨-, hk₄⟩ := verifyInnerWith_rounds _ (t' := u.2) (u := u.1) hN
    rw [bne_eq_false_iff_eq, hk₄, hk₃, hk₂, hk₁, hrounds, Array.size_map, hsize]
    simp [ringClaimsZk, Transcript.init, Setup.ofCircuit, repRoundsT]
  rw [← hcap]
  refine zk_verifyRepWith_ok _ spec (Setup.ofCircuit st) v.1 v.2 sess 0 rep _ hfind (by rw [hpts]; exact hin.extra)
    hdec ?_ ?_ (by rw [← hd]; exact hY) hW hG hL hN hK ?_
  · rw [hpar]
    exact FlockVBridge.Family.pcs_bne_self _
  · rw [hir, innerCommitP_root (hOf_size h64) _ _ hin.innerCommit]
    rfl
  · rw [hroot, hcap, bne, bytes_beq_self]
    rfl

/-! ## The file's length -/

/-- **The inner proof's bytes** are the ones the executable counts (`Masked.innerBytes`). -/
theorem inner_size_le (h64 : ∀ b, (Claims.hOf H b).size = 64) (lay : Zk.PadLayout) {ic : InnerCommit}
    (hic : innerCommitP (Hashes.ofSha512 (Claims.hOf H) : Hashes V) (padsOf ω 0 rep lay) (ω.innerSalt 0 rep) = .ok ic)
    (cons : Array (String × Zk.Lin)) (cs : InZ.Challenges)
    (hsalt : ∀ x ∈ (InZ.proof lay (padsOf ω 0 rep lay) cons (Claims.hOf H) ic cs).salts, x.size = 192)
    (hpath : ∀ q ∈ (InZ.proof lay (padsOf ω 0 rep lay) cons (Claims.hOf H) ic cs).paths, ∀ x ∈ q, x.size = 64) :
    (FlockSoundness.Discharge.ZkView.wInner (InZ.proof lay (padsOf ω 0 rep lay) cons (Claims.hOf H) ic cs)).size ≤
      Verity.Flock.Masked.innerBytes lay.len := by
  have htree := innerCommitP_tree hic
  rw [padsOf_symbols] at htree
  have hch := htree.ch
  refine le_trans (wInner_size_le _ (nY := lay.len + Zk.K_PAD)
    (nD := Nat.log2 ((lay.len + Zk.K_PAD).nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE))
    (innerCommitP_root h64 _ _ hic) (tcOf_size h64 _ _) (padsOf_tauSalt_size ω 0 rep lay) ?_ ?_ ?_ hsalt ?_
    (fun q hq => ?_) hpath) ?_
  · show (InZ.y (padsOf ω 0 rep lay) cs).size ≤ _
    simp only [InZ.y, Array.size_map, Array.size_range, padsOf_symbols]
    exact le_refl _
  · simp [InZ.proof, InZ.qs, Zk.Q]
  · simp [InZ.proof, InZ.qs, Zk.Q]
  · simp [InZ.proof, InZ.qs, Zk.Q]
  · obtain ⟨j, -, rfl⟩ := Array.mem_map.1 hq
    simp [hch]
  · unfold Verity.Flock.Masked.innerBytes
    simp only [Zk.Q, Zk.TAU_SALT_BYTES]
    omega

/-- **A returned masked repetition's file is at most the bytes the executable counts** for its shape
(`Masked.proofBytes`): the commitment and the masked PIOP (`wProofZk_size_le`), level 0's hiding messages
(`wLevel0_size`) and the inner proof (`inner_size_le`). -/
theorem file_size_le (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p).size ≤
      Verity.Flock.Masked.proofBytes (shapeZk (Setup.ofCircuit st) v.1 e.size) v.2 := by
  obtain ⟨-, -, -, hcap, h1ab, h1c, hrounds, hlr, hzp, hrs, hrs128, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12,
    g13, hsalt, hpath, g14⟩ := rep_shaped h64 hT hin hx hgo
  have hw := wProofZk_size_le (shapeZk (Setup.ofCircuit st) v.1 e.size) p.proof hcap h1ab h1c hrounds hlr hzp hrs
    hrs128 ⟨g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14⟩
  -- the padding coefficients and the inner proof, in closed form
  have h25 := hT.1
  have h35 := hT.2.1
  have hmerk : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  have hm14 : 14 ≤ (Setup.ofCircuit st).m := by show 14 ≤ st.m; omega
  have hn : v.1.n = st.m - 7 := zkSchedule_n hin.schedule
  have hgo' := hgo
  unfold repT at hgo'
  obtain ⟨full, lL, lg, zl, rec, tI, lI, rp, x, lgc, -, -, hlg, -, -, hinn, -, hzl⟩ :=
    repPZk_split _ (Claims.hOf H) (Setup.ofCircuit st) v.1 v.2 rep d tr _ cm e _ ic (ω.extra 0) (ω.lanePad 0)
      (ω.salt 0 rep) (ω.nonce 0 rep) prior ws hm14 _ l hgo'
  have hcm := hin.commit
  rw [hmerk] at hcm hlg
  have hH : (shapeZk (Setup.ofCircuit st) v.1 e.size).hashLen = 64 := by
    show (Setup.ofCircuit st).merkle.digestLen = 64
    rw [hmerk]
    rfl
  have hSl : (shapeZk (Setup.ofCircuit st) v.1 e.size).saltLen = some 192 := by
    show (if (Setup.ofCircuit st).merkle.saltBytes = 0 then none else some (Setup.ofCircuit st).merkle.saltBytes) =
      some 192
    rw [hmerk]
    rfl
  have htb : (packed tr (Setup.ofCircuit st).m).size = 2 ^ v.1.n := by simp [packed, hn]; rfl
  obtain ⟨-, hyb⟩ := L0.proverShape (Setup.ofCircuit st).wideLeaf _ (Claims.hOf H) (Setup.ofCircuit st).m v
    (shapeZk (Setup.ofCircuit st) v.1 e.size) _ cm _ _ _ _ rep (ω.extra 0) (ω.lanePad 0) (ω.salt 0 0 0) (ω.salt 0 rep)
    (ω.nonce 0 rep) _ tI lL lI lg zl rec (hOf_size h64) h25 h35 hin.schedule rfl (by rw [hH]; rfl) (by rw [hSl]; rfl)
    htb (by simp [basisVals, hn]; rfl) hcm hlg
  obtain ⟨-, -, hpi, -⟩ := innerP_ret _ (Claims.hOf H) _ _ ic _ _ tI lI hinn
  have hl0 := wLevel0_size p.level0
  rw [show p.level0.ybar.size = v.2 by rw [hzl]; exact hyb] at hl0
  rw [hpi] at hsalt hpath
  have hi := inner_size_le (hOf_size h64) _ hin.innerCommit _ _ hsalt hpath
  rw [← hpi] at hi
  unfold ZkView.encZk Verity.Flock.Masked.proofBytes
  rw [ByteArray.size_append, ByteArray.size_append, hl0, FlockArgument.proofBytes_eq]
  simp only [schedPartZk] at hw
  simp only [FlockVBridge.Family.fileBound, Zk.EXTRA_LANES]
  change _ ≤ Verity.Flock.Masked.innerBytes (Zk.PadLayout.new (shapeZk (Setup.ofCircuit st) v.1 e.size).m
    (shapeZk (Setup.ofCircuit st) v.1 e.size).kLog (shapeZk (Setup.ofCircuit st) v.1 e.size).sched.k0).len at hi
  omega

end Rep

end FlockArgument.Masked
