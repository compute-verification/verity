module

public import Proofs.Constructions.Flock.Complete.Conditions
public import Proofs.Constructions.Flock.Direct.SettlesMaskedRun
public import Proofs.Flock.Recursive.Witness
public import evidence.Reference.Flock.Session

/-!
# The masked verifier accepts a returned honest repetition

`rep_accepts`: `Zk.verifyRepWith` accepts the file of a proof the honest repetition returned at good coins, on any
recorded session that holds its rounds, the link points and the committed root: the verifier's program mirrors the
prover's (`Direct.masked_rep_mirrors`). `file_size_le`: that file fits the frame
the executable computes.
-/

@[expose] public section

namespace FlockArgument.Masked

open _root_.Flock Transcript FlockComplete FlockDeploy FlockComplete.ZkTables FlockComplete.JsonRT FlockComplete.Replay
open FlockSoundness.Refine FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge (ZkView.encZk ZkView.Shaped)
open Verity.Flock.Argument (Verifier.masked Verifier.masked_rep Verifier.masked_decode Verifier.repCheck
  Verifier.streamOf Verifier.repName Verifier.shapeOf Verifier.startOf Verifier.consumed Verifier.rootOk)

/-- A satisfying witness satisfies the deployed relation at one table, whatever the inputs `I`, where the statement's
placed matrices are the model's. -/
theorem relS_of_traced {t : _root_.Flock.Stmt} (I : _root_.FlockSoundness.Discharge.Exec.Inputs)
    (hmat : ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val) {w : Claims.Flock.Wit} (hw : Traced t w) :
    ∃ p : Readable.Parsed, p.sts = #[t] ∧ Claims.Flock.RelS (Readable.toReadable Readable.relation p) w := by
  obtain ⟨wf, g1, g2, g3⟩ := hw
  refine ⟨{ I := I, zk := true, draw := none, publicInputs := none, registered := false, sts := #[t] }, rfl, ?_⟩
  rw [Readable.relS_relation]
  intro c hc
  obtain rfl : c = 0 := Nat.lt_one_iff.1 hc
  refine ⟨⟨rfl, rfl, wf.hk6, wf.hk, wf.pin⟩, fun o j => ?_, g2, g3⟩
  have hA : ((Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).A₀ = (stmtOf t wf (regionsOf t)).A₀ :=
    funext fun a => funext fun b => (hmat a b).1
  have hB : ((Readable.Tab.ofStmt t).toModel ⟨wf.hk6, wf.hk, wf.pin⟩).B₀ = (stmtOf t wf (regionsOf t)).B₀ :=
    funext fun a => funext fun b => (hmat a b).2
  have := g1 o j
  rw [← hA, ← hB] at this
  exact this

/-- A masked statement and a satisfying witness's trace are a table of the deployed completeness, for sizes from 25 to
35. -/
theorem tableT_of_traced {tg : Tags} {s : Verity.Flock.Argument.Setting} {t : _root_.Flock.Stmt} (B : Stated tg s t)
    (hpin : HmRow.pinnedCount t.c.metaJ = 0) (h1 : 25 ≤ t.m) (h2 : t.m ≤ 35) {w : Claims.Flock.Wit}
    (hw : Traced t w) : TableT t (traceOf t w.hid.toArray 0) :=
  have hmat := matrices_of B hpin
  have ⟨p, hp, hR⟩ := relS_of_traced (_root_.FlockSoundness.Discharge.Recursion.Witness.toExec s.profile.files) hmat hw
  have wf := FlockSoundness.Discharge.HiddenExec.setupHidden_wf B.hidden
  ⟨h1, h2, B.leaves, B.regions_fit, p, w, hp, hR, rfl, ⟨wf.1, wf.2, hmat⟩, B.slots⟩

section Rep

variable {H : Hash.Msg → Hash.Msg} {st : _root_.Flock.Stmt} {tr : Trace} {ω : TapeZk} {d : ByteArray} {k : ℕ}
  {r : Fin k → Coin} {v : Schedule × ℕ} {cm : Commit} {pts : Array (Array F128)} {e : Array Claim} {rep : ℕ}
  {ic : InnerCommit} {prior : Array (List F128)} {ws : List ℕ} {l l' : Array Hash.Msg} {p : Zk.ZkProof}
  {t' : Transcript}

/-- A returned masked proof has its shape. -/
theorem rep_shaped (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    ZkView.Shaped (shapeZk (Setup.ofCircuit st) v.1 e.size) p := by
  have h := shapeRest H L0.proverShape h64 st tr hT ω 0 d r v cm pts e rep ic hin hx prior ws
  exact h l (p, t') l' hgo

/-- A returned masked repetition's proof opens the committed cap, names the pinned parameters and carries its pads'
root, and it records a masked repetition's rounds, each with its bytes. -/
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

/-- `Zk.verifyRepWith` accepts a returned masked repetition's file: at good coins, on any recorded session whose stream
of this repetition is the prover's rounds, whose link points are `pts` and whose root is the committed one. The
verifier's repetition mirrors the prover's (`masked_rep_mirrors`), so it reads the record's stream to its end. -/
theorem rep_accepts (hT : TableT st tr) (hin : RepIn sha512 st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hrep : rep < 2) (hco : CoinsT st v e r l.size)
    {spec : SessionSpec} (hd : d = (spec.domain spec.tables[0]! rep).toUTF8)
    (hgo : (repT sha512 r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l'))
    {sess : RunRecord} {stream : StreamRec}
    (hfind : sess.streams.find? (·.name == s!"{spec.tables[0]!}/rep{rep}") = some stream)
    (hrounds : stream.rounds = t'.rounds.map (roundRec spec (Claims.hOf sha512))) (hpts : sess.points = pts)
    (hroot : sess.rootB[0]! = flat cm.cap) :
    Zk.verifyRepWith (Hashes.ofSha512 (Claims.hOf sha512) : Hashes V) spec (Setup.ofCircuit st) v.1 v.2 sess 0 rep
      (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p) = .ok (flat cm.cap) := by
  obtain ⟨hcap, hpar, hir, -, bs, -, hrec⟩ := rep_fields out64_sha512 hT hin hrep hgo
  have hdec := FlockSoundness.Discharge.ZkView.decode_encode _ _ (rep_shaped out64_sha512 hT hin hx hgo)
  have hreads : Direct.Reads t'.rounds stream.rounds := by
    intro j ρ h
    obtain ⟨hj, rfl⟩ := Array.getElem?_eq_some_iff.1 h
    obtain ⟨b, -, c, hc, -⟩ := recs_get hrec j (by simpa using hj)
    have hc' : t'.rounds[j].bytes = some c := by simpa using hc
    refine ⟨roundRec spec (Claims.hOf sha512) t'.rounds[j], ?_, rfl, rfl, by simp [roundRec, hc']⟩
    rw [hrounds]
    simp [hj]
  obtain ⟨-, hsync, hrun⟩ := Direct.masked_rep_mirrors hT hin hx hrep hco hgo rfl
  replace hrun := hrun _ hreads
  obtain ⟨red, u₁, h₁, hrun⟩ := Direct.run_bind_ok hrun
  obtain ⟨sw, u₂, h₂, hrun⟩ := Direct.run_bind_ok hrun
  obtain ⟨op, u₃, h₃, h₄⟩ := Direct.run_bind_ok hrun
  set file := ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p with hfile
  have hget : (Array.replicate (rep + 1) file)[rep]! = file := by simp
  have hms : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  rw [Direct.std_sha512, With.zk_verifyRepWith_std _ _ (by rw [hms]; exact named_hm96), ← hget,
    Verifier.masked_rep]
  unfold Verifier.repCheck
  have e₁ : Verifier.streamOf spec rep sess = .ok stream := by
    unfold Verifier.streamOf Verifier.repName
    rw [hfind]
    rfl
  have e₂ : (Setup.ofCircuit st).extra sess.points = .ok e := by rw [hpts]; exact hin.extra
  have e₃ : Verifier.masked.decode (Verifier.shapeOf
      Verifier.masked (Setup.ofCircuit st) v.1 e.size) file = .ok p := by
    rw [Verifier.masked_decode]
    exact hdec
  have e₄ : Verifier.masked.admit (Setup.ofCircuit st) v.1 p = .ok () := by
    have hroot : (p.inner.root.size != 64) = false := by
      rw [hir, innerCommitP_root (hOf_size out64_sha512) _ _ hin.innerCommit]
      rfl
    have hparams : (p.proof.params != pcsParams (Setup.ofCircuit st).merkle v.1) = false := by
      rw [hpar]
      exact FlockVBridge.Family.pcs_bne_self _
    simp only [hroot, hparams]
    rfl
  have hstart : Verifier.startOf spec rep stream = Direct.view stream.rounds
      (Transcript.init #[] d) := by rw [hd]; rfl
  have hk : (t'.k != stream.rounds.size) = false := by
    rw [hsync, hrounds, Array.size_map]
    simp
  have hcapped : (p.proof.cap.foldl (· ++ ·) ByteArray.empty != sess.rootB[0]!) = false := by
    rw [hroot, hcap, bne]
    exact congrArg not (bytes_beq_self _)
  rw [e₁, FlockComplete.ok_bind, e₂, FlockComplete.ok_bind, hget, e₃, FlockComplete.ok_bind, e₄, FlockComplete.ok_bind, hstart]
  simp only [StateT.run]
  rw [h₁, FlockComplete.ok_bind, h₂, FlockComplete.ok_bind, h₃, FlockComplete.ok_bind, h₄]
  change (Verifier.consumed spec rep stream (Direct.view stream.rounds t') >>= fun _ =>
    Verifier.rootOk Verifier.masked spec rep p sess) = _
  simp only [Verifier.consumed, Verifier.rootOk, Direct.view, hk, hcapped]
  rw [← hcap]
  rfl

/-- The inner proof takes at most the bytes the executable counts. -/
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

/-- A returned masked repetition's file takes at most the bytes the executable counts for its shape. -/
theorem file_size_le (h64 : Claims.Out64 H) (hT : TableT st tr) (hin : RepIn H st tr ω 0 v cm pts e rep ic)
    (hx : e.size ≤ 2048) (hgo : (repT H r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    (ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 e.size) p).size ≤
      Verity.Flock.Masked.proofBytes (shapeZk (Setup.ofCircuit st) v.1 e.size) v.2 := by
  obtain ⟨-, -, -, hcap, h1ab, h1c, hrounds, hlr, hzp, hrs, hrs128, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12,
    g13, hsalt, hpath, g14⟩ := rep_shaped h64 hT hin hx hgo
  have hw := wProofZk_size_le (shapeZk (Setup.ofCircuit st) v.1 e.size) p.proof hcap h1ab h1c hrounds hlr hzp hrs
    hrs128 ⟨g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14⟩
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
