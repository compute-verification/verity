import Proofs.Flock.Argument.Masked.Setup
import Proofs.Flock.Argument.Run.Simulate
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Soundness.Discharge.ZkHidden.SoundRuns

/-!
# Core's masked runs are plays of the masked table game

`simulatesZk`. The masked table is a table game of two repetitions (`Reps`, `Run/Simulate.lean`):
`maskedReps` is it at a deployed masked table `y.table` of masked setup's statement, with the cap the root reads as
and the openings the proof files decode to (`opnZ`). `Reps.simulates` makes Core's runs of the masked protocol plays
of its game, and `maskedTable_send` carries them to `maskedTable`, which wraps the one table in a batch of one.

* **`VerifiedZ`**: `Zk.verify` accepts the outcome's proof files with a record that holds the outcome.
  `accepted_verifiedZ`: an accepted masked run is one, from `acceptsWith_out`, `decisionIsZkVerify` and
  `RecordReads` (`recordReads`, which reads the record whatever the profile).
* **`decodesZ`**: the decoder premise (`Refine.Decodes`) at the masked table, from `Zk.verify`'s acceptance:
  each repetition's `verifyRep` run (`zk_verifyRep_ok`), its run of the compiled repetition on the tape its retained
  rounds decode to (`zk_rep_run_plays`, `playsT_of_repRunAt`), and the table's verdict at the two results
  (`zk_table_verdict`), as `ZkHidden.runsZC_liveHU` reads them at the challenger's samples.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockSoundness.Discharge FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden
open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.HiddenExec
open FlockSoundness.Discharge.Exec (capOfRoot)
open FlockSoundness.Game (Msg PlaysT AllInh)
open _root_.Flock (SessionSpec Stmt Setup RunRecord StreamRec MerkleScheme PT_LOCAL)
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

variable {s : Setting} {n : ℕ}

/-- The number of a masked table's extra claims, at any link points. -/
noncomputable abbrev nX (T : TabZK 𝔽 s.spec.mPts) : ℕ :=
  (extraClaims T.S T.ptLocal s.spec.mPts (fun _ _ => (0 : 𝔽))).length

/-- **The masked table as a table game of two repetitions** on the run, at a deployed masked table `y.table` whose
repetitions draw the plan's coins (`PlanAgreesZ`): the compiled `--zk` repetitions, the cap the root reads as, the
openings the two proof files decode to at `y`'s schedule, and the batch of the one table's output. -/
noncomputable def maskedReps
    (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample))
    (hplan : Plan.PlanAgreesZ s y.table) : Reps s (recordWire s.spec.mPts) where
  P := PendZ 𝔽 Dig (List UInt8)
  Cp := Fin 1 → Cap Dig
  Op := OpensZ 𝔽 Dig (List UInt8)
  Out := List (OutZC 𝔽 Dig (List UInt8))
  rep := repZCAt execArith hs512 y.table
  shape pts r := Classical.choice (hplan pts r)
  inh := allInh_repZCAt execArith hs512 y.table
  ne_ret pts b h := by
    unfold repZCAt repZC at h
    cases h
  out caps pend os := [outZC hs512 y.table (caps 0) pend os]
  capOf b := fun _ => capOfRoot b
  opens proofs := opnZ (Setup.ofCircuit y.x.st) y.sch (nX y.table) #[proofs[0]!, proofs[1]!]
  none := default

variable (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample))
  (hplan : Plan.PlanAgreesZ s y.table)

/-- **The masked table is the game of `maskedReps`** after its first message: a batch of one table is that table. -/
theorem maskedTable_send (caps : Fin 1 → Cap Dig) :
    sessAtZ [] [] (tabAfterZC execArith hs512 y.table (caps 0)) =
      .coin (Fin 2 → Fin s.spec.mPts → 𝔽) fun pts =>
        (Game.interleave ((maskedReps y hplan).rep pts 0) ((maskedReps y hplan).rep pts 1)).bind
          ((maskedReps y hplan).tEnd caps) := by
  unfold sessAtZ
  congr 1
  funext pts
  simp only [List.map_nil, List.nil_append, batch, Unambiguity.interleave_ret_right, tabAfterZC, Game.map,
    Verity.Game.bind_assoc]
  rfl

open Classical in
/-- Openings that open nothing verify nowhere. -/
theorem op₀Z_none (cap cap' : Cap Dig) (pend : PendZ 𝔽 Dig (List UInt8) × PendZ 𝔽 Dig (List UInt8)) :
    op₀Z hs512.H hs512.E hs512.Lf y.table cap' (outZC hs512 y.table cap pend default) = fun _ => none := by
  funext p
  unfold op₀Z
  have hnil : ∀ x ∈ opens₀Z y.table.sch (outZC hs512 y.table cap pend default), x.2.1 = [] := by
    intro x hx
    unfold opens₀Z at hx
    rcases List.mem_append.1 hx with hx | hx <;>
    · unfold slotOpensZ at hx
      split at hx
      · simp at hx
      · obtain ⟨pj, -, rfl⟩ := List.mem_map.1 hx
        rfl
  rw [List.filter_eq_nil_iff.2 fun x hx => by
    have := hnil x hx
    intro hd
    have h' := (of_decide_eq_true hd).2
    unfold VerifiedZ at h'
    have hlen := h'.1
    rw [this] at hlen
    have hw : 0 < width₀ y.table := by
      unfold width₀
      have := Nat.two_pow_pos y.table.sch.k0
      omega
    simp only [List.length_nil] at hlen
    omega]
  rfl

/-- **The code's verdict on a live outcome, masked**: `Zk.verify` accepts the outcome's proof files with a record
that holds the outcome. -/
def VerifiedZ (s : Setting) (t : Stmt) (o : LiveOut s.spec.mPts) : Prop :=
  ∃ text sess, _root_.Flock.Record.decode s.spec text = .ok sess ∧ Recorded s.spec sess o ∧
    _root_.Flock.Zk.verify s.spec #[Setup.ofCircuit t] text o.proofs = .ok ()

/-- **An accepted masked run is a verified play**: if Core's run of the masked protocol is accepted, `Zk.verify`
accepts the outcome of the prover's play of the live table at the run's coins. -/
theorem accepted_verifiedZ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s) {t : Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) (dg : ByteArray → ByteArray)
    (w : Wire s.spec.mPts) (hread : RecordReads dg s w) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s)
    (hacc : Accepted s (runAtWith Verity.Flock.Masked.ops s first prover ω)) :
    VerifiedZ s t (Draws.out _ _ (draws dg prover s w first) ω) := by
  obtain ⟨hh, messages, arrived, ok, hout⟩ := acceptsWith_out dg w Verity.Flock.Masked.ops hp hw hacc
  obtain ⟨t', m, text, hsu', whole, written, hv⟩ := decisionIsZkVerify h messages ok
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hsu'.symm.trans hsu))).2
  obtain ⟨-, sess, schs, hsess, -⟩ := zk_verify_ok _ _ _ _ hv
  have hlen := turns_length (s := s)
  have hplace : s.schedule.place 2 0 = 5 + 2 * (rounds s).length := by
    simp [Schedule.place, rounds]
    omega
  rw [hplace, bytesOf_get arrived whole (by omega) (by omega),
    show 5 + 2 * (rounds s).length + 1 = 6 + 2 * (rounds s).length by omega,
    bytesOf_get arrived whole (by omega) (by omega)] at written hv
  rw [hout]
  exact ⟨text, sess, hsess, hread _ messages m _ text sess arrived whole written hsess, hv⟩

/-- The masked table at one sample and registration, as the deployed `--zk` chain indexes its tables. -/
noncomputable abbrev tabOne : Finset (Fin 0) → Unit → TabZK 𝔽 s.spec.mPts := fun _ _ => y.table

/-- **The masked decoder**: `decZ` on the wires of one repetition at the masked table's dimensions and claims. -/
noncomputable abbrev decM : ℕ → ByteArray → List Msg := decAtZ (tabOne y) ∅ ()

open Classical in
/-- **The decoder is right on verified masked outcomes** (`Refine.Decodes` at `maskedReps`): for a setting whose
masked setup's statement is `y`'s, on every outcome `Zk.verify` accepts with a record that holds it, each repetition
runs on the tape its retained rounds decode to, and the table accepts at the two runs' ends, with the cap the root
reads as and the openings the proof files decode to. -/
theorem decodesZ (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) {t : Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) (hy : y.x.st = t) :
    Decodes (maskedReps y hplan).out (VerifiedZ s t) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
      (maskedReps y hplan).opens (decM y) (fun _ => true) (fun _ _ => []) (maskedReps y hplan).capOf
      (maskedReps y hplan).rep := by
  intro o hv
  obtain ⟨text, sess, hsess, ⟨hroot, hsize, hwidth, hpts, hstreams⟩, hver⟩ := hv
  subst hy
  obtain ⟨hst, hspec, -⟩ := masked_setupHidden hT hc hsu
  have hsr : s.spec.retainRounds = true := by
    rw [hspec]
    show y.x.st.tags.retainRounds = true
    rw [HiddenExec.setupHidden_tags hst, zkTags_retainRounds]
    exact hT.retain
  obtain ⟨-, sess', schs, hdecS, -, -, -, -, hall⟩ := zk_verify_ok _ _ _ _ hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hdecS)
  obtain ⟨hs0, c, hz0, hv0, hv1⟩ := hall 0 (by simp)
  change _root_.Flock.Zk.schedule (Setup.ofCircuit y.x.st).wideLeaf (Setup.ofCircuit y.x.st).m = .ok schs[0] at hz0
  change _root_.Flock.Zk.verifyRep s.spec (Setup.ofCircuit y.x.st) schs[0].1 schs[0].2 sess 0 0 _ = .ok c at hv0
  change _root_.Flock.Zk.verifyRep s.spec (Setup.ofCircuit y.x.st) schs[0].1 schs[0].2 sess 0 1 _ = .ok c at hv1
  have hsc : schs[0] = (y.sch, y.tPad) := Except.ok.inj (hz0.symm.trans y.hz)
  rw [hsc] at hv0 hv1
  dsimp only at hv0 hv1
  have hExt := ofCircuit_extra y.x.st y.x.wf.1 y.x.wf.2 sess.points hsize (by rw [y.x.hmPts]; exact hwidth)
  rw [y.x.hmPts, hpts] at hExt
  have hms : (Setup.ofCircuit y.x.st).merkle = MerkleScheme.hm96Sha512 :=
    HiddenExec.setupHidden_hm96 ((zkTags_merkleLeaf _).trans hT.leaf) hst
  have hdl : (Setup.ofCircuit y.x.st).merkle.digestLen = 64 := by rw [hms]; rfl
  have hseam : ZkTabSeam y.table (Setup.ofCircuit y.x.st) y.sch y.tPad := table_seamH y
  have hlay : ZkTabLay y.table (Setup.ofCircuit y.x.st) y.sch := table_layH y
  have hfold : FoldRealizes (Setup.ofCircuit y.x.st).fold y.table.S :=
    ofCircuit_fold y.x.st y.x.wf.1 (regionsOf y.x.st)
  have hExt' : ExtraRealizes (Setup.ofCircuit y.x.st) y.table.S sess.points
      (Model.extraClaims y.table.S y.table.ptLocal s.spec.mPts o.pts) := hExt
  have hwfA := decode_roundsWF hdecS
  have hretA := Exec.decode_allRetained hsr hdecS
  obtain ⟨s₀, ex₀, zp₀, tr₀, hf₀, hex₀, hdz₀, -, hrt₀, hrun₀, hk₀, -, -⟩ := zk_verifyRep_ok _ _ _ _ _ _ _ _ _ hv0
  obtain ⟨s₁, ex₁, zp₁, tr₁, hf₁, hex₁, hdz₁, -, hrt₁, hrun₁, hk₁, -, -⟩ := zk_verifyRep_ok _ _ _ _ _ _ _ _ _ hv1
  have e₁ : ex₁ = ex₀ := Except.ok.inj (hex₁.symm.trans hex₀)
  subst ex₁
  obtain ⟨hlen₀, hcr₀⟩ := hExt' ex₀ hex₀
  have hm₀ : s₀ ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some hf₀)
  have hm₁ : s₁ ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some hf₁)
  obtain ⟨p₀, hpl₀, hrr₀⟩ := zk_rep_run_plays hs512 y.table o.pts 0 (Setup.ofCircuit y.x.st) y.sch y.tPad ex₀ _ zp₀
    s₀.rounds _ tr₀ y.hz hdl hseam hlen₀ hcr₀ hdz₀ hrt₀ (hwfA s₀ hm₀) (hretA s₀ hm₀) hrun₀ hk₀
  obtain ⟨p₁, hpl₁, hrr₁⟩ := zk_rep_run_plays hs512 y.table o.pts 1 (Setup.ofCircuit y.x.st) y.sch y.tPad ex₀ _ zp₁
    s₁.rounds _ tr₁ y.hz hdl hseam hlen₀ hcr₀ hdz₁ hrt₁ (hwfA s₁ hm₁) (hretA s₁ hm₁) hrun₁ hk₁
  obtain ⟨s₀', s₁', zp₀', zp₁', hf₀', hf₁', hd₀', hd₁', -, hall'⟩ :=
    zk_table_verdict (tabOne y) ∅ () o.pts s.spec (Setup.ofCircuit y.x.st) y.sch y.tPad sess 0 _ _ c y.hz hms hseam
      hlay hfold hExt' hwfA hv0 hv1
  have e₂ : s₀' = s₀ := Option.some.inj (hf₀'.symm.trans hf₀)
  subst s₀'
  have e₃ : s₁' = s₁ := Option.some.inj (hf₁'.symm.trans hf₁)
  subst s₁'
  have hshp : shapeZK (Setup.ofCircuit y.x.st) y.sch ex₀ =
      shapeZKn (Setup.ofCircuit y.x.st) y.sch (Model.extraClaims y.table.S y.table.ptLocal s.spec.mPts o.pts).length := by
    rw [← hlen₀]
    rfl
  rw [hshp] at hdz₀ hdz₁
  have e₄ : zp₀' = zp₀ := Except.ok.inj (hd₀'.symm.trans hdz₀)
  subst zp₀'
  have e₅ : zp₁' = zp₁ := Except.ok.inj (hd₁'.symm.trans hdz₁)
  subst zp₁'
  rw [hlen₀] at hpl₀ hpl₁
  have hacc' := hall' (p₀, p₁) hpl₀ hpl₁
  have hnX : nX y.table = ex₀.size := by
    unfold nX
    rw [hlen₀, DecodeZL.extraClaims_length, DecodeZL.extraClaims_length]
  have hdecEq : decM y = decZ (wRestZ (Setup.ofCircuit y.x.st).m (Setup.ofCircuit y.x.st).kLog (2 + ex₀.size)
      (schedOf y.sch) y.tPad (layZ (Setup.ofCircuit y.x.st) y.sch).len) := by
    unfold decM decAtZ
    rw [hseam.hm, hseam.hk, hseam.hsch, hseam.ht, hseam.hnp, ← hnX]
    rfl
  have hr₀ : s₀.rounds.toList = o.rep0 := hstreams 0 s₀ hf₀
  have hr₁ : s₁.rounds.toList = o.rep1 := hstreams 1 s₁ hf₁
  have hopn : (maskedReps y hplan).opens o.proofs = opnZ (Setup.ofCircuit y.x.st) y.sch
      (Model.extraClaims y.table.S y.table.ptLocal s.spec.mPts o.pts).length #[o.proofs[2 * 0]!, o.proofs[2 * 0 + 1]!] := by
    show opnZ _ _ (nX y.table) _ = _
    rw [hnX, hlen₀]
  have hacc : accZ (tabOne y) ∅ () ((maskedReps y hplan).out ((maskedReps y hplan).capOf o.rootB) (p₀, p₁)
      ((maskedReps y hplan).opens o.proofs)) = true := by
    rw [hopn, ← hroot]
    exact hacc'
  obtain ⟨hl₀, hl₁⟩ := accZ_lig hs512 (tabOne y) hacc
  refine ⟨(p₀, p₁), ?_, ?_, (of_decide_eq_true hacc) ⟨0, Nat.zero_lt_one⟩⟩
  · have h := PlaysCoin.playsT_of_repRunAt (repZCAt_spineAt execArith hs512 y.table o.pts 0 hl₀)
      (show PlaysCoin.RepRun _ _ (decM y) o.rep0 [] p₀ by rw [hdecEq, ← hr₀]; exact hrr₀)
    exact h
  · have h := PlaysCoin.playsT_of_repRunAt (repZCAt_spineAt execArith hs512 y.table o.pts 1 hl₁)
      (show PlaysCoin.RepRun _ _ (decM y) o.rep1 [] p₁ by rw [hdecEq, ← hr₁]; exact hrr₁)
    exact h

/-- **Core's masked runs are plays of the masked table game**, as far as its level-0 openings under the strategy's
cap (`Masked.openings`, the read `knowledge_sound_masked_code` takes), at every first message: the masked analogue of
`simulates`, at every deployed masked table of masked setup's statement (every `SampleSetupZKH` whose statement it is)
whose repetitions draw the plan's coins (`PlanAgreesZ`). -/
noncomputable def simulatesZk {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) {t : Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t))
    (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample)) (hy : y.x.st = t)
    (hplan : Plan.PlanAgreesZ s y.table) (first : Message) :
    Simulates (runAtWith Verity.Flock.Masked.ops s first) (Accepted s) (maskedTable execArith hs512 y.table)
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) (openings hs512 y.table) :=
  have hset := settingWith_ok Verity.Flock.Masked.ops h
  have hspec := (masked_setupHidden hT hc hsu).2.1
  have hp : s.schedule.points = 2 := by
    obtain ⟨-, -, -, -, -, -, -, hpts, -, -⟩ := hset
    rw [hpts, hspec]
    rfl
  have hmw : s.schedule.mPts = s.spec.mPts := by
    obtain ⟨-, -, -, -, -, -, -, -, hmw, -⟩ := hset
    exact hmw
  have htab : s.spec.tables = #[s.profile.files.tags.table] := by
    obtain ⟨hst, -, -⟩ := masked_setupHidden hT hc hsu
    rw [hspec]
    show #[t.tags.table] = _
    rw [HiddenExec.setupHidden_tags hst]
    rfl
  let G := maskedReps y hplan
  Simulates.sendCongr (M := Fin 1 → Cap Dig) (k := fun caps => .coin (Fin 2 → Fin s.spec.mPts → 𝔽) fun pts =>
      (Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd caps))
    (k' := fun caps => sessAtZ [] [] (tabAfterZC execArith hs512 y.table (caps 0)))
    (fun caps => (maskedTable_send y hplan caps).symm)
    (rd := fun caps outs => op₀Z hs512.H hs512.E hs512.Lf y.table (caps 0) (outs.getD 0 dfltOutZC))
    (G.simulates Verity.Flock.Masked.ops s.spec.dg (decM y) first
      (fun caps outs => op₀Z hs512.H hs512.E hs512.Lf y.table (caps 0) (outs.getD 0 dfltOutZC)) (fun _ => none) hp hmw
      (fun cap cap' pend => op₀Z_none y (cap 0) (cap' 0) pend)
      (fun P ω hacc => accepted_verifiedZ h hsu s.spec.dg (recordWire s.spec.mPts) (recordReads hgood htab) hp hmw
        P first ω hacc)
      (decodesZ y hplan hT hc hsu hy))

end FlockArgument.Masked
