module

public import Proofs.Constructions.Flock.Masked.Reading

/-!
# The distribution of the honest run, from its messages at Core's answers

`LawZk` equates two distributions: the honest masked prover's run over its tape, and Core's run against the reading of
the table model's output. `lawZk_of_msgs` reduces it to an equation of the two sessions' messages on Core's answers.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-- A map with fibers of one size sends a uniform draw to a uniform draw. -/
theorem uniform_map_fibers {α β : Type} [Fintype α] [Nonempty α] [Fintype β] [Nonempty β] {f : α → β}
    (hf : Claims.ZKMal.FibersEq f) : (PMF.uniformOfFintype α).map f = PMF.uniformOfFintype β := by
  classical
  have hid : (PMF.uniformOfFintype β).map id = PMF.uniformOfFintype β := PMF.map_id _
  rw [← hid]
  refine uniform_map_eq_of_card fun v => ?_
  have hfib : ∀ b, (Finset.univ.filter fun a => f a = b).card = Nat.card {a // f a = v} := fun b => by
    rw [← hf b v, Nat.card_eq_fintype_card, Fintype.card_subtype]
  have hα : Fintype.card α = Fintype.card β * Nat.card {a // f a = v} := by
    rw [← Fintype.card_congr (Equiv.sigmaFiberEquiv f), Fintype.card_sigma]
    simp only [← Nat.card_eq_fintype_card]
    rw [Finset.sum_congr rfl fun b _ => (hf b v), Finset.sum_const, Finset.card_univ, smul_eq_mul]
    simp only [Nat.card_eq_fintype_card]
  have hone : (Finset.univ.filter fun x : β => id x = v).card = 1 := by
    rw [Finset.card_eq_one]
    exact ⟨v, by ext x; simp⟩
  rw [hfib v, hone, one_mul, hα, mul_comm]

/-- A function of a uniform pair, read through a map of its second coordinate with fibers of one size, has the
distribution of the function at a uniform pair of the map's target. -/
theorem uniform_map_snd {N A B V : Type} [Fintype N] [Nonempty N] [Fintype A] [Nonempty A] [Fintype B] [Nonempty B]
    {g : A → B} (hg : Claims.ZKMal.FibersEq g) (F : N × B → V) (G : N × A → V) (h : ∀ x, G x = F (x.1, g x.2)) :
    (PMF.uniformOfFintype (N × A)).map G = (PMF.uniformOfFintype (N × B)).map F := by
  have e : G = F ∘ Prod.map id g := funext h
  rw [e, ← PMF.map_comp, uniform_map_fibers (Claims.ZKMal.fibersEq_id.prodMap hg)]

variable {s : Setting} {t : _root_.Flock.Stmt} {mPts : ℕ}

/-- The model's table at Core's coins. -/
noncomputable abbrev tabCZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) :=
  (tabZk z.table t).T (czZk s t z.table c)

/-- Core's coins pass the model's checks up to repetition `r`'s phase `p`. -/
abbrev PassesZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2)
    (p : FlockSoundness.ZK.Session.Phase) : Prop :=
  FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r p

/-- The window's cell read as the table model's randomness and hidden salts, at Core's coins `c`. -/
noncomputable def cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    (tabCZ s t y c).tab.Rand × ((tabCZ s t y c).tab.Hid →
      ZkView.Salt) :=
  Claims.ZKMal.tabRand (tabCZ s t y c)
    (Claims.ZKMal.Masked.exeRead (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE y)
      (Claims.ZKMal.Masked.hiEmbOf y.table.sch.levels (Claims.ZKMal.Masked.hi_le y)) cell)

/-- `cellRandZk`'s fibers have one size. -/
theorem fibersEq_cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) : Claims.ZKMal.FibersEq (cellRandZk y c) :=
  (Claims.ZKMal.Masked.fibersEq_exeRead _ _).comp (Claims.ZKMal.fibersEq_tabRand _)

/-- The table model's honest output at Core's coins `c`, the witness `w` and the window's cell. -/
noncomputable def oZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : (tabCZ s t z c).tab.View ⊕ (tabCZ s t z c).tab.Cut :=
  outExe (tabZk z.table t) (czZk s t z.table c) (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2

/-- What the reading's session reads from the model's output. -/
noncomputable def srcZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : ℕ → FlockComplete.TabSrc :=
  srcOf z.table t (czZk s t z.table c) (oZk s t z c w cell)

/-- The reading's session stopped right after round `n`'s send. -/
noncomputable def cutZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) : Session :=
  (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (srcZk s t z c w cell)).go #[]

/-- The witness with its mask slot set to the mask words the honest prover draws from its tape. -/
noncomputable def maskWZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Claims.Flock.Wit :=
  FlockComplete.ZkTables.maskW #[t] w (maskTape cell).mask

/-- The honest prover's session at Core's answers, on the witness with its mask slot the cell's. -/
noncomputable def honRun (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : Session :=
  FlockComplete.sessionSZk sha512 (liveAnswers s c.2) s.spec #[t] (maskWZ t w cell) (maskTape cell)

/-- The masked session sends at most one body per Core round, the link's and each round's, at any answers. -/
def SendsFitZk (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ (A : ℕ → Hash.Msg) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk),
    (FlockComplete.sessionSZk sha512 A s.spec #[t] w ω).2.size ≤ 1 + (rounds s).length

/-- Two sessions' messages at a reply position are the same where the body sent there is, and past the last round their
results. -/
theorem msgsOfRun_congr (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {R S : Session}
    (nonce : ByteArray) {k : ℕ} (hk : s.schedule.turns[k]? = some .reply)
    (hB : ∀ i, ansPos i = k + 1 → R.2[i]? = S.2[i]?)
    (hF : 5 + 2 * (rounds s).length ≤ k → R.1.toOption = S.1.toOption) :
    msgsOfRun s nonce R k = msgsOfRun s nonce S k := by
  have hN := rounds_length (s := s)
  unfold msgsOfRun
  rcases reply_position hp hw hk with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp only [↓reduceIte]
  · simp only [show ¬ ((2 : ℕ) = 0) by decide, ↓reduceIte]
    rw [hB 0 rfl]
  · simp only [show ¬ ((4 : ℕ) = 0) by decide, show ¬ ((4 : ℕ) = 2) by decide, ↓reduceIte]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show 1 + (5 + 2 * j - 5) / 2 = j + 1 by omega, hB (j + 1) (by simp only [ansPos]; omega)]
  all_goals
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    have e := hF (by omega)
    rcases R with ⟨r1, r2⟩
    rcases S with ⟨s1, s2⟩
    dsimp only at e ⊢
    cases r1 <;> cases s1 <;> simp only [Except.toOption, reduceCtorEq, Option.some.injEq] at e ⊢
    subst e
    rfl

/-- The two distributions of `LawZk` are equal where, at every reply position the honest prover has not stopped by, the
honest session's message is the reading's: on a reached history every earlier answer is Core's, and a message reads only
the answers before it. -/
theorem lawZk_of_msgs (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    (z : ZkHidden.ZkTab t)
    (h : ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (nonce : ByteArray) (k : ℕ),
      s.schedule.turns[k]? = some .reply → ¬ StopsAt s t (liveAnswers s c.2) k →
        msgsOfRun s nonce (honRun s t c w cell) k = msgsOfRun s nonce (cutZ s t z c w cell (answerCounts s).length) k) :
    LawZk s t z.table := by
  intro w hwt c
  refine uniform_map_snd (fibersEq_cellRandZk z c) (fun p => viewZk s (replyOf (msgsZkR s t z.table c p.1
    (outExe (tabZk z.table t) (czZk s t z.table c) (witZk z.table t w) p.2.1 p.2.2))) c.1 c.2) _ fun x => ?_
  have e := fold_congr (live s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2)
    (live s (replyOf (msgsZkR s t z.table c x.1 (oZk s t z c w x.2))) c.1 c.2)
    (protocolWith Verity.Flock.Masked.ops s) #[] fun k hk h' hf => ?_
  · show viewZk s _ c.1 c.2 = viewZk s (replyOf (msgsZkR s t z.table c x.1 (oZk s t z c w x.2))) c.1 c.2
    unfold viewZk runAtWith Rounds.RoundList.interact
    rw [e]
  unfold Rounds.RoundList.step Rounds.Round.dispatch
  cases hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) with
  | none => rfl
  | some xs =>
    simp only
    unfold live
    split
    · rfl
    · next hv =>
      obtain ⟨htk, -, hsize, hA⟩ := reached_reply hp hw (fun _ _ _ => ⟨_, rfl⟩) hk hf hd hv
      have key : honestReplyZkR sha512 s t w (windowZk.tape x) h'.size (protocolWith Verity.Flock.Masked.ops s)[k] xs =
          .ok (msgsZkR s t z.table c x.1 (oZk s t z c w x.2) h'.size) := by
        rw [hsize]
        unfold honestReplyZkR msgsZkR honestReplyZk honestReplyWith msgsZk
        by_cases hs : StopsAt s t (liveAnswers s c.2) k
        · rw [ite_eq_left ((stopsAt_congr (t := t) hA).2 hs), ite_eq_left hs]
        rw [ite_eq_right fun h => hs ((stopsAt_congr (t := t) hA).1 h), ite_eq_right hs]
        have hC := causal_masked sha512 s t (maskWZ t w x.2) (maskTape x.2)
        refine congrArg Except.ok ((msgsOfRun_congr hp hw _ htk (fun i hi => hC.sends _ _ i fun j hj => hA j ?_)
          fun hN => congrArg (fun S : Session => S.1.toOption) (hC.whole _ _ fun j hj => hA j ?_)).trans
          (h w hwt c x.2 _ k htk hs))
        · cases i <;> cases j <;> simp only [ansPos] at hi ⊢ <;> omega
        · have := hfit (answers xs) (maskWZ t w x.2) (maskTape x.2)
          cases j <;> simp only [ansPos] <;> omega
      rw [key]
      rfl

/-- A context's session sends at most one body per Core round. -/
theorem CtxZ.sendsFit (hc : CtxZ s t) : SendsFitZk s t := by
  obtain ⟨sch, tPad, hz, h1, h2, hplan⟩ := hc.plan
  have hk6 := hc.wf.1.hk6
  have hsz : s.spec.tables.size = 1 := by rw [hc.spec_eq]; rfl
  intro A w ω
  have hP : FlockComplete.sendsC.P (FlockComplete.sessionPZk (FlockComplete.asksS A)
      (_root_.Flock.Hashes.ofSha512 (Claims.hOf sha512)) s.spec (FlockDeploy.tabsOf #[t])
      (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] w) ω)
      (1 + FlockDeploy.rounds true s.spec #[t]) := by
    have htabs : FlockDeploy.tabsOf #[t] = #[_root_.Flock.Setup.ofCircuit t] := by simp [FlockDeploy.tabsOf]
    rw [FlockComplete.sessionPZk_eq, htabs]
    refine FlockComplete.sendsC_quiet_bind (FlockComplete.schedsPZk_quiet _) fun schs hs => ?_
    obtain ⟨⟨sch', tp⟩, hv, rfl⟩ := FlockComplete.schedsPZk_one hs
    refine FlockComplete.sendsC_quiet_bind (FlockComplete.commitsPZk_quiet _ _ _ _ _) fun cms _ => ?_
    refine FlockComplete.sendsC.mono (FlockComplete.sendsC.bind (FlockComplete.sendsC_link _ _ _) fun c1 =>
      FlockComplete.afterLinkPZk_sends _ _ s.spec t (sch', tp) _ _ _ _ cms c1 hsz) ?_
    obtain ⟨hk0, hL'⟩ := FlockComplete.zkSchedule_shape hv
    simp only [FlockDeploy.rounds, FlockDeploy.repRounds, hv, List.foldl_toArray', List.foldl_cons, List.foldl_nil,
      ↓reduceIte]
    simp only at hk0 hL' ⊢
    omega
  have hle := FlockComplete.sendsC_ran hP (r := (FlockComplete.sessionSZk sha512 A s.spec #[t] w ω).1)
    (l := (FlockComplete.sessionSZk sha512 A s.spec #[t] w ω).2) rfl
  have hR : FlockDeploy.rounds true s.spec #[t] = (rounds s).length := by
    rw [rounds_length, ← repRounds_eq hz hplan]
    simp only [FlockDeploy.rounds, List.foldl_toArray', List.foldl_cons, List.foldl_nil]
    omega
  omega

end FlockArgument.Masked
