import Proofs.Flock.Argument.Masked.Reading

/-!
# The distribution of the honest run, from its messages at Core's answers

`LawZk` equates two distributions: the honest masked prover's run over its tape, and Core's run against the reading of
the table model's output. This file reduces it to `PointFull`, an equation of messages at each reply position on Core's
answers: `lawZk_of_point`, `pointAt_of_run`, `pointRunAt_of_ans`, `pointAnsAt_of_full`.
-/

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

/-- The window's cell read as the table model's randomness and hidden salts, at Core's coins `c`. -/
noncomputable def cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk y.table t).T (czZk s t y.table c)).tab.Rand × (((tabZk y.table t).T (czZk s t y.table c)).tab.Hid →
      ZkView.Salt) :=
  Claims.ZKMal.tabRand ((tabZk y.table t).T (czZk s t y.table c))
    (Claims.ZKMal.Masked.exeRead (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE y)
      (Claims.ZKMal.Masked.hiEmbOf y.table.sch.levels (Claims.ZKMal.Masked.hi_le y)) cell)

/-- `cellRandZk`'s fibers have one size. -/
theorem fibersEq_cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) :
    Claims.ZKMal.FibersEq (cellRandZk y c) :=
  (Claims.ZKMal.Masked.fibersEq_exeRead _ _).comp (Claims.ZKMal.fibersEq_tabRand _)

/-- At every satisfying witness, coin vector and tape, Core's run against the honest masked prover is Core's run against
the reading of the model's honest output, at the randomness and hidden salts `g` reads the cell as. -/
def PointAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell),
    viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2 =
      viewZk s (replyOf (msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2))) c.1 c.2

/-- `PointAt` at a reading of the cell whose fibers have one size at every coin vector. -/
def PointZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAt s t Tz g

/-- The two distributions are equal where the two runs are, tape by tape. -/
theorem lawZk_of_point {Tz : TabZK 𝔽 mPts} (h : PointZk s t Tz) : LawZk s t Tz := by
  obtain ⟨g, hg, hP⟩ := h
  intro w hw c
  exact uniform_map_snd (hg c)
    (fun p => viewZk s (replyOf (msgsZkR s t Tz c p.1
      (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) p.2.1 p.2.2))) c.1 c.2)
    (fun x => viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2) (hP w hw c)

/-- On every history Core's run against the reading's messages reaches before a prover's round, the honest prover's
reply is the reading's message there. -/
def PointRunAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell),
    let M := msgsZkR s t Tz c x.1
      (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2)
    let G := protocolWith Verity.Flock.Masked.ops s
    ∀ k (hk : k < G.length) (h' : History),
      (G.take k).foldlM (Rounds.Protocol.step (live s (replyOf M) c.1 c.2)) #[] = .ok h' →
      ∀ xs, G[k].dependencies.mapM (fun i => h'[i]?.join) = some xs → G[k].party ≠ "verifier" →
        honestReplyZkR sha512 s t w (windowZk.tape x) h'.size G[k] xs = .ok (M h'.size)

/-- Two runs whose replies agree on every history one of them reaches are equal. -/
theorem pointAt_of_run {Tz : TabZK 𝔽 mPts}
    {g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)}
    (h : PointRunAt s t Tz g) : PointAt s t Tz g := by
  intro w hw c x
  have e := fold_congr (live s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2)
    (live s (replyOf (msgsZkR s t Tz c x.1
      (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2))) c.1 c.2)
    (protocolWith Verity.Flock.Masked.ops s) #[] fun k hk h' hf => ?_
  · unfold viewZk runAtWith Rounds.Protocol.interact
    rw [e]
  unfold Rounds.Protocol.step Rounds.Round.dispatch
  cases hd : (protocolWith Verity.Flock.Masked.ops s)[k].dependencies.mapM (fun i => h'[i]?.join) with
  | none => rfl
  | some xs =>
    simp only
    unfold live
    split
    · rfl
    · next hv => rw [h w hw c x k hk h' hf xs hd hv]; rfl

/-- `PointZk` from the replies' agreement, at a reading of the cell with fibers of one size. -/
theorem pointZk_of_run {Tz : TabZK 𝔽 mPts}
    (h : ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
        ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
      (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointRunAt s t Tz g) : PointZk s t Tz :=
  let ⟨g, hg, hr⟩ := h
  ⟨g, hg, pointAt_of_run hr⟩

/-- The honest prover's message at position `k` on the answers `A`: nothing where `StopsAt`, else the pure masked
session's on `A` and the window's tape. -/
noncomputable def honestMsgA (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (x : Nonce × Claims.ZKMal.Masked.ExeCell) (A : ℕ → Hash.Msg) (k : ℕ) : Option Message :=
  open Classical in
  if StopsAt s t A k then none
  else msgsOfRun s ⟨Array.ofFn x.1⟩ (FlockComplete.sessionSZk sha512 A s.spec #[t]
    (FlockComplete.ZkTables.maskW #[t] w (maskTape x.2).mask) (maskTape x.2)) k

/-- The honest prover's reply is `honestMsgA` at the answers its history holds. -/
theorem honestReplyZkR_eq (w : Claims.Flock.Wit) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ)
    (r : Rounds.Round Ask) (xs : List Message) :
    honestReplyZkR sha512 s t w (windowZk.tape x) k r xs = .ok (honestMsgA s t w x (answers xs) k) := by
  unfold honestReplyZkR honestMsgA
  split <;> rfl

/-- At every satisfying witness, coin vector, tape and reply position `k`, on any answers that are Core's before `k`,
the honest prover's message at `k` is the reading's. -/
def PointAnsAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ),
    s.schedule.turns[k]? = some .reply → ∀ A : ℕ → Hash.Msg, (∀ j, ansPos j < k → A j = liveAnswers s c.2 j) →
      honestMsgA s t w x A k = msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2) k

/-- `PointRunAt` from the messages' agreement: on a reached history every earlier answer is Core's. -/
theorem pointRunAt_of_ans (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {Tz : TabZK 𝔽 mPts}
    {g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)}
    (h : PointAnsAt s t Tz g) : PointRunAt s t Tz g := by
  intro w hwt c x M G k hk h' hf xs hd hv
  have hr : ∀ i r xs, ∃ o, replyOf M i r xs = .ok o := fun _ _ _ => ⟨_, rfl⟩
  obtain ⟨htk, -, hsize, hA⟩ := reached_reply hp hw hr hk hf hd hv
  rw [hsize, honestReplyZkR_eq, h w hwt c x k htk (answers xs) hA]

/-- `PointZk` from the messages' agreement, at a reading of the cell with fibers of one size. -/
theorem pointZk_of_ans (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {Tz : TabZK 𝔽 mPts}
    (h : ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
        ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
      (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAnsAt s t Tz g) : PointZk s t Tz :=
  let ⟨g, hg, ha⟩ := h
  pointZk_of_run ⟨g, hg, pointRunAt_of_ans hp hw ha⟩

/-- The masked session sends at most one body per Core round, the link's and each round's, at any answers. -/
def SendsFitZk (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ (A : ℕ → Hash.Msg) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk),
    (FlockComplete.sessionSZk sha512 A s.spec #[t] w ω).2.size ≤ 1 + (rounds s).length

/-- The honest prover's message at a reply position reads only the answers before it, where the session sends at most
one body per round. -/
theorem honestMsgA_congr (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    (w : Claims.Flock.Wit) (x : Nonce × Claims.ZKMal.Masked.ExeCell) {k : ℕ}
    (hk : s.schedule.turns[k]? = some .reply) {A A' : ℕ → Hash.Msg} (h : ∀ j, ansPos j < k → A j = A' j) :
    honestMsgA s t w x A k = honestMsgA s t w x A' k := by
  have hN := rounds_length (s := s)
  have hC := causal_masked sha512 s t (FlockComplete.ZkTables.maskW #[t] w (maskTape x.2).mask) (maskTape x.2)
  unfold honestMsgA
  have hS := stopsAt_congr (s := s) (t := t) h
  by_cases hs : StopsAt s t A k
  · rw [ite_eq_left hs, ite_eq_left (hS.1 hs)]
  rw [ite_eq_right hs, ite_eq_right fun h' => hs (hS.2 h')]
  unfold msgsOfRun
  rcases reply_position hp hw hk with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp only [↓reduceIte]
  · simp only [show ¬ ((2 : ℕ) = 0) by decide, ↓reduceIte]
    rw [hC.sends _ _ 0
      fun k hk => absurd hk (Nat.not_lt_zero k)]
  · simp only [show ¬ ((4 : ℕ) = 0) by decide, show ¬ ((4 : ℕ) = 2) by decide, ↓reduceIte]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      hC.sends _ _ (1 + (5 + 2 * j - 5) / 2)
        fun i hi => h i (by
        cases i with
        | zero => simp only [ansPos]; omega
        | succ i => simp only [ansPos]; omega)]
  all_goals
    rw [hC.whole _ _ fun i hi => h i (by
      have := hfit A (FlockComplete.ZkTables.maskW #[t] w (maskTape x.2).mask) (maskTape x.2)
      cases i with
      | zero => simp only [ansPos]; omega
      | succ i => simp only [ansPos]; omega)]

/-- At every satisfying witness, coin vector, tape and reply position, the honest prover's message on Core's answers is
the reading's. -/
def PointFullAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ),
    s.schedule.turns[k]? = some .reply →
      honestMsgA s t w x (liveAnswers s c.2) k = msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2) k

/-- `PointAnsAt` from causality and the messages' agreement on Core's answers. -/
theorem pointAnsAt_of_full (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    {Tz : TabZK 𝔽 mPts}
    {g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)}
    (h : PointFullAt s t Tz g) : PointAnsAt s t Tz g := fun w hwt c x k hk A hA => by
  rw [honestMsgA_congr hp hw hfit w x hk hA]
  exact h w hwt c x k hk

/-- `PointAnsAt` at a reading of the cell with fibers of one size. -/
def PointAns (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAnsAt s t Tz g

/-- `PointFullAt` at a reading of the cell with fibers of one size. -/
def PointFull (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointFullAt s t Tz g

/-- `PointAns` from `PointFull`, where the session sends at most one body per round. -/
theorem pointAns_of_full (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    {Tz : TabZK 𝔽 mPts} (h : PointFull s t Tz) : PointAns s t Tz :=
  let ⟨g, hg, hf⟩ := h
  ⟨g, hg, pointAnsAt_of_full hp hw hfit hf⟩

/-- The masked schedule's Ligerito coins are the deployed verifier's `k₀ + 7 + 11R` rounds. -/
def ligCoinsSeam (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => (_root_.Flock.ZkServer.Session.ligeritoCoins sch).size == sch.k0 + 7 + 11 * (sch.levels.size - 1)
  | .error _ => true

/-- Every size the masked setup takes meets `ligCoinsSeam`. -/
theorem ligCoinsSeam_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → ligCoinsSeam wide m = true := by
  intro m h1 h2; cases wide <;> interval_cases m <;> decide +kernel

/-- At a fitted masked setting the session sends at most one body per Core round. -/
theorem sendsFitZk_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    SendsFitZk s t := by
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨sch, tPad, hz, h1, h2, hplan, -, -⟩ := plan_of_setting hset hs
  obtain ⟨hst, hspec, -⟩ := masked_setupHidden hT hc hs
  obtain ⟨-, -, -, -, -, -, hwf, -⟩ := maskedTable_of_setup (n := 0) hT hc hs
  have hk6 := hwf.hk6
  have hsz : s.spec.tables.size = 1 := by rw [hspec]; rfl
  have hL := ligCoinsSeam_all t.wideLeaf t.m h1 h2
  unfold ligCoinsSeam at hL
  rw [hz] at hL
  simp only [beq_iff_eq] at hL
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
    rw [rounds_length, hplan]
    simp only [FlockDeploy.rounds, FlockDeploy.repRounds, hz, List.foldl_toArray', List.foldl_cons, List.foldl_nil,
      ↓reduceIte, planZk, replayCoins_toList, tailCoins, List.length_append, List.length_cons, List.length_nil,
      List.length_replicate, Array.toList_append, Array.length_toList, hL]
    simp
    omega
  omega
end FlockArgument.Masked
