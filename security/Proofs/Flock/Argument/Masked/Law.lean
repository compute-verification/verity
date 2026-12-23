import Proofs.Flock.Argument.Masked.Reading

/-!
# The refinement's law at the concrete reading, from the honest session's messages at Core's answers

`LawZk s t Tz` (`Masked/Reading.lean`) is an equation of two laws: the run of the refusing honest masked prover over the
tape window `windowZk` (the nonce and one executable cell), and Core's run against the reading of the table model's
honest output over the nonce and the model's randomness and hidden salts. This module reduces it, in proved steps, to
`PointFull`, a statement about the honest session's message at each reply position on Core's answers.

* **The window** (`lawZk_of_point`): a map with fibers of one size sends a uniform draw to a uniform draw
  (`uniform_map_fibers`, `uniform_map_snd`), so `LawZk` follows from `PointZk`, the pointwise equation of the two views
  at a reading `g` of the cell with fibers of one size (`PointAt`). `cellRandZk y c` is that reading at a `ZkTab`'s
  table: the executable layout's reading of a cell (`Masked.exeRead`, the deployed `TapeLayout.exe`'s), then the
  table's randomness with its revealed salts the leaves' (`Masked.tabRand`, the deployed `RefSession.randAt`'s); its
  fibers have one size (`fibersEq_cellRandZk`, `pointZk_of_at`).
* **The run** (`pointAt_of_run`): two reply functions whose steps agree on every history one's run reaches give one run
  (`fold_congr`), so `PointAt` follows from `PointRunAt`: on those histories, at a prover's round, the honest reply is
  the reading's message.
* **The answers** (`pointRunAt_of_ans`): on such a history every answer before the round is Core's (`entry_coins` on
  the reading's whole run, which never throws), and the honest reply is `honestMsgA` at the answers its history holds
  (`honestReplyZkR_eq`), so `PointRunAt` follows from `PointAnsAt`: at every reply position, on any answers that are
  Core's before it, `honestMsgA` is the reading's message (`PointAns`, `pointZk_of_ans`).
* **Causality** (`pointAnsAt_of_full`): the pure masked session's `n`-th send and its result read only the answers
  before them (`sessionSZk_getElem?`, `sessionSZk_congr`, by `PI.sim`), so at a session sending at most one body per
  round (`SendsFitZk`) `honestMsgA` at a reply position reads only the answers before it (`honestMsgA_congr`), and
  `PointAnsAt` follows from `PointFullAt`, the same at Core's answers (`PointFull`, `pointAns_of_full`).
* **The sends** (`sendsFitZk_of_fitted`): at a fitted setting the session sends at most one body per Core round, the
  deployed send count (`afterLinkPZk_sends`) being the plan's (`ligCoinsSeam_all`).
* `PointFull s t Tz`: **open**, `PointFullAt` at a reading of the cell with fibers of one size: the refusing honest
  prover's message at each reply position on Core's answers is the reading's. `shvzk_masked_fitted_full` (within
  `εZk t`) and `shvzk_masked_fitted_full_key` (within `2^-128` under `hash-derived-key`) are the headlines at it.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-! ## Uniform draws through maps with fibers of one size -/

/-- **A map with fibers of one size sends a uniform draw to a uniform draw.** -/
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

/-- **A function of a uniform pair, read through a map of its second coordinate with fibers of one size**, has the law
of the function at a uniform pair of the map's target. -/
theorem uniform_map_snd {N A B V : Type} [Fintype N] [Nonempty N] [Fintype A] [Nonempty A] [Fintype B] [Nonempty B]
    {g : A → B} (hg : Claims.ZKMal.FibersEq g) (F : N × B → V) (G : N × A → V) (h : ∀ x, G x = F (x.1, g x.2)) :
    (PMF.uniformOfFintype (N × A)).map G = (PMF.uniformOfFintype (N × B)).map F := by
  have e : G = F ∘ Prod.map id g := funext h
  rw [e, ← PMF.map_comp, uniform_map_fibers (Claims.ZKMal.fibersEq_id.prodMap hg)]

/-! ## The window's cell as the model's randomness -/

variable {s : Setting} {t : _root_.Flock.Stmt} {mPts : ℕ}

/-- **The window's cell as the model's randomness and hidden salts** at Core's coins `c`: the executable layout's reading
of the cell at the table `y.table` (`exeRead`, as `TapeLayout.exe` reads table `j` of a statement), then the table's
randomness at `czZk s t y.table c` with its revealed salts the leaves' and its hidden leaves' salts (`tabRand`). -/
noncomputable def cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk y.table t).T (czZk s t y.table c)).tab.Rand × (((tabZk y.table t).T (czZk s t y.table c)).tab.Hid →
      ZkView.Salt) :=
  Claims.ZKMal.tabRand ((tabZk y.table t).T (czZk s t y.table c))
    (Claims.ZKMal.Masked.exeRead (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE y)
      (Claims.ZKMal.Masked.hiEmbOf y.table.sch.levels (Claims.ZKMal.Masked.hi_le y)) cell)

/-- `cellRandZk`'s fibers have one size: `exeRead`'s (`fibersEq_exeRead`) and `tabRand`'s (`fibersEq_tabRand`). -/
theorem fibersEq_cellRandZk (y : ZkHidden.ZkTab t) (c : Message × Live s) :
    Claims.ZKMal.FibersEq (cellRandZk y c) :=
  (Claims.ZKMal.Masked.fibersEq_exeRead _ _).comp (Claims.ZKMal.fibersEq_tabRand _)

/-- **The deterministic refinement at a reading of the cell**: at every witness `w` satisfying `t`, Core coin vector `c`
and window point `x` (the nonce and one executable cell), Core's run against the refusing honest masked prover on the
window's tape is Core's run against the concrete reading (`msgsZkR`) of the model's honest output (`outExe`) at the
model witness, at the randomness and hidden salts `g c` reads the cell as, with the window's nonce. -/
def PointAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell),
    viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2 =
      viewZk s (replyOf (msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2))) c.1 c.2

/-- **The deterministic refinement**: `PointAt` at a reading of the cell whose fibers have one size at every coin
vector; at a `ZkTab`'s table, `cellRandZk` (`pointZk_of_at`). It follows from `PointAns` (`pointZk_of_ans`). -/
def PointZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAt s t Tz g

/-- At a `ZkTab`'s table, `PointZk` is `PointAt` at the executable's reading `cellRandZk`. -/
theorem pointZk_of_at (y : ZkHidden.ZkTab t) (h : PointAt s t y.table (cellRandZk y)) : PointZk s t y.table :=
  ⟨cellRandZk y, fibersEq_cellRandZk y, h⟩

/-- **`LawZk` from the pointwise refinement**: the window's uniform cell is read as the model's uniform randomness and
hidden salts (`uniform_map_snd`), with the nonce beside it. -/
theorem lawZk_of_point {Tz : TabZK 𝔽 mPts} (h : PointZk s t Tz) : LawZk s t Tz := by
  obtain ⟨g, hg, hP⟩ := h
  intro w hw c
  exact uniform_map_snd (hg c)
    (fun p => viewZk s (replyOf (msgsZkR s t Tz c p.1
      (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) p.2.1 p.2.2))) c.1 c.2)
    (fun x => viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2) (hP w hw c)

/-! ## The pointwise refinement, position by position -/

/-- **Two reply functions whose steps agree on every history the second's run reaches give one fold.** -/
theorem fold_congr (P Q : Rounds.Reply Ask) : ∀ (g : Rounds.Protocol Ask) (h : History),
    (∀ k (hk : k < g.length) (h' : History), (g.take k).foldlM (Rounds.Protocol.step Q) h = .ok h' →
      Rounds.Protocol.step P h' g[k] = Rounds.Protocol.step Q h' g[k]) →
    g.foldlM (Rounds.Protocol.step P) h = g.foldlM (Rounds.Protocol.step Q) h
  | [], _, _ => rfl
  | r :: g, h, hyp => by
    have h0 : Rounds.Protocol.step P h r = Rounds.Protocol.step Q h r := hyp 0 (by simp) h rfl
    rw [List.foldlM_cons, List.foldlM_cons, h0]
    cases hq : Rounds.Protocol.step Q h r with
    | error e => rfl
    | ok h1 =>
      refine fold_congr P Q g h1 fun k hk h' hf => ?_
      have := hyp (k + 1) (by simp; omega) h' (by
        rw [List.take_succ_cons, List.foldlM_cons, hq]
        exact hf)
      simpa using this

/-- **The pointwise refinement at each prover position**: on every history Core's run against the reading's messages
reaches before round `k`, wherever the round reads all of its dependencies, the refusing honest prover's reply at a
prover's round is the reading's message there. -/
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

/-- **`PointAt` from the refinement at each prover position** (`fold_congr`): the verifier's rounds are one function of
the history in both runs (`live`), and the prover's agree where the reading's run reaches. -/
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

/-- `PointZk` from the refinement at each prover position, at a reading of the cell with fibers of one size. -/
theorem pointZk_of_run {Tz : TabZK 𝔽 mPts}
    (h : ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
        ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
      (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointRunAt s t Tz g) : PointZk s t Tz :=
  let ⟨g, hg, hr⟩ := h
  ⟨g, hg, pointAt_of_run hr⟩

/-! ## The pointwise refinement, from the answers -/

/-- The position of Core's answer `j`: the link points at `3`, round `j`'s coins at `6 + 2j`. -/
def ansPos : ℕ → ℕ
  | 0 => 3
  | j + 1 => 6 + 2 * j

/-- **The refusing honest prover's message at position `k` on the answers `A`**: nothing where `StopsAt`, else the
honest reply's layout (`msgsOfRun`) of the pure masked session on `A` and the window's tape. -/
noncomputable def honestMsgA (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (x : Nonce × Claims.ZKMal.Masked.ExeCell) (A : ℕ → Hash.Msg) (k : ℕ) : Option Message :=
  open Classical in
  if StopsAt s t A k then none
  else msgsOfRun s ⟨Array.ofFn x.1⟩ (FlockComplete.sessionSZk sha512 A s.spec #[t] w (maskTape x.2)) k

/-- The refusing honest prover's reply is `honestMsgA` at the answers its history holds. -/
theorem honestReplyZkR_eq (w : Claims.Flock.Wit) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ)
    (r : Rounds.Round Ask) (xs : List Message) :
    honestReplyZkR sha512 s t w (windowZk.tape x) k r xs = .ok (honestMsgA s t w x (answers xs) k) := by
  unfold honestReplyZkR honestMsgA
  split <;> rfl

/-- **The pointwise refinement from the answers**: at every witness `w` satisfying `t`, Core coin vector `c`, window
point `x` and reply position `k`, on any answers `A` that are Core's at every answer before `k`, the refusing honest
prover's message at `k` is the reading's. It holds the honest prover's causality (its message reads only the answers
before it) and the refinement at Core's full answers at once. -/
def PointAnsAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ),
    s.schedule.turns[k]? = some .reply → ∀ A : ℕ → Hash.Msg, (∀ j, ansPos j < k → A j = liveAnswers s c.2 j) →
      honestMsgA s t w x A k = msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2) k

/-- **`PointRunAt` from the refinement at the answers**: on a history the reading's run reaches before a prover's round,
every answer before it is Core's (`entry_coins` on the reading's whole run, which never throws, `fold_ok`), so the
honest prover's reply there is `honestMsgA` at answers that are Core's before it. -/
theorem pointRunAt_of_ans (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {Tz : TabZK 𝔽 mPts}
    {g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)}
    (h : PointAnsAt s t Tz g) : PointRunAt s t Tz g := by
  intro w hwt c x M G k hk h' hf xs hd hv
  have hG : G = argument s.schedule.turns fun ms => (Verity.Flock.Masked.decision s ms).isOk := rfl
  have hlenG : G.length = s.schedule.turns.length + 1 := by
    rw [hG]; simp [argument, interaction, interactionFrom]
  -- the round is a reply turn
  have hkt : k < s.schedule.turns.length := by
    by_contra hkt
    have hk' : k = s.schedule.turns.length := by omega
    apply hv
    subst hk'
    simp only [hG, argument]
    rw [List.getElem_append_right (by simp [interaction, interactionFrom])]
    simp [interaction, interactionFrom, Rounds.verdict]
  obtain ⟨tk, htk⟩ : ∃ tk, s.schedule.turns[k]? = some tk := ⟨_, List.getElem?_eq_getElem hkt⟩
  have hGk : G[k] = tk.round [] 0 k := by
    have := argument_getElem? (dec := fun ms => (Verity.Flock.Masked.decision s ms).isOk) htk
    rw [← hG, List.getElem?_eq_getElem hk] at this
    exact Option.some.inj this
  cases tk with
  | coins b => exact absurd (by rw [hGk]; rfl) hv
  | reply =>
  -- the history's size
  have hsize : h'.size = k := by
    have := (Rounds.steps_extend hf).1
    simp only [List.length_take, hlenG, Array.size_empty, Nat.zero_add] at this
    rw [this]
    omega
  -- the reading's whole run
  have hr : ∀ i r xs, ∃ o, live s (replyOf M) c.1 c.2 i r xs = .ok o := fun i r xs => by
    unfold live
    split
    · exact respond_ok c.1 c.2 r xs
    · exact ⟨_, rfl⟩
  obtain ⟨m, hm⟩ := fold_ok hr G #[]
  have hran : Rounds.Protocol.interact (argument s.schedule.turns fun ms => (Verity.Flock.Masked.decision s ms).isOk)
      (live s (replyOf M) c.1 c.2) = .ok m := by
    unfold Rounds.Protocol.interact
    simp only [argument_valid, ↓reduceIte]
    exact hm
  have hpre : ∀ i, i < k → m[i]? = h'[i]? := by
    have e : G = G.take k ++ G.drop k := (List.take_append_drop k G).symm
    rw [e, List.foldlM_append, hf] at hm
    intro i hi
    exact (Rounds.steps_extend hm).2 i (by omega)
  -- the earlier messages
  have hdeps : G[k].dependencies = List.range k := by
    rw [hGk]; simp [Turn.round, List.range_eq_range']
  rw [hdeps] at hd
  have hxs : ∀ i, i < k → ∃ y, m[i]?.join = some y ∧ xs[i]? = some y := fun i hi => by
    obtain ⟨y, hy, hx⟩ := Rounds.mapM_get hd i (by simpa using hi)
    refine ⟨y, ?_, hx⟩
    rw [hpre i hi]
    simpa using hy
  have hA : ∀ j, ansPos j < k → answers xs j = liveAnswers s c.2 j := by
    intro j hj
    cases j with
    | zero =>
      obtain ⟨y, hy, hx⟩ := hxs 3 hj
      have h3 : s.schedule.turns[3]? = some (.coins (128 * (2 * s.spec.mPts))) := by
        rw [turns_eq hp hw]; rfl
      have hc := entry_coins hran h3 hy
      simp only [coinAt, show ¬ ((3 : ℕ) = 1) by decide, ↓reduceIte] at hc
      show Claims.toMsg (bytesAt xs 3) = Claims.toMsg (bytesOf (some (List.ofFn c.2.1)))
      unfold bytesAt bytesOf
      rw [hx, ← hc]
    | succ j =>
      have hj' : j < (rounds s).length := by
        have := turns_length (s := s)
        change 6 + 2 * j < k at hj
        omega
      obtain ⟨y, hy, hx⟩ := hxs (6 + 2 * j) hj
      have hc := entry_coins hran (turns_round hp hw hj').2 hy
      rw [coinAt_round] at hc
      show Claims.toMsg (bytesAt xs (6 + 2 * j)) = Claims.toMsg (bytesOf (RoundCoins.message (rounds s) c.2.2 j))
      unfold bytesAt bytesOf
      rw [hx, hc]
  rw [hsize, honestReplyZkR_eq, h w hwt c x k htk (answers xs) hA]

/-- `PointZk` from the refinement at the answers, at a reading of the cell with fibers of one size. -/
theorem pointZk_of_ans (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {Tz : TabZK 𝔽 mPts}
    (h : ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
        ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
      (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAnsAt s t Tz g) : PointZk s t Tz :=
  let ⟨g, hg, ha⟩ := h
  pointZk_of_run ⟨g, hg, pointRunAt_of_ans hp hw ha⟩

/-! ## The honest session's causality -/

/-- The pure masked session is the run of the honest program: its sends, each of tag `0`, and its result. -/
theorem sessionSZk_sim (H : Hash.Msg → Hash.Msg) (resp : ℕ → Hash.Msg) (spec : _root_.Flock.SessionSpec)
    (sts : Array _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk) :
    (FlockComplete.sessionPZk FlockComplete.asks FlockComplete.Hashes.pi spec (FlockDeploy.tabsOf sts)
        (FlockComplete.MaskRank.masksOf sts) (FlockComplete.tracesOf sts w) ω).run.sim H resp 0 =
      ((FlockComplete.sessionSZk H resp spec sts w ω).2.toList.map (List.cons 0),
        (FlockComplete.sessionSZk H resp spec sts w ω).1) := by
  obtain ⟨bs, h1, h2⟩ := FlockComplete.sessionPZk_sim H resp spec (FlockDeploy.tabsOf sts)
    (FlockComplete.MaskRank.masksOf sts) (FlockComplete.tracesOf sts w) ω #[]
  unfold FlockComplete.sessionSZk
  rw [h2]
  simpa using h1

/-- **The pure masked session reads only the answers to its sends.** -/
theorem sessionSZk_congr (H : Hash.Msg → Hash.Msg) {A A' : ℕ → Hash.Msg} (spec : _root_.Flock.SessionSpec)
    (sts : Array _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk)
    (h : ∀ k, k < (FlockComplete.sessionSZk H A spec sts w ω).2.size → A k = A' k) :
    FlockComplete.sessionSZk H A spec sts w ω = FlockComplete.sessionSZk H A' spec sts w ω := by
  have e := FlockComplete.PI.sim_congr H (FlockComplete.sessionPZk FlockComplete.asks FlockComplete.Hashes.pi spec
    (FlockDeploy.tabsOf sts) (FlockComplete.MaskRank.masksOf sts) (FlockComplete.tracesOf sts w) ω).run 0 A A'
    fun k _ hk => h k (by rw [sessionSZk_sim] at hk; simpa using hk)
  rw [sessionSZk_sim, sessionSZk_sim] at e
  obtain ⟨e1, e2⟩ := Prod.mk.inj e
  have e3 := List.map_injective_iff.2 (List.cons_injective (a := (0 : UInt8))) e1
  exact Prod.ext e2 (Array.ext' e3)

/-- **The pure masked session's `n`-th send reads only the `n` answers before it.** -/
theorem sessionSZk_getElem? (H : Hash.Msg → Hash.Msg) {A A' : ℕ → Hash.Msg} (spec : _root_.Flock.SessionSpec)
    (sts : Array _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk) (n : ℕ)
    (h : ∀ k, k < n → A k = A' k) :
    (FlockComplete.sessionSZk H A spec sts w ω).2[n]? = (FlockComplete.sessionSZk H A' spec sts w ω).2[n]? := by
  have e := FlockComplete.PI.sim_getElem? H (FlockComplete.sessionPZk FlockComplete.asks FlockComplete.Hashes.pi spec
    (FlockDeploy.tabsOf sts) (FlockComplete.MaskRank.masksOf sts) (FlockComplete.tracesOf sts w) ω).run 0 n A A'
    fun k _ hk => h k (by omega)
  rw [sessionSZk_sim, sessionSZk_sim] at e
  simp only [List.getElem?_map, Array.getElem?_toList] at e
  exact Option.map_injective (List.cons_injective (a := (0 : UInt8))) e

/-- **The masked session sends at most one body per Core round**, the link's and each round's, at any answers. -/
def SendsFitZk (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∀ (A : ℕ → Hash.Msg) (w : Claims.Flock.Wit) (ω : FlockComplete.TapeZk),
    (FlockComplete.sessionSZk sha512 A s.spec #[t] w ω).2.size ≤ 1 + (rounds s).length

/-- `StopsAt` reads only the answers before its position. -/
theorem stopsAt_congr {A A' : ℕ → Hash.Msg} {k : ℕ} (h : ∀ j, ansPos j < k → A j = A' j) :
    StopsAt s t A k ↔ StopsAt s t A' k := by
  have e : ∀ q, outerPos s q < k → A (repAt s q + 1) = A' (repAt s q + 1) := fun q hq =>
    h _ (by simp only [ansPos, outerPos] at hq ⊢; omega)
  constructor
  · rintro ⟨q, hq, hpos, i, hi, hc, h1⟩
    exact ⟨q, hq, hpos, i, hi, hc, by rw [← e q hpos]; exact h1⟩
  · rintro ⟨q, hq, hpos, i, hi, hc, h1⟩
    exact ⟨q, hq, hpos, i, hi, hc, by rw [e q hpos]; exact h1⟩

/-- **The honest prover's message at a reply position reads only the answers before it**, where the session sends at
most one body per round (`SendsFitZk`): `StopsAt` (`stopsAt_congr`), each body `n` (`sessionSZk_getElem?`), and at the
two frames the whole session (`sessionSZk_congr`). -/
theorem honestMsgA_congr (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    (w : Claims.Flock.Wit) (x : Nonce × Claims.ZKMal.Masked.ExeCell) {k : ℕ}
    (hk : s.schedule.turns[k]? = some .reply) {A A' : ℕ → Hash.Msg} (h : ∀ j, ansPos j < k → A j = A' j) :
    honestMsgA s t w x A k = honestMsgA s t w x A' k := by
  have hN := rounds_length (s := s)
  unfold honestMsgA
  have hS := stopsAt_congr (s := s) (t := t) h
  by_cases hs : StopsAt s t A k
  · rw [ite_eq_left hs, ite_eq_left (hS.1 hs)]
  rw [ite_eq_right hs, ite_eq_right fun h' => hs (hS.2 h')]
  unfold msgsOfRun
  rcases reply_position hp hw hk with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp only [↓reduceIte]
  · simp only [show ¬ ((2 : ℕ) = 0) by decide, ↓reduceIte]
    rw [sessionSZk_getElem? sha512 _ _ _ _ 0 fun k hk => absurd hk (Nat.not_lt_zero k)]
  · simp only [show ¬ ((4 : ℕ) = 0) by decide, show ¬ ((4 : ℕ) = 2) by decide, ↓reduceIte]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      sessionSZk_getElem? sha512 _ _ _ _ (1 + (5 + 2 * j - 5) / 2) fun i hi => h i (by
        cases i with
        | zero => simp only [ansPos]; omega
        | succ i => simp only [ansPos]; omega)]
  all_goals
    rw [sessionSZk_congr sha512 _ _ _ _ fun i hi => h i (by
      have := hfit A w (maskTape x.2)
      cases i with
      | zero => simp only [ansPos]; omega
      | succ i => simp only [ansPos]; omega)]

/-- **The refinement at Core's answers, open**: at every witness `w` satisfying `t`, Core coin vector `c`, window point
`x` and reply position `k`, the refusing honest prover's message at `k` on Core's answers is the reading's.

Why it is open: it is the deployed masked session's refinement to the table model at Core's answers. The deployed tree
proves its parts over a deployed statement `x : Msg` and a deployed coin vector (`Claims.ZKMal.Masked.prefixLive`,
`simCommit`, `simPiop`, `simLig`, the `SimInner` of `Flock.zk_deployZk_masked_exe_split`, `simSession_of`,
`finExe_of_inner`). Read at Core's answers they need a deployed statement whose setup is `(s.spec, #[t])` and whose
table is the setup's (the deployed `Ins.setup` checks what `Masked.setup` does not: registered ports, identifiers,
`RecSetup.checks`), or the same statements over the session programs (`sessionPZk`, `sessionCut`) at any coin
function; and at the refused coins, that both sessions stop at the rank check, at `ρ`'s and at `β`'s with the same
bodies before (`RefusedZk`), both provers at an outer coin `1` (`StopsAt`). -/
def PointFullAt (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts)
    (g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)) : Prop :=
  ∀ w, Traced t w → ∀ (c : Message × Live s) (x : Nonce × Claims.ZKMal.Masked.ExeCell) (k : ℕ),
    s.schedule.turns[k]? = some .reply →
      honestMsgA s t w x (liveAnswers s c.2) k = msgsZkR s t Tz c x.1
        (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) (g c x.2).1 (g c x.2).2) k

/-- `PointAnsAt` from causality (`honestMsgA_congr`, at `SendsFitZk`) and the refinement at Core's answers. -/
theorem pointAnsAt_of_full (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    {Tz : TabZK 𝔽 mPts}
    {g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)}
    (h : PointFullAt s t Tz g) : PointAnsAt s t Tz g := fun w hwt c x k hk A hA => by
  rw [honestMsgA_congr hp hw hfit w x hk hA]
  exact h w hwt c x k hk

/-- **The refinement from the answers**: `PointAnsAt` at a reading of the cell with fibers of one size. It gives
`PointZk` at a fitted setting (`pointZk_of_ans`), and follows there from `PointFull` (`pointAns_of_full`). -/
def PointAns (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointAnsAt s t Tz g

/-- **The refinement at Core's answers, at a reading of the cell with fibers of one size**: with the honest session's
causality (`honestMsgA_congr`, at `SendsFitZk`) it gives `PointAns` (`pointAns_of_full`). -/
def PointFull (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∃ g : ∀ c : Message × Live s, Claims.ZKMal.Masked.ExeCell →
      ((tabZk Tz t).T (czZk s t Tz c)).tab.Rand × (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt),
    (∀ c, Claims.ZKMal.FibersEq (g c)) ∧ PointFullAt s t Tz g

/-- `PointAns` from the refinement at Core's answers, where the session sends at most one body per round. -/
theorem pointAns_of_full (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) (hfit : SendsFitZk s t)
    {Tz : TabZK 𝔽 mPts} (h : PointFull s t Tz) : PointAns s t Tz :=
  let ⟨g, hg, hf⟩ := h
  ⟨g, hg, pointAnsAt_of_full hp hw hfit hf⟩

/-- A fitted masked setting has two link points and the spec's `mPts` (`settingWith_ok`, `masked_setupHidden`). -/
theorem points_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    s.schedule.points = 2 ∧ s.schedule.mPts = s.spec.mPts := by
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨-, -, -, -, -, -, -, hpts, hmw, -⟩ := settingWith_ok Verity.Flock.Masked.ops hset
  have hspec := (masked_setupHidden hT hc hs).2.1
  refine ⟨?_, hmw⟩
  rw [hpts, hspec]
  rfl

/-! ## The session's sends at a fitted setting -/

/-- The masked schedule's Ligerito coins are the deployed verifier's `k₀ + 7 + 11R` rounds. -/
def ligCoinsSeam (wide : Bool) (m : ℕ) : Bool :=
  match _root_.Flock.Zk.schedule wide m with
  | .ok (sch, _) => (_root_.Flock.ZkServer.Session.ligeritoCoins sch).size == sch.k0 + 7 + 11 * (sch.levels.size - 1)
  | .error _ => true

/-- **Every `m` the masked setup takes meets `ligCoinsSeam`**, by the kernel's evaluation. -/
theorem ligCoinsSeam_all (wide : Bool) : ∀ m, 25 ≤ m → m ≤ 35 → ligCoinsSeam wide m = true := by
  intro m h1 h2; cases wide <;> interval_cases m <;> decide +kernel

/-- **At a fitted masked setting the session sends at most one body per Core round** (`SendsFitZk`): the deployed send
count `1 + rounds true spec #[t]` (`afterLinkPZk_sends`, as `sendCountZk_goal` counts it) is the plan's, whose
Ligerito coins are the deployed `k₀ + 7 + 11R` (`ligCoinsSeam_all`). -/
theorem sendsFitZk_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    SendsFitZk s t := by
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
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

/-! ## The headlines at the pointwise refinement -/

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `εZk t = 2·nPreZk t·δ₁`**, for the
refusing honest prover `honestReplyZkR` and the one simulator `simZk (readingZk s t Tz) w0`, where the refinement at
Core's answers `PointFull s t Tz` holds (open): `shvzk_masked_fitted` at `lawZk_of_point`, `pointZk_of_ans` and
`pointAns_of_full`, the session's sends counted (`sendsFitZk_of_fitted`). -/
theorem shvzk_masked_fitted_full {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, PointFull s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted h hT hc
  obtain ⟨hp, hw⟩ := points_of_fitted h hT hc hs
  exact ⟨t, hs, Tz, fun hP =>
    hK (lawZk_of_point (pointZk_of_ans hp hw (pointAns_of_full hp hw (sendsFitZk_of_fitted h hT hc hs) hP)))⟩

/-- **Within `2^-128` under `hash-derived-key`**, where `PointFull s t Tz` holds (open): `shvzk_masked_fitted_key` at
`lawZk_of_point`, `pointZk_of_ans` and `pointAns_of_full`; the table's at most `2^64` pre-final leaves are proved. -/
theorem shvzk_masked_fitted_full_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, PointFull s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_key hKey h hT hc
  obtain ⟨hp, hw⟩ := points_of_fitted h hT hc hs
  exact ⟨t, hs, Tz, fun hP =>
    hK (lawZk_of_point (pointZk_of_ans hp hw (pointAns_of_full hp hw (sendsFitZk_of_fitted h hT hc hs) hP)))⟩

end FlockArgument.Masked
