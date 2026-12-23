import Proofs.Flock.Argument.Masked.Reading

/-!
# The refinement's law at the concrete reading, from one pointwise equation

`LawZk s t Tz` (`Masked/Reading.lean`) is an equation of two laws: the honest masked run's over the tape window
`windowZk` (the nonce and one executable cell), and Core's run against the reading of the table model's honest output
over the nonce and the model's randomness and hidden salts. This module splits off the probability.

* `uniform_map_fibers`: a map with fibers of one size sends a uniform draw to a uniform draw.
* `cellRandZk y c`: **the window's cell read as the model's randomness and hidden salts** at the coins `czZk s t y.table c`:
  the executable's layout's reading of a cell (`Masked.exeRead`, the deployed `TapeLayout.exe`'s at a table of `t`), then
  the table's randomness with its revealed salts the leaves' (`Masked.tabRand`, the deployed `RefSession.randAt`'s). Its
  fibers have one size (`fibersEq_cellRandZk`).
* `PointAt s t Tz g`: the deterministic refinement at a reading `g` of the cell: at every witness satisfying `t`, Core
  coin vector and window point `(n, cell)`, the honest run's view is the reading's view of the model's honest output at
  `g c cell`, with the nonce `n`. `PointZk s t Tz`: **open**, `PointAt` at a reading with fibers of one size;
  `cellRandZk` at a `ZkTab`'s table (`pointZk_of_at`).
* `PointRunAt`: `PointAt` position by position: on every history Core's run against the reading reaches, the refusing
  honest prover's reply at a prover's round is the reading's message (`pointAt_of_run`, by `fold_congr`: two reply
  functions whose steps agree on the histories one's run reaches give one run; `pointZk_of_run`).
* `lawZk_of_point`: `LawZk` from `PointZk`, proved; `shvzk_masked_fitted_point` (within `εZk t`) and
  `shvzk_masked_fitted_point_key` (within `2^-128` under `hash-derived-key`) are the headlines at `PointZk`.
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

/-- **The deterministic refinement, open**: `PointAt` at a reading of the cell whose fibers have one size at every
coin vector. At a table that is a `ZkTab`'s, the reading is `cellRandZk` (`pointZk_of_at`).

Why it is open: it is the deployed masked session's refinement to the table model, at Core's coins. The deployed tree
proves its parts over a deployed statement `x : Msg` and a deployed coin vector (`Claims.ZKMal.Masked.prefixLive`,
`simCommit`, `simPiop`, `simLig`, the `SimInner` of `Flock.zk_deployZk_masked_exe_split`, `simSession_of`, `causalExe`,
`finExe_of_inner`): what remains is to read them at Core's answers, through the honest reply's layout (`msgsOfRun`,
the honest reply reading only the answers its history holds), at the refused coins through the cut (`RefusedZk`: both
sessions stop at the rank check, at `ρ`'s and at `β`'s; both provers at an outer coin `1`, `StopsAt`), and at a deployed
statement whose setup is `(s.spec, #[t])`, with the setup's table the `ZkTab`'s. -/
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

/-! ## The headlines at the pointwise refinement -/

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `εZk t = 2·nPreZk t·δ₁`**, for the
refusing honest prover `honestReplyZkR` and the one simulator `simZk (readingZk s t Tz) w0`, where the deterministic
refinement `PointZk s t Tz` holds (open): `shvzk_masked_fitted` at `lawZk_of_point`. -/
theorem shvzk_masked_fitted_point {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, PointZk s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted h hT hc
  exact ⟨t, hs, Tz, fun hP => hK (lawZk_of_point hP)⟩

/-- **Within `2^-128` under `hash-derived-key`**, where `PointZk s t Tz` holds (open): `shvzk_masked_fitted_key` at
`lawZk_of_point`; the table's at most `2^64` pre-final leaves are proved. -/
theorem shvzk_masked_fitted_point_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, PointZk s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_key hKey h hT hc
  exact ⟨t, hs, Tz, fun hP => hK (lawZk_of_point hP)⟩

end FlockArgument.Masked
