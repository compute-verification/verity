module

public import Definitions.Model.Secure
public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Core.Game.Prob
public import Proofs.Slowdown.FitRate
public import Proofs.ResourceAccounting.Actual.Outside

/-!
# No computation is feasible, accounted for and prohibited

`Secure` proves `Guarantees.Secure`: `M ∈ H hw ∧ M ∈ A F x_s x_b x_w y_b → M ∉ B F tb sh Y`, the three sets of
`Definitions.Model`, at a hardware `hw` the frame's servers are locations of and a training bound `tb`
that holds, when `Y` is at least the bound on training (`Frame.bound`) and `tb` is defined at the bits a covered
window can read of a reference training algorithm (`Frame.unaccounted`, `Frame.BoundAtMost`). It is one path for every training bound: `fit_holds` is that the fit
bound holds (`Training.fit`), and another route to a bound on training is another `Training` with its proof. Its
steps:

* What the limits leave. In a feasible computation whose server holds `x_s` bits of the declared circuit at a cut,
  the server carries at most `m − x_s` bits outside the declared circuit across it (`state_outside`); one whose links
  deliver to a window's server `x_b` bits of the declared circuit and `y_b` bits in all reads at most
  `min (b ω) y_b − x_b` others from outside the server (`delivered_outside`); and one whose declared circuit does `x_w`
  work in a window of `len` ticks does at most `Φ len − x_w` outside it there (`work_outside`).
* What a covered window reads of the reference training algorithm's novel gates: what its server carries across the
  cut that opens it plus what crosses the server's boundary, each split into the part outside the declared circuit,
  which the limits leave, and the part the algorithm shares with it (`window_reads_le`).
* The count. The windows divide the reference training algorithm (`ServerBlocksAt`, pulled along the containment), so
  the training bound, which holds, bounds its counted multiplications in the covered windows; those placed in the
  missed windows number at most the work the limits leave there plus those shared with the declared circuit
  (`card_missed_le`).

Where the memory and bandwidth audits miss every window no counted multiplication is in a covered one, the bound is
the missed windows' sum (`bound_of_missed`), and nothing is asked of the training bound.

`RunAccounted`, `RunSecure` and `RunComplete` are the security argument's rules at the audits' slots. `RunAccounted`
is `sound_all` at the list of one subprotocol for each clause of `A` at each window, an audit's verdict with that
clause as the set it enforces: the list enforces the computations in `A`, and its error is the audits' added over
the windows. `RunSecure` is `RunAccounted` weakened by `Secure`. `RunComplete` is `Passes` at the four audits.

`single_m`, `single_b` and `single_Φ` are the limits of a frame of one server, and `server_m`, `server_b` and
`server_Φ` those of a server of `n` GPUs with its host and switch.
-/

@[expose] public section

open InferenceOnly InferenceOnly.SecurityProofs

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security

/-- **What a window reads in `G`, beside what is accounted for.** Outside `S`, `X` carries at most `r_s` bits across
`a` and `A[X, [a, b))` reads at most `r_b` bits from outside `X`; of `S`, at most `o_s` bits carried and `o_b` bits read
are in `G`. Then in the developer's declaration the window reads at most `(r_s + o_s) + (r_b + o_b)` bits of `G`. -/
theorem window_reads_le {L : Type*} [DecidableEq L] (A : Placed L) {ℓ : L → L → ℕ} (hC : A.Causal ℓ)
    {X Y : Finset L} (hXY : X ⊆ Y) {θ : Finset (Fin A.N)} (hθ : ∀ a ∈ θ, A.isInput a = true)
    {t a b : ℕ} (hb : b ≤ t) (S G : Finset (Fin A.N)) {r_s r_b o_s o_b : ℕ}
    (hrs : A.stateIn X a Sᶜ ≤ r_s)
    (hrb : A.width (((A.into (A.region X (Set.Ico a b))).filter fun g => A.x g ∉ X) ∩ Sᶜ) ≤ r_b)
    (hos : A.stateIn X a (S ∩ G) ≤ o_s)
    (hob : A.width (((A.into (A.region X (Set.Ico a b))).filter fun g => A.x g ∉ X) ∩ (S ∩ G)) ≤ o_b) :
    readsIn (A.declaration Y t θ hθ) (A.region X (Set.Ico a b)) G ≤ (r_s + o_s) + (r_b + o_b) := by
  have hR : A.region X (Set.Ico a b) ⊆ A.region Y (Set.Iio t) :=
    region_subset A hXY fun s hs => Set.mem_Iio.2 (hs.2.trans_le hb)
  have h1 := width_into_region_inter_le_boundary A X a b G (forward_of_causal A hC _)
  have h2 : A.stateIn X a G ≤ r_s + o_s := (stateIn_le_split A X a S G).trans (Nat.add_le_add hrs hos)
  have h3 : A.width (((A.into (A.region X (Set.Ico a b))).filter fun g => A.x g ∉ X) ∩ G) ≤ r_b + o_b :=
    (width_inter_le_split A _ S G).trans (Nat.add_le_add hrb hob)
  exact (readsIn_declaration A hθ hR G).le.trans (h1.trans (Nat.add_le_add h2 h3))

open Classical in
/-- **The counted multiplications placed in the windows of `I`**: in each, those outside `S` number at most the work
the compute rate leaves over the window's ticks beside the `x_w i j` that `S` does there, at a price of at least 1 a
counted multiplication, and those in `S` at most `o_w`. -/
theorem card_missed_le {L : Type*} [DecidableEq L] (A : Placed L) (n : ℕ) (X : Fin n → Finset L)
    (θ : Finset (Fin A.N)) (hθ : ∀ a ∈ θ, A.isInput a = true) (t : ℕ) (κ : Cuts t)
    {𝒳 : Set (Finset L)} (compute : Finset L → ℕ) (π : Fin A.N → ℕ) (Φ : ℕ) (x_w : Fin n → Fin κ.J → ℕ) (o_w : ℕ)
    (S : Finset (Fin A.N))
    (c : RegisteredCircuit) (M : Containment c.D (A.declaration (univ.biUnion X) t θ hθ).D) (T : Threading c)
    (I : Finset (Fin (n * κ.J)))
    (hW : A.ComputeRate 𝒳 π compute) (hX : ∀ i, X i ∈ 𝒳) (hΦ : ∀ i, compute (X i) ≤ Φ)
    (hπ : ∀ g ∈ T.M, 1 ≤ π (M.emb g))
    (hx : ∀ (i : Fin n) (j : Fin κ.J), finProdFinEquiv (i, j) ∈ I →
      x_w i j ≤ A.work π (A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ)) ∩ S))
    (ho : ∀ (i : Fin n) (j : Fin κ.J), finProdFinEquiv (i, j) ∈ I →
      (T.M.filter fun g => M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ)) ∩ S).card ≤ o_w) :
    (T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ I ∧
      M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ))).card ≤
      ∑ u ∈ I, (Φ * (κ.τ (finProdFinEquiv.symm u).2.succ - κ.τ (finProdFinEquiv.symm u).2.castSucc) -
        x_w (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 + o_w) := by
  have hsub : (T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ I ∧
      M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ))) ⊆
      I.biUnion fun u => T.M.filter fun g => M.emb g ∈ A.region (X (finProdFinEquiv.symm u).1)
        (Set.Ico (κ.τ (finProdFinEquiv.symm u).2.castSucc) (κ.τ (finProdFinEquiv.symm u).2.succ)) := by
    intro g hg
    obtain ⟨hgs, i, j, hu, hgr⟩ := mem_filter.1 hg
    refine mem_biUnion.2 ⟨_, hu, mem_filter.2 ⟨hgs, ?_⟩⟩
    rw [Equiv.symm_apply_apply]
    exact hgr
  have hwin : ∀ (i : Fin n) (j : Fin κ.J), finProdFinEquiv (i, j) ∈ I →
      (T.M.filter fun g => M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ))).card ≤
        Φ * (κ.τ j.succ - κ.τ j.castSucc) - x_w i j + o_w := by
    intro i j hu
    have hout : (T.M.filter fun g => M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ)) \ S).card ≤
        Φ * (κ.τ j.succ - κ.τ j.castSucc) - x_w i j := by
      have h1 : (T.M.filter fun g => M.emb g ∈ A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ)) \ S).card ≤
          A.work π (A.region (X i) (Set.Ico (κ.τ j.castSucc) (κ.τ j.succ)) \ S) := by
        convert card_filter_le_work A π _ T.M ⟨M.emb, M.emb_inj⟩ hπ
      exact h1.trans ((work_outside A hW (hX i) _ _ S (hx i j hu)).trans
        (Nat.sub_le_sub_right (Nat.mul_le_mul_right _ (hΦ i)) _))
    refine (card_le_card fun g hg => ?_).trans ((card_union_le _ _).trans (Nat.add_le_add hout (ho i j hu)))
    obtain ⟨hgs, hgr⟩ := mem_filter.1 hg
    by_cases hS : M.emb g ∈ S
    · exact mem_union_right _ (mem_filter.2 ⟨hgs, mem_inter.2 ⟨hgr, hS⟩⟩)
    · exact mem_union_left _ (mem_filter.2 ⟨hgs, mem_sdiff.2 ⟨hgr, hS⟩⟩)
  exact (card_le_card hsub).trans (card_biUnion_le.trans (sum_le_sum fun u hu =>
    hwin (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 (by rwa [Prod.mk.eta, Equiv.apply_symm_apply])))

/-- Where the memory and bandwidth audits miss every window, the bound on training is the missed windows' sum. -/
theorem bound_of_missed {L E : Type*} [Fintype E] (F : Frame L) (hw : Hardware L E) (hF : F.missed = univ)
    (x_s x_b x_w y_b : ℕ) (tb : Training) (sh : Shared) :
    F.bound hw x_s x_b x_w y_b tb sh = (F.unaccountedWork hw univ (fun _ _ => x_w) sh : ℝ) := by
  unfold Frame.bound
  rw [hF, card_univ, Fintype.card_fin, Nat.sub_self, tb.bound_zero, zero_add]

/-- The fit bound's count. -/
theorem fit_bound (p : Recipe) (k : ℕ) (S : ℝ) :
    (Training.fit p).bound k S = k * p.reuse * p.Nstar * S ^ 2 / (4 * p.w_e * (p.Nstar * p.b_w - S)) :=
  rfl

/-- **The fit bound holds** (`Training.fit`): `Fit.fitBoundSlots_but` at the slots that are the weights, with the
counted multiplications in the windows left out taken off both sides. -/
theorem fit_holds (p : Recipe) : (Training.fit p).Holds := by
  classical
  intro c T k Q I start S ⟨hbw, hwe, hS0, hgap⟩ ⟨hreuse, hR, hF⟩ hread
  have hk := Fit.fitBoundSlots_but T (Fit.idSlots T) Q I start p.Nstar S p.b_w p.w_e hbw hwe.le hgap hS0 hread
    (fun u hu hne => by
      have h1 := hR u hu (hne.mono fun g hg => ((Fit.mem_keep_threadMults T _ _ u g).1 hg).1)
      have h2 := Fit.card_threadSlots (Fit.keepSlots (Fit.idSlots T) (Fit.outside Q I))
        (Fit.idSlots_injOn T) univ u
      rw [Fit.keep_threadWeights_univ] at h2
      exact h1.trans h2.ge)
    (fun j hj => by
      have h2 := Fit.card_slotsUsed (Fit.idSlots T) (Fit.idSlots_injOn T) (Q.gates j)
      rw [h2]
      exact hF j hj)
  have hsplit : T.M.card = (T.M.filter fun g => ∀ j ∈ I, g ∉ Q.gates j).card +
      (T.M.filter fun g => ∃ j ∈ I, g ∈ Q.gates j).card := by
    rw [← card_union_of_disjoint (disjoint_filter.2 fun g _ h ⟨j, hj, hg⟩ => h j hj hg)]
    refine congrArg card (Finset.ext fun g => ?_)
    simp only [mem_union, mem_filter]
    refine ⟨fun hg => ?_, fun hg => hg.elim (·.1) (·.1)⟩
    by_cases h : ∃ j ∈ I, g ∈ Q.gates j
    · exact Or.inr ⟨hg, h⟩
    · exact Or.inl ⟨hg, fun j hj hgj => h ⟨j, hj, hgj⟩⟩
  have hc : 0 < 4 * p.w_e * (p.Nstar * p.b_w - S) := mul_pos (mul_pos (by norm_num) hwe) (sub_pos.2 hgap)
  have hre : ((k - I.card : ℕ) : ℝ) * T.reuse * p.Nstar * S ^ 2 ≤
      ((k - I.card : ℕ) : ℝ) * p.reuse * p.Nstar * S ^ 2 :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Nat.cast_le.2 hreuse) (Nat.cast_nonneg _)) (Nat.cast_nonneg _)) (sq_nonneg _)
  rw [hsplit] at hk
  push_cast at hk
  change _ ≤ ((k - I.card : ℕ) : ℝ) * p.reuse * p.Nstar * S ^ 2 / (4 * p.w_e * (p.Nstar * p.b_w - S))
  rw [le_div_iff₀' hc]
  linarith

open Classical in
/-- **A reference training algorithm's counted multiplications, by window**: at most the training bound's count at
the unaccounted bits over the windows the memory and bandwidth audits cover, with those placed in the windows they
miss. It reads of the hardware its latencies, memory and links, and nothing of its compute. -/
theorem card_le_covered_add_missed {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (x_s x_b y_b : ℕ)
    (hw : Hardware L E) (tb : Training) (sh : Shared) (hOn : F.On hw) (htb : tb.Holds)
    (hvalid : F.missed ≠ univ → tb.Valid (F.unaccounted hw x_s x_b y_b sh : ℕ)) (M : Computation L E)
    (hC : M ∈ Causal hw) (hMem : M ∈ HeldWithin hw) (hL : M ∈ DeliveredWithin hw)
    (hA : ∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      M ∈ HeldAtLeast F i j x_s ∧ M ∈ DeliveredAtLeast F i j x_b ∧ M ∈ DeliveredAtMost F i j y_b)
    {c : RegisteredCircuit} {emb : Containment c.D (M.circuit F).D} {T : Threading c}
    {start : Fin T.m → Fin (F.n * F.cuts.J)} (hT : Trains F M tb sh c emb T start) :
    (T.M.card : ℝ) ≤ tb.bound (F.n * F.cuts.J - F.missed.card) (F.unaccounted hw x_s x_b y_b sh : ℕ) +
      ((T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ F.missed ∧
        emb.emb g ∈ M.run.A.region (F.server i) (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ))).card : ℝ) := by
  classical
  have hC : M.run.A.Causal hw.ℓ := hC
  have hMem : M.run.Memory hw.units hw.M := hMem
  have hL : M.run.A.Links hw.ends hw.β M.usage.link := hL
  have hω : ∀ j : Fin F.cuts.J, F.cuts.τ j.succ - F.cuts.τ j.castSucc ≤ F.ω := fun j =>
    le_sup (f := F.len) (mem_univ j)
  have hm : ∀ i, hw.M (F.server i) ≤ F.m hw := fun i => le_sup (f := fun i => hw.M (F.server i)) (mem_univ i)
  have hb : ∀ i, linkCapacity hw.ends hw.β (F.server i) ≤ F.b hw := fun i =>
    le_sup (f := fun i => linkCapacity hw.ends hw.β (F.server i)) (mem_univ i)
  have hS : ∀ (i : Fin F.n) (j : Fin F.cuts.J), finProdFinEquiv (i, j) ∉ F.missed →
      (readsIn (M.run.A.declaration (univ.biUnion F.server) F.t M.registered M.registered_input)
        (M.run.A.region (F.server i) (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)))
        ((c.θᶜ).map ⟨emb.emb, emb.emb_inj⟩) : ℝ) ≤ ((F.unaccounted hw x_s x_b y_b sh : ℕ) : ℝ) := by
    intro i j hu
    obtain ⟨hxs, hxb, hyb⟩ := hA i j hu
    have hτ : F.cuts.τ j.succ ≤ F.t := (F.cuts.mono (Fin.le_last _)).trans F.cuts.last.le
    have hrs : M.run.A.stateIn (F.server i) (F.cuts.τ j.castSucc) M.declaredᶜ ≤ F.m hw - x_s :=
      state_outside ((hMem _ (hOn i) _).trans (hm i)) M.declared hxs
    have hrb : M.run.A.width (((M.run.A.into (M.run.A.region (F.server i)
        (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)))).filter fun g => M.run.A.x g ∉ F.server i) ∩
        M.declaredᶜ) ≤ min (F.b hw * F.ω) y_b - x_b := by
      change x_b ≤ M.delivered F i j M.declared at hxb
      change M.delivered F i j univ ≤ y_b at hyb
      unfold Computation.delivered at hxb hyb
      have h1 := delivered_outside M.run.A hL (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ) M.declared
        (x := x_b) (y := y_b) (by convert hxb) (by convert hyb)
      exact (le_of_eq (by congr)).trans (h1.trans (Nat.sub_le_sub_right
        (min_le_min_right _ (Nat.mul_le_mul (hb i) (hω j))) _))
    exact Nat.cast_le.2 (window_reads_le M.run.A hC (subset_biUnion_of_mem F.server (mem_univ i)) M.registered_input
      hτ M.declared _ hrs hrb (hT.shared_carried i j hu) (hT.shared_read i j hu))
  obtain ⟨P, hP⟩ := ResourceAccounting.SecurityProofs.Actual.ServerBlocksAt M.run.A hw.ℓ
    (fun _ => M.run.A.N) hw.ends hw.β M.usage.link F.n F.server M.registered M.registered_input F.t F.cuts
    ((c.θᶜ).map ⟨emb.emb, emb.emb_inj⟩) F.disjoint hC (computeRate_N M.run.A _) hL
  have hQ : Divides F M emb (pull emb P) := fun i j g =>
    mem_pull_gates.trans (Iff.of_eq (congrArg (fun s => emb.emb g ∈ s) (hP i j).1))
  have hread : ∀ u ∉ F.missed, (freshInput c ((pull emb P).gates u) : ℝ) ≤
      ((F.unaccounted hw x_s x_b y_b sh : ℕ) : ℝ) := by
    intro u hu
    obtain ⟨⟨i, j⟩, rfl⟩ := finProdFinEquiv.surjective u
    have h1 : freshInput c ((pull emb P).gates (finProdFinEquiv (i, j))) ≤
        readsIn (M.run.A.declaration (univ.biUnion F.server) F.t M.registered M.registered_input)
          (P.gates (finProdFinEquiv (i, j))) ((c.θᶜ).map ⟨emb.emb, emb.emb_inj⟩) :=
      freshInput_pull_le_readsIn_compl emb P (finProdFinEquiv (i, j))
    rw [(hP i j).1] at h1
    exact (Nat.cast_le.2 h1).trans (hS i j hu)
  have hcov : ((T.M.filter fun g => ∀ j ∈ F.missed, g ∉ (pull emb P).gates j).card : ℝ) ≤
      tb.bound (F.n * F.cuts.J - F.missed.card) ((F.unaccounted hw x_s x_b y_b sh : ℕ) : ℝ) := by
    by_cases hF : F.missed = univ
    · have hempty : (T.M.filter fun g => ∀ j ∈ F.missed, g ∉ (pull emb P).gates j) = ∅ := by
        refine filter_eq_empty_iff.2 fun g hg hno => ?_
        have hne : (pull emb P).unit g ≠ none := fun h =>
          absurd (((pull emb P).input_iff g).1 h) (by simp [(mem_filter.1 (T.M_computed hg)).2])
        obtain ⟨u, hu⟩ := Option.ne_none_iff_exists'.1 hne
        exact hno u (hF ▸ mem_univ u) ((Partition.mem_gates _).2 hu)
      rw [hempty, hF, card_univ, Fintype.card_fin, Nat.sub_self, tb.bound_zero]
      simp
    · exact htb T (pull emb P) F.missed start _ (hvalid hF) (hT.prem _ hQ) hread
  have hsplit : T.M.card ≤ (T.M.filter fun g => ∀ j ∈ F.missed, g ∉ (pull emb P).gates j).card +
      (T.M.filter fun g => ∃ i j, finProdFinEquiv (i, j) ∈ F.missed ∧
        emb.emb g ∈ M.run.A.region (F.server i) (Set.Ico (F.cuts.τ j.castSucc) (F.cuts.τ j.succ))).card := by
    refine (card_le_card fun g hg => ?_).trans (card_union_le _ _)
    by_cases h : ∀ j ∈ F.missed, g ∉ (pull emb P).gates j
    · exact mem_union_left _ (mem_filter.2 ⟨hg, h⟩)
    · push_neg at h
      obtain ⟨u, hu, hgu⟩ := h
      obtain ⟨⟨i, j⟩, rfl⟩ := finProdFinEquiv.surjective u
      exact mem_union_right _ (mem_filter.2 ⟨hg, i, j, hu, (hQ i j g).1 hgu⟩)
  exact (Nat.cast_le.2 hsplit).trans (by rw [Nat.cast_add]; exact add_le_add hcov le_rfl)

theorem Secure : Guarantees.Secure := by
  classical
  intro L E _ _ F x_s x_b x_w y_b hw tb sh Y hOn htb ⟨hvalid, hY⟩ M
  rintro ⟨⟨hC, hW, hMem, hL⟩, hA⟩ ⟨c, emb, T, start, hT, hlt⟩
  have hΦ : ∀ i, hw.compute (F.server i) ≤ F.Φ hw := fun i =>
    le_sup (f := fun i => hw.compute (F.server i)) (mem_univ i)
  have hcount : _ ≤ F.unaccountedWork hw F.missed (fun _ _ => x_w) sh :=
    card_missed_le M.run.A F.n F.server M.registered M.registered_input F.t F.cuts hw.compute
      M.usage.π (F.Φ hw) (fun _ _ => x_w) sh.o_w M.declared c emb T F.missed hW hOn hΦ hT.load
      (fun i j hu => (hA i j).2 hu)
      hT.shared_work
  have h2 : (T.M.card : ℝ) ≤ F.bound hw x_s x_b x_w y_b tb sh := by
    unfold Frame.bound
    exact (card_le_covered_add_missed F x_s x_b y_b hw tb sh hOn htb hvalid M hC hMem hL (fun i j => (hA i j).1)
      hT).trans (add_le_add le_rfl (Nat.cast_le.2 hcount))
  exact absurd (h2.trans hY) (not_le.2 hlt)

/-- The links of a computation within their capacities deliver to a window's server at most `b ω` bits. -/
theorem delivered_le_capacity {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E)
    (M : Computation L E) (hM : M ∈ DeliveredWithin hw) (i : Fin F.n) (j : Fin F.cuts.J) :
    M.delivered F i j univ ≤ F.b hw * F.ω := by
  unfold Computation.delivered
  simp only [inter_univ]
  refine (le_of_eq (sum_congr rfl fun τ _ => ?_)).trans ((delivered_le M.run.A hM (F.server i) _ _).trans
    (Nat.mul_le_mul (le_sup (f := fun i => linkCapacity hw.ends hw.β (F.server i)) (mem_univ i))
      (le_sup (f := F.len) (mem_univ j))))
  congr

section Run

open scoped ENNReal

theorem RunAccounted : Guarantees.RunAccounted := by
  classical
  intro L E _ α g world F x_s x_b x_w y_b acc_s acc_b acc_y acc_w δ_s δ_b δ_y δ_w hs hb hy hw
  let at' : Fin (F.n * F.cuts.J) → List (Narrowing α (Computation L E)) := fun u =>
    if u ∈ F.missed then
      [⟨acc_w, fun a => WorkAtLeast F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 (x_w a), δ_w⟩]
    else
      [⟨acc_s, fun a => HeldAtLeast F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 (x_s a), δ_s⟩,
       ⟨acc_b, fun a => DeliveredAtLeast F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 (x_b a), δ_b⟩,
       ⟨acc_y, fun a => DeliveredAtMost F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 (y_b a), δ_y⟩]
  let ps : List (Narrowing α (Computation L E)) := (univ : Finset (Fin (F.n * F.cuts.J))).toList.flatMap at'
  have hu : ∀ u : Fin (F.n * F.cuts.J),
      finProdFinEquiv ((finProdFinEquiv.symm u).1, (finProdFinEquiv.symm u).2) = u :=
    fun u => finProdFinEquiv.apply_symm_apply u
  have henf : ∀ p ∈ ps, Sound g p.verdict (fun a => world a ∈ p.enforced a) p.error := by
    intro p hp
    obtain ⟨u, -, hpu⟩ := List.mem_flatMap.1 hp
    by_cases h : u ∈ F.missed
    · simp only [at', h, ↓reduceIte, List.mem_singleton] at hpu
      subst hpu
      exact hw _ _ (by rw [hu]; exact h)
    · simp only [at', h, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hpu
      rcases hpu with rfl | rfl | rfl
      · exact hs _ _ (by rw [hu]; exact h)
      · exact hb _ _ (by rw [hu]; exact h)
      · exact hy _ _ (by rw [hu]; exact h)
  have herr : (Narrowing.all ps).error =
      F.missed.card * δ_w + (F.n * F.cuts.J - F.missed.card : ℕ) * (δ_s + δ_b + δ_y) := by
    have h1 : (Narrowing.all ps).error =
        ∑ u : Fin (F.n * F.cuts.J), (if u ∈ F.missed then δ_w else δ_s + δ_b + δ_y) := by
      change ((List.flatMap at' (univ : Finset (Fin (F.n * F.cuts.J))).toList).map (·.error)).sum = _
      rw [List.flatMap_def, List.map_flatten, List.sum_flatten, List.map_map, List.map_map,
        ← Finset.sum_map_toList]
      congr 1
      refine List.map_congr_left fun u _ => ?_
      by_cases h : u ∈ F.missed
      · simp [at', h]
      · simp [at', h, add_assoc]
    rw [h1, sum_ite, sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul, filter_mem_eq_inter, univ_inter,
      filter_not, filter_mem_eq_inter, univ_inter, card_univ_sdiff, Fintype.card_fin]
  refine (Verity.SecurityProofs.sound_all g world ps henf).mono (fun a ha p hp => ?_) (fun a ha i j => ?_) herr.le
  · obtain ⟨u, -, hpu⟩ := List.mem_flatMap.1 hp
    by_cases h : u ∈ F.missed
    · simp only [at', h, ↓reduceIte, List.mem_singleton] at hpu
      subst hpu
      exact ha.2.2.2
    · simp only [at', h, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hpu
      rcases hpu with rfl | rfl | rfl
      · exact ha.1
      · exact ha.2.1
      · exact ha.2.2.1
  · have hmem : ∀ p ∈ at' (finProdFinEquiv (i, j)), world a ∈ p.enforced a := fun p hp =>
      ha p (List.mem_flatMap.2 ⟨_, mem_toList.2 (mem_univ _), hp⟩)
    refine ⟨fun hn => ?_, fun hm => ?_⟩
    · simp only [at', hn, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq,
        Equiv.symm_apply_apply] at hmem
      exact hmem
    · simp only [at', hm, ↓reduceIte, List.mem_singleton, forall_eq, Equiv.symm_apply_apply] at hmem
      exact hmem

theorem RunSecure : Guarantees.RunSecure := by
  intro L E _ _ α g world F x_s x_b x_w y_b hw tb sh Y acc_s acc_b acc_y acc_w δ_s δ_b δ_y δ_w hOn htb hY hH hs hb hy
    hwk
  exact (RunAccounted g world F x_s x_b x_w y_b acc_s acc_b acc_y acc_w δ_s δ_b δ_y δ_w hs hb hy hwk).mono
    (fun _ h => h) (fun a hM => Secure F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) (world a) ⟨hH a, hM⟩) le_rfl

/-- **An honest developer's run is accepted, outside the audits' errors**: where the verifier accepts whenever each
of the four audits does, a strategy `honest` that memory's audit rejects with probability at most `η_s`, bandwidth's
`η_b`, the count `η_y` and work's `η_w` is rejected with probability at most their sum. -/
theorem RunComplete {α : Type} (g : Game α) (honest : g.Strategy) (accept acc_s acc_b acc_y acc_w : α → Prop)
    (η_s η_b η_y η_w : ℝ≥0∞) (hacc : ∀ a, acc_s a → acc_b a → acc_y a → acc_w a → accept a)
    (hs : Game.prob (fun a => ¬ acc_s a) g honest ≤ η_s) (hb : Game.prob (fun a => ¬ acc_b a) g honest ≤ η_b)
    (hy : Game.prob (fun a => ¬ acc_y a) g honest ≤ η_y) (hw : Game.prob (fun a => ¬ acc_w a) g honest ≤ η_w) :
    Game.prob (fun a => ¬ accept a) g honest ≤ η_s + η_b + η_y + η_w := by
  let p (acc : α → Prop) (η : ℝ≥0∞) : Narrowing α Unit := ⟨acc, fun _ => Set.univ, η⟩
  have hv : ∀ q : α → Prop, Game.value q (g.against honest) = Game.prob q g honest := fun q =>
    Game.value_against q g honest
  have h := Verity.SecurityProofs.Passes (⟨g, g.Strategy, id, fun _ _ => ()⟩ : Interaction α Unit) honest
    [p acc_s η_s, p acc_b η_b, p acc_y η_y, p acc_w η_w] (·.error)
    (by simp [p, Narrowing.Accepts, Interaction.run, hv, hs, hb, hy, hw])
  rw [Narrowing.Accepts,
    show (⟨g, g.Strategy, id, fun _ _ => ()⟩ : Interaction α Unit).run honest = g.against honest from rfl, hv] at h
  refine (Game.prob_mono (fun a ha hall => ha (hacc a (hall (p acc_s η_s) (by simp)) (hall (p acc_b η_b) (by simp))
    (hall (p acc_y η_y) (by simp)) (hall (p acc_w η_w) (by simp)))) g honest).trans (h.trans (le_of_eq ?_))
  simp [p, add_assoc]

end Run

section Single

variable {L E : Type*} (hw : Hardware L E) (X : Finset L) (t : ℕ) (cuts : Cuts t)
  (missed : Finset (Fin (1 * cuts.J)))

theorem single_on (hX : X ∈ hw.units) : (Frame.single X t cuts missed).On hw := fun _ => hX

theorem single_m : (Frame.single X t cuts missed).m hw = hw.M X :=
  sup_const (s := (univ : Finset (Fin 1))) univ_nonempty _

theorem single_b [Fintype E] : (Frame.single X t cuts missed).b hw = linkCapacity hw.ends hw.β X :=
  sup_const (s := (univ : Finset (Fin 1))) univ_nonempty _

theorem single_Φ : (Frame.single X t cuts missed).Φ hw = hw.compute X :=
  sup_const (s := (univ : Finset (Fin 1))) univ_nonempty _

end Single

section Server

variable (n die host fabric chip dram ram queue world store bus peer net : ℕ) (t : ℕ) (cuts : Cuts t)
  (missed : Finset (Fin (1 * cuts.J)))

/-- A server of `n` GPUs carries `n (chip + dram) + ram + queue` bits across a tick. -/
theorem server_m :
    (Frame.single (Loc.inside n) t cuts missed).m
      (server n die host fabric chip dram ram queue world store bus peer net) = n * (chip + dram) + ram + queue :=
  (single_m _ _ t cuts missed).trans (server_memory n die host fabric chip dram ram queue world store bus peer net)

/-- A server of `n` GPUs reads `net` bits a tick from outside. -/
theorem server_b :
    (Frame.single (Loc.inside n) t cuts missed).b
      (server n die host fabric chip dram ram queue world store bus peer net) = net :=
  (single_b _ _ t cuts missed).trans (server_link n die host fabric chip dram ram queue world store bus peer net)

/-- A server of `n` GPUs does `n die + host + fabric` work a tick. -/
theorem server_Φ :
    (Frame.single (Loc.inside n) t cuts missed).Φ
      (server n die host fabric chip dram ram queue world store bus peer net) = n * die + host + fabric :=
  (single_Φ _ _ t cuts missed).trans (server_compute n die host fabric chip dram ram queue world store bus peer net)

end Server

end Slowdown.SecurityProofs
